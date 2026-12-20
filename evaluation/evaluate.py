# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "cleanlab==2.9.0", "numpy==2.2.6", "scikit-learn==1.7.2", "threadpoolctl>=3",
# ]
# ///
"""Compare the actual Rust example with Cleanlab, known swaps, and human reviews."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 42, 2026)
REVIEW_BUDGET = 20
REVIEW_DATA = (
    "https://raw.githubusercontent.com/cleanlab/label-errors/"
    "6d5d6b31a13216290afc40e5c6319399c4d15c06/"
)
CIFAR10N_DATA = (
    "https://raw.githubusercontent.com/cleanlab/label-error-detection-benchmarks/"
    "e2ddbe7cd4fdede2a1b3d3695efacd840fe81a07/src/experiments/cifar-10n-aggregate/"
    "cifar-10n-png_noise_type_aggre_cv_resnet18/"
)


def rust_queue(cargo, data, args, labels, probabilities):
    result = subprocess.run(
        [cargo, "run", "--quiet", "--release", "--example", "audit", "--", *args],
        cwd=ROOT, input=data, stdout=subprocess.PIPE, text=True, check=True,
    )
    issues = list(csv.DictReader(io.StringIO(result.stdout)))
    rust = np.array([int(issue["index"]) for issue in issues], dtype=int)
    np.testing.assert_array_equal([int(r["given_label"]) for r in issues], labels[rust])
    np.testing.assert_array_equal(
        [int(r["suggested_label"]) for r in issues], probabilities[rust].argmax(axis=1)
    )
    np.testing.assert_array_equal(
        [float(r["label_quality"]) for r in issues], probabilities[rust, labels[rust]]
    )
    return rust


def reference_neighborhood(labels, probabilities, flagged):
    """Independent reference using a scikit-learn nearest-neighbor index per class."""
    best = probabilities.argmax(axis=1)
    profiles = np.log(np.maximum(probabilities, 1e-12))
    profiles -= profiles.mean(axis=1, keepdims=True)
    own = np.full(len(flagged), np.nan)
    alternative = np.full(len(flagged), np.nan)
    for label in np.union1d(labels[flagged], best[flagged]):
        anchors = profiles[(labels == label) & (best == label)]
        if not len(anchors):
            continue
        neighbors = NearestNeighbors(n_neighbors=min(10, len(anchors)), algorithm="kd_tree")
        neighbors.fit(anchors)
        for classes, distances in ((labels, own), (best, alternative)):
            positions = np.flatnonzero(classes[flagged] == label)
            if len(positions):
                dists, _ = neighbors.kneighbors(profiles[flagged[positions]])
                distances[positions] = dists.mean(axis=1)
    scores = np.nan_to_num(own / np.maximum(alternative, 1e-12), nan=-np.inf)
    return flagged[np.argsort(-scores, kind="stable")]


def checked_orders(cargo, labels, probabilities):
    data = io.StringIO()
    writer = csv.writer(data)
    for label, row in zip(labels, probabilities, strict=True):
        writer.writerow((label, *row))
    inputs = data.getvalue()
    previous = rust_queue(cargo, inputs, [], labels, probabilities)
    neighborhood = rust_queue(cargo, inputs, ["--neighborhood"], labels, probabilities)
    mask = find_label_issues(labels, probabilities, filter_by="confident_learning", n_jobs=1)
    flagged = np.flatnonzero(mask)
    scores = get_label_quality_scores(labels, probabilities, method="self_confidence")
    np.testing.assert_array_equal(previous, flagged[np.argsort(scores[flagged], kind="stable")])
    np.testing.assert_array_equal(neighborhood, reference_neighborhood(labels, probabilities, flagged))
    return {
        "Neighborhood": neighborhood,
        "Previous": previous,
        "Disagreement": disagreement_order(labels, probabilities),
    }


def disagreement_order(labels, probabilities):
    best = probabilities.argmax(axis=1)
    rows = np.flatnonzero(best != labels)
    margin = probabilities[rows, best[rows]] - probabilities[rows, labels[rows]]
    return rows[np.argsort(-margin, kind="stable")]


def held_out_predictions(features, given, seed):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return cross_val_predict(model, features, given, cv=folds, method="predict_proba")


def injected_labels(original, seed, pattern):
    rng = np.random.default_rng(seed)
    given = original.copy()
    changed = rng.choice(len(given), size=round(0.10 * len(given)), replace=False)
    if pattern == "uniform":
        given[changed] = (given[changed] + rng.integers(1, 10, len(changed))) % 10
    else:
        # A fixed alternative for each digit simulates systematic annotation mistakes.
        alternative = np.array([6, 7, 3, 8, 9, 3, 0, 1, 3, 4])
        given[changed] = alternative[given[changed]]
    return given


def recovery_counts(order, changed):
    reviewed = order[:REVIEW_BUDGET]
    return np.array([
        changed[reviewed].sum(), len(reviewed), changed[order].sum(), len(order), changed.sum()
    ])


def print_recovery(method, counts):
    top_hits, reviewed, hits, flags, swaps = counts
    precision = f"{hits / flags:.1%}" if flags else "n/a"
    print(f"  {method:12} top {top_hits}/{reviewed} | found {hits}/{swaps} "
          f"({hits / swaps:.1%} recall) | {flags} flags ({precision} precision)")


def digits_benchmark(cargo):
    features, original = load_digits(return_X_y=True)
    print(f"Digits: {len(original)} rows, {len(set(original))} classes, seeds {SEEDS}.")
    for pattern in ("uniform", "class-dependent"):
        runs = {}
        print(f"10% {pattern} swaps:")
        for seed in SEEDS:
            given = injected_labels(original, seed, pattern)
            probabilities = held_out_predictions(features, given, seed)
            orders = checked_orders(cargo, given, probabilities)
            for name, order in orders.items():
                runs.setdefault(name, []).append(recovery_counts(order, given != original))
            print(f"  seed {seed:4} | first {REVIEW_BUDGET} | " + ", ".join(
                f"{name} {counts[-1][0]}" for name, counts in runs.items()
            ))
        for name, counts in runs.items():
            print_recovery(name, np.sum(counts, axis=0))
    probabilities = held_out_predictions(features, original, SEEDS[0])
    clean = checked_orders(cargo, original, probabilities)
    print(f"No injected swaps: Rust flagged {len(clean['Previous'])}/{len(original)} original labels.")


def published_file(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def published_array(url):
    return np.load(io.BytesIO(published_file(url)), allow_pickle=False)


def top_reviews(dataset, labels, probabilities, orders):
    best = probabilities.argmax(axis=1)
    records = []
    for method, order in orders.items():
        primary = order[:REVIEW_BUDGET]
        queue = [(i, "method") for i in primary]
        if len(queue) < REVIEW_BUDGET:
            used = set(primary)
            for i in orders["Disagreement"]:
                if i not in used:
                    queue.append((i, "baseline-fill"))
                if len(queue) == REVIEW_BUDGET:
                    break
        for rank, (index, source) in enumerate(queue, 1):
            records.append(dict(dataset=dataset, method=method, rank=rank, index=index,
                                queue_source=source, given_label=labels[index],
                                suggested_label=best[index]))
    return records


def panel_benchmark(cargo, dataset, slug):
    labels = published_array(REVIEW_DATA + f"original_test_labels/{slug}_test_set_original_labels.npy")
    labels = labels.reshape(-1).astype(int)
    probabilities = published_array(
        REVIEW_DATA + f"cross_validated_predicted_probabilities/{slug}_test_set_pyx.npy"
    ).astype(float)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    orders = checked_orders(cargo, labels, probabilities)
    records = top_reviews(dataset, labels, probabilities, orders)
    # Select from the entire corpus before opening any review file.
    reviews = {r["id"]: r for r in json.loads(published_file(REVIEW_DATA + f"mturk/{slug}_mturk.json"))}
    for record in records:
        review = reviews.get(record["index"])
        if review is None:
            record.update(original_wrong=None, suggestion_supported=None)
            continue
        if review["given_original_label"] != record["given_label"]:
            raise ValueError(f"misaligned review for {dataset} row {record['index']}")
        votes = review["mturk"]
        majority = sum(votes.values()) / 2
        record.update(
            original_wrong=int(votes["guessed"] + votes["neither"] > majority),
            suggestion_supported=int(votes["guessed"] > majority
                                     and review["our_guessed_label"] == record["suggested_label"]),
        )
    return records


def cifar10n_benchmark(cargo):
    given = published_array(CIFAR10N_DATA + "noisy_labels.npy").reshape(-1).astype(int)
    probabilities = published_array(CIFAR10N_DATA + "pred_probs.npy").astype(float)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    orders = checked_orders(cargo, given, probabilities)
    records = top_reviews("CIFAR-10N", given, probabilities, orders)
    reference = published_array(CIFAR10N_DATA + "true_labels.npy").reshape(-1).astype(int)
    if reference.shape != given.shape:
        raise ValueError("CIFAR-10N reference label count differs from the input")
    for record in records:
        gold = reference[record["index"]]
        record.update(original_wrong=int(record["given_label"] != gold),
                      suggestion_supported=int(record["suggested_label"] == gold))
    return records


def real_benchmarks(cargo, csv_path):
    records = []
    for dataset, slug in (("CIFAR-10", "cifar10"), ("CIFAR-100", "cifar100"), ("MNIST", "mnist")):
        records.extend(panel_benchmark(cargo, dataset, slug))
    records.extend(cifar10n_benchmark(cargo))
    for dataset, method in dict.fromkeys((r["dataset"], r["method"]) for r in records):
        top = [r for r in records if r["dataset"] == dataset and r["method"] == method]
        known = [r for r in top if r["original_wrong"] is not None]
        found = sum(r["original_wrong"] for r in known)
        backed = sum(r["suggestion_supported"] for r in known)
        fill = sum(r["queue_source"] == "baseline-fill" for r in top)
        print(f"{dataset:10} {method:12} errors {found}/{len(top)}, "
              f"correct suggestions {backed}/{len(top)}, unknown {len(top) - len(known)}, "
              f"filled from baseline {fill}")
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="run only the bundled digits data")
    parser.add_argument("--top20-csv", type=Path, help="write the real-data review queues to CSV")
    args = parser.parse_args()
    if args.offline and args.top20_csv:
        parser.error("--top20-csv requires the real-data benchmarks")
    cargo = shutil.which("cargo")
    if cargo is None:
        home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        executable = home / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        if not executable.is_file():
            parser.error("install Cargo or put it on PATH")
        cargo = str(executable)
    with threadpool_limits(limits=1):
        digits_benchmark(cargo)
        if not args.offline:
            real_benchmarks(cargo, args.top20_csv)
    print("Reference checks passed for the Cleanlab filter and the scikit-learn neighborhood order.")


if __name__ == "__main__":
    main()
