# label-audit

`label-audit` is a dependency-free library written in **Rust**. It uses a classifier's predictions to find likely labeling mistakes and rank examples for human review. For each flagged example, it returns the row number, recorded label, suggested label, and the probability the model assigned to the recorded label.

For example, a support ticket that says “I was charged twice” might be labeled “login problem.” If the model strongly favors “billing,” the library can flag that ticket for a reviewer.

[Install from crates.io](https://crates.io/crates/label-audit) · [API documentation](https://docs.rs/label-audit) · [Source on GitHub](https://github.com/giusdp45/label-audit)

## License and citation

The [MIT License](https://opensource.org/license/mit) permits commercial and noncommercial use, modification, and redistribution. Include the copyright and permission notices with copies or substantial portions of the software.

If you use this library in a project or publication, please cite the version you used. A suggested citation for this release is

> label-audit contributors (2026). *label-audit: A Rust library for detecting likely classification label errors* (v0.2.1) [Software]. [GitHub](https://github.com/giusdp45/label-audit).

## Audit a dataset

Install with `cargo add label-audit`. For a local checkout, use `cargo add --path <path-to-checkout>`.

Pass one row of probabilities per example, with column indices corresponding to class IDs. For training data, use out-of-fold predictions so that the model predicting each example was trained on other examples.

```rust
use label_audit::{find_label_issues, AuditError};

fn main() -> Result<(), AuditError> {
    let labels = [0, 0, 1, 1];
    let probabilities = [
        [0.95, 0.05],
        [0.02, 0.98],
        [0.05, 0.95],
        [0.10, 0.90],
    ];

    let report = find_label_issues(&labels, &probabilities)?;
    let issue = &report.issues[0];
    assert_eq!((issue.index, issue.given_label, issue.suggested_label), (1, 0, 1));
    assert_eq!(issue.label_quality, 0.02);
    assert_eq!(report.class_pairs[0].count, 1);
    Ok(())
}
```

In this example, row 1 was labeled 0 and the model assigned it a 2% probability of class 0. The filter uses the typical confidence for **each class** to decide which disagreements merit review. It orders flagged rows by the probability of their given label, lowest first. Ties use the original row order. The suggested label is the model's highest-probability class. This implements the `confident_learning` filter and `self_confidence` ranking for single-label binary and multiclass data. [Method paper](https://arxiv.org/abs/1911.00068) · [Cleanlab filter documentation](https://docs.cleanlab.ai/stable/cleanlab/filter.html)

### Rank by nearby predictions

`Ranking::Neighborhood` moves a flagged example up when its predictions look more like those of nearby examples of the suggested class than of the recorded class. It uses just the supplied probabilities and recorded labels.

```rust
use label_audit::{find_label_issues_with_ranking, Ranking};

let report = find_label_issues_with_ranking(&labels, &probabilities, Ranking::Neighborhood)?;
```

The reference examples are rows where the model's first-choice class agrees with the recorded label. The library takes the logarithm of each class probability (floor `1e-12`) and subtracts the row's mean log probability. For each flag it finds the ten nearest references in each of the two relevant classes by Euclidean distance. It ranks by the ratio of the two mean distances, given class over suggested class (denominator floor `1e-12`), largest first. Small groups use all their references. A missing group puts the row after all scored rows, and ties use input order. This mode stores transformed reference rows and scans the two class groups for each flag. The distance ratio uses the same general idea as trust scores. [Jiang et al.](https://proceedings.neurips.cc/paper/2018/hash/7180cffd6a8e829dacfc2a31b3f72ece-Abstract.html)

The `audit` example also accepts headerless numeric CSV on standard input. Each line contains a given label followed by one probability per class. Add `-- --neighborhood` to select the new order.

```sh
cargo run --quiet --example audit < probabilities.csv
```

## Test detection quality

```sh
cargo test --locked
uv run --python 3.12 evaluation/evaluate.py --top20-csv evaluation/top20.csv
```

The first command runs the Rust tests, including the public API example. The second checks the default ranking against Cleanlab 2.9.0 and the complete neighborhood ranking against an independent scikit-learn nearest-neighbor implementation. It also checks every suggested class and given-label probability. To run just the bundled digits data, use `--offline` in place of `--top20-csv evaluation/top20.csv`.

### Real label mistakes in the first 20 reviews

The simple baseline orders all model disagreements by the probability of the suggested class minus the probability of the recorded class. Every method receives the same probabilities. Each queue is selected from the full dataset before the evaluator opens its review records.

| Dataset | Use | Neighborhood | Default | Disagreement |
| --- | --- | ---: | ---: | ---: |
| CIFAR-10 | Ranking development | 7/20 | 6/20 | 6/20 |
| CIFAR-100 | Held out | 6/20 | 6/20 | 8/20 |
| MNIST | Held out | 8/20 | 8/20 | 8/20 |
| CIFAR-10N aggregate, ResNet-18 | Held out | 20/20 | 20/20 | 20/20 |

On CIFAR-10, the neighborhood and baseline queues shared ten rows. The new queue gained four confirmed errors and gave up three. We tried nine scoring rules on this development dataset, including probability odds, class-pair adjustments, entropy, and distances to class centers or neighbors. We froze the ten-neighbor rule before testing the other datasets. Across the three held-out queues it found **34 errors in 60 reviews**, compared with **36 in 60** for disagreement.

On MNIST, the Rust filter returned only 15 flags, seven of which had a rejected label. For the equal-budget comparison, the evaluator filled the five open slots with the first unused baseline disagreements, adding one confirmed error. The CSV marks these rows as `baseline-fill`. The library itself returns the 15 flags.

For CIFAR-10, CIFAR-100, and MNIST, an error means that a majority of the five reviewers chose either the alternative alone or neither label. Endorsing a specific replacement is a separate outcome. On CIFAR-10 only two suggested replacements in each queue received majority support. The published panels cover preselected candidates. All selected rows had votes, including the baseline fills. [Published predictions and reviews](https://github.com/cleanlab/label-errors) · [Voting protocol](https://github.com/cleanlab/label-errors/tree/main/mturk)

For CIFAR-10N, an error means that the aggregated human annotation differs from the benchmark reference label. Every row has a reference. Both methods found errors in all 20 slots, although they selected disjoint sets of images. The reference agreed with 19 of the neighborhood suggestions and 20 of the baseline suggestions. [Human annotations](https://github.com/UCSC-REAL/cifar-10-100n) · [Out-of-fold predictions](https://github.com/cleanlab/label-error-detection-benchmarks)

The CSV records the dataset index, rank, labels, and verdict for each selection. An empty verdict means the source has no review for that row. [Per-row results](evaluation/top20.csv)

### Known swaps on handwritten digits

Each run changes 180 of 1,797 labels **before** fitting a classifier. Five-fold cross-validation trains both the scaler and logistic regression only on each fold's training rows, using the changed labels. The original labels are used to measure recovery. The baseline flags every disagreement between the given and predicted label, ranking by the probability gap. [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

| Injected mistakes | Method | Swaps in first 20 reviews per run | Swaps among all flags (precision) | Swaps found (recall) |
| --- | --- | ---: | ---: | ---: |
| Random wrong class | Neighborhood | 60/60 | 411/478 (86.0%) | 411/540 (76.1%) |
| Random wrong class | Default | 57/60 | 411/478 (86.0%) | 411/540 (76.1%) |
| Random wrong class | Disagreement | 54/60 | 539/901 (59.8%) | 539/540 (99.8%) |
| Fixed wrong class for each digit | Neighborhood | 57/60 | 422/551 (76.6%) | 422/540 (78.1%) |
| Fixed wrong class for each digit | Default | 46/60 | 422/551 (76.6%) | 422/540 (78.1%) |
| Fixed wrong class for each digit | Disagreement | 57/60 | 519/953 (54.5%) | 519/540 (96.1%) |

Counts are pooled over seeds 7, 42, and 2026. A random review of 20 rows would find about two injected swaps per run. With zero injected swaps, the library flagged six of the 1,797 original labels. Those six have no independent human verdict in this experiment.

For a new dataset, choose the review budget before scoring. Have reviewers label those examples without seeing the model's suggestion, alongside a random sample of unflagged examples. Compare confirmed errors per review against the disagreement baseline. The unflagged sample helps estimate how many errors the filter missed.
