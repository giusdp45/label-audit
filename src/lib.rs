//! Rank potentially mislabeled examples in a single-label classification dataset.
//! See [`find_label_issues`] for the input format and a worked example.

mod error;
mod neighborhood;

pub use error::AuditError;
use std::collections::BTreeMap;

// Match Cleanlab's numerical conventions at class thresholds and prediction ties.
const COMPARISON_EPSILON: f64 = 1e-6;
const ROW_SUM_TOLERANCE: f64 = 1e-5;

/// One example to review.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelIssue {
    /// Zero-based row in the input.
    pub index: usize,
    /// Label supplied by the caller.
    pub given_label: usize,
    /// Class with the highest model probability. Exact ties favor the lowest index.
    pub suggested_label: usize,
    /// Probability the model assigned to the given label, in either ranking mode.
    pub label_quality: f64,
}

/// Number of flagged rows sharing one given label and one suggested label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassPair {
    pub given_label: usize,
    pub suggested_label: usize,
    pub count: usize,
}

/// Ranked examples and the most frequent label substitutions among them.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditReport {
    /// Sorted in review order according to the requested [`Ranking`].
    pub issues: Vec<LabelIssue>,
    /// Sorted by descending count, then by given and suggested label.
    pub class_pairs: Vec<ClassPair>,
}

/// Find likely label errors using class-specific confidence thresholds.
///
/// Supply one probability row per label. Column `c` must always mean class `c`.
/// Each prediction should come from a model that did not train on that row,
/// for example from the held-out fold in cross-validation.
///
/// For class `c`, the threshold is the mean probability assigned to `c`
/// among rows labeled `c`. When exactly one class clears its threshold,
/// that class supplies the confident assignment. When several qualify, the
/// highest model probability supplies the assignment. A row is flagged only
/// when its confident assignment differs from its label and the model also
/// favors a different label after a small numerical tie allowance.
///
/// Filtering corresponds to Cleanlab's `confident_learning` mode and ranking
/// to `self_confidence`. A suggestion is the model's highest-probability class.
/// The class-pair counts describe the review queue.
///
/// # Errors
///
/// Returns an [`AuditError`] for empty or misaligned input, fewer than two
/// observed classes, ragged rows, labels outside the column range, or invalid
/// probabilities. Values must be finite, in `[0, 1]`, and each row must sum to
/// one within `1e-5`. Extra columns for unobserved classes are permitted.
///
/// # Examples
///
/// ```
/// use label_audit::find_label_issues;
///
/// let labels = [0, 0, 1, 1];
/// let probabilities = [[0.95, 0.05], [0.02, 0.98], [0.05, 0.95], [0.10, 0.90]];
/// let report = find_label_issues(&labels, &probabilities)?;
/// assert_eq!(report.issues.len(), 1);
/// let issue = &report.issues[0];
/// assert_eq!((issue.index, issue.given_label, issue.suggested_label), (1, 0, 1));
/// assert_eq!(issue.label_quality, 0.02);
/// # Ok::<(), label_audit::AuditError>(())
/// ```
pub fn find_label_issues<R: AsRef<[f64]>>(
    labels: &[usize],
    probabilities: &[R],
) -> Result<AuditReport, AuditError> {
    find_label_issues_with_ranking(labels, probabilities, Ranking::SelfConfidence)
}

/// How to order examples selected by the confident-learning filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ranking {
    /// Lowest probability of the given label first. Ties use input order.
    SelfConfidence,
    /// Compare a flagged row to nearby predictions where the model and label agree.
    /// Look up the ten nearest such rows in each of the given and suggested classes,
    /// using Euclidean distance between centered log probability vectors.
    /// Larger ratios of mean distance to the given class over mean distance to
    /// the suggested class rank first. Smaller groups use every available neighbor.
    /// Rows missing either reference group rank last. Ties use input order.
    Neighborhood,
}

/// Audit the same inputs as [`find_label_issues`] and choose the review order.
///
/// Both modes select the same issues, suggest the same labels, and return the
/// original model probabilities in [`LabelIssue::label_quality`].
///
/// # Errors
///
/// Returns the same validation errors as [`find_label_issues`].
pub fn find_label_issues_with_ranking<R: AsRef<[f64]>>(
    labels: &[usize],
    probabilities: &[R],
    ranking: Ranking,
) -> Result<AuditReport, AuditError> {
    let thresholds = class_thresholds(labels, probabilities)?;
    let mut issues = Vec::new();
    let mut counts = BTreeMap::new();

    for (index, (&given, row)) in labels.iter().zip(probabilities).enumerate() {
        let row = row.as_ref();
        if let Some(suggested) = issue_suggestion(given, row, &thresholds) {
            issues.push(LabelIssue {
                index,
                given_label: given,
                suggested_label: suggested,
                label_quality: row[given],
            });
            *counts.entry((given, suggested)).or_insert(0) += 1;
        }
    }

    match ranking {
        Ranking::SelfConfidence => issues.sort_by(|a, b| {
            a.label_quality
                .partial_cmp(&b.label_quality)
                .expect("validated probabilities are finite")
                .then_with(|| a.index.cmp(&b.index))
        }),
        Ranking::Neighborhood => neighborhood::rank(&mut issues, labels, probabilities),
    }
    let mut class_pairs: Vec<_> = counts
        .into_iter()
        .map(|((given_label, suggested_label), count)| ClassPair {
            given_label,
            suggested_label,
            count,
        })
        .collect();
    // The map's lexicographic order breaks count ties in this stable sort.
    class_pairs.sort_by_key(|pair| std::cmp::Reverse(pair.count));
    Ok(AuditReport {
        issues,
        class_pairs,
    })
}

fn class_thresholds<R: AsRef<[f64]>>(
    labels: &[usize],
    probabilities: &[R],
) -> Result<Vec<f64>, AuditError> {
    if labels.len() != probabilities.len() {
        return Err(AuditError::RowCount {
            labels: labels.len(),
            rows: probabilities.len(),
        });
    }
    let first = probabilities.first().ok_or(AuditError::EmptyInput)?;
    let classes = first.as_ref().len();
    if classes < 2 {
        return Err(AuditError::TooFewColumns { classes });
    }
    let mut sums = vec![0.0; classes];
    let mut counts = vec![0usize; classes];
    for (index, (&label, row)) in labels.iter().zip(probabilities).enumerate() {
        let row = row.as_ref();
        if row.len() != classes {
            return Err(AuditError::RowWidth {
                row: index,
                expected: classes,
                actual: row.len(),
            });
        }
        if label >= classes {
            return Err(AuditError::LabelOutOfRange {
                row: index,
                label,
                classes,
            });
        }
        let mut sum = 0.0;
        for (column, &p) in row.iter().enumerate() {
            if !(0.0..=1.0).contains(&p) {
                return Err(AuditError::InvalidProbability {
                    row: index,
                    column,
                    value: p,
                });
            }
            sum += p;
        }
        if (sum - 1.0).abs() > ROW_SUM_TOLERANCE {
            return Err(AuditError::RowSum { row: index, sum });
        }
        sums[label] += row[label];
        counts[label] += 1;
    }
    if counts.iter().filter(|&&n| n > 0).count() < 2 {
        return Err(AuditError::TooFewObservedClasses);
    }
    for (threshold, count) in sums.iter_mut().zip(counts) {
        *threshold = if count == 0 {
            f64::INFINITY
        } else {
            (*threshold / count as f64).max(2.0 * COMPARISON_EPSILON)
        };
    }
    Ok(sums)
}

fn strongest_class(row: &[f64]) -> usize {
    let mut best = 0;
    for class in 1..row.len() {
        if row[class] > row[best] {
            best = class;
        }
    }
    best
}

fn issue_suggestion(given: usize, row: &[f64], thresholds: &[f64]) -> Option<usize> {
    let best = strongest_class(row);
    // Favor the given label in near ties. At the exact boundary the first maximum wins.
    let boosted = row[given] + COMPARISON_EPSILON;
    if boosted > row[best] || (boosted == row[best] && given <= best) {
        return None;
    }
    let mut qualified =
        (0..row.len()).filter(|&class| row[class] >= thresholds[class] - COMPARISON_EPSILON);
    let first = qualified.next()?;
    let assignment = if qualified.next().is_some() {
        best
    } else {
        first
    };
    (assignment != given).then_some(best)
}
