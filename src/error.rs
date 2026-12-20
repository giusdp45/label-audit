use std::fmt;

/// Invalid input to [`crate::find_label_issues`]. Row and column indices are zero-based.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AuditError {
    EmptyInput,
    RowCount {
        labels: usize,
        rows: usize,
    },
    TooFewColumns {
        classes: usize,
    },
    TooFewObservedClasses,
    RowWidth {
        row: usize,
        expected: usize,
        actual: usize,
    },
    LabelOutOfRange {
        row: usize,
        label: usize,
        classes: usize,
    },
    InvalidProbability {
        row: usize,
        column: usize,
        value: f64,
    },
    RowSum {
        row: usize,
        sum: f64,
    },
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "the dataset is empty"),
            Self::RowCount { labels, rows } => write!(f, "received {labels} labels and {rows} probability rows"),
            Self::TooFewColumns { classes } => write!(f, "at least two class columns are required, received {classes}"),
            Self::TooFewObservedClasses => write!(f, "at least two distinct given labels are required"),
            Self::RowWidth { row, expected, actual } => write!(f, "row {row} has {actual} columns, expected {expected}"),
            Self::LabelOutOfRange { row, label, classes } => write!(f, "label {label} at row {row} is outside 0..{classes}"),
            Self::InvalidProbability { row, column, value } => write!(f, "probability at row {row}, column {column} must be finite and in [0, 1], received {value}"),
            Self::RowSum { row, sum } => write!(f, "probabilities at row {row} sum to {sum}, expected 1"),
        }
    }
}

impl std::error::Error for AuditError {}
