use label_audit::{
    find_label_issues, find_label_issues_with_ranking, AuditError, ClassPair, Ranking,
};

#[test]
fn ranks_swaps_and_counts_directed_class_pairs() {
    let labels = [0, 1, 2, 0, 1, 0, 2];
    let rows = [
        [0.96, 0.02, 0.02],
        [0.03, 0.96, 0.01],
        [0.02, 0.02, 0.96],
        [0.04, 0.94, 0.02],
        [0.94, 0.04, 0.02],
        [0.01, 0.97, 0.02],
        [0.97, 0.02, 0.01],
    ];
    let report = find_label_issues(&labels, &rows).unwrap();
    let ranked: Vec<_> = report
        .issues
        .iter()
        .map(|r| (r.index, r.given_label, r.suggested_label, r.label_quality))
        .collect();
    assert_eq!(
        ranked,
        [
            (5, 0, 1, 0.01),
            (6, 2, 0, 0.01),
            (3, 0, 1, 0.04),
            (4, 1, 0, 0.04)
        ]
    );
    assert_eq!(
        report.class_pairs,
        [
            ClassPair {
                given_label: 0,
                suggested_label: 1,
                count: 2
            },
            ClassPair {
                given_label: 1,
                suggested_label: 0,
                count: 1
            },
            ClassPair {
                given_label: 2,
                suggested_label: 0,
                count: 1
            },
        ]
    );
}

#[test]
fn class_thresholds_can_abstain_on_model_disagreements() {
    let rows = [[0.99, 0.01], [0.55, 0.45], [0.80, 0.20]];
    // On row 1 only its given class clears its threshold; on row 2 neither does.
    let report = find_label_issues(&[0, 1, 1], &rows).unwrap();
    assert!(report.issues.is_empty());
    assert!(report.class_pairs.is_empty());
}

#[test]
fn sole_confident_class_can_differ_from_the_model_suggestion() {
    let rows = [
        [0.03, 0.02, 0.95],
        [0.30, 0.40, 0.30],
        [0.80, 0.10, 0.10],
        [0.10, 0.41, 0.49],
    ];
    // For row 3, only class 1 qualifies. Class 2 has the highest probability.
    let report = find_label_issues(&[2, 1, 0, 0], &rows).unwrap();
    assert_eq!(report.issues.len(), 1);
    assert_eq!(
        (report.issues[0].index, report.issues[0].suggested_label),
        (3, 2)
    );
}

#[test]
fn when_several_classes_qualify_the_first_maximum_wins() {
    let rows = [[0.3, 0.4, 0.3], [0.3, 0.3, 0.4], [0.1, 0.45, 0.45]];
    let report = find_label_issues(&[1, 2, 0], &rows).unwrap();
    assert_eq!(report.issues.len(), 1);
    assert_eq!(
        (report.issues[0].index, report.issues[0].suggested_label),
        (2, 1)
    );
}

#[test]
fn ties_and_near_ties_with_the_given_label_are_retained() {
    let rows = [[0.5, 0.5], [0.5000002, 0.4999998], [0.4999998, 0.5000002]];
    assert!(find_label_issues(&[0, 1, 0], &rows)
        .unwrap()
        .issues
        .is_empty());
}

#[test]
fn accepts_unused_columns_and_handles_zero_probabilities() {
    let rows = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ];
    let report = find_label_issues(&[0, 2, 0, 2], &rows).unwrap();
    assert_eq!(report.issues.len(), 1);
    assert_eq!(
        (report.issues[0].index, report.issues[0].suggested_label),
        (2, 2)
    );
    assert_eq!(report.issues[0].label_quality, 0.0);
}

#[test]
fn perfect_predictions_produce_an_empty_report() {
    assert!(find_label_issues(&[0, 1], &[[1.0, 0.0], [0.0, 1.0]])
        .unwrap()
        .issues
        .is_empty());
}

#[test]
fn neighborhood_reorders_the_same_flags_and_preserves_probability_and_ties() {
    let labels = [0, 1, 0, 0, 0];
    let rows = [
        [0.98, 0.02],
        [0.25, 0.75],
        [0.005, 0.995],
        [0.25, 0.75],
        [0.25, 0.75],
    ];
    let previous = find_label_issues(&labels, &rows).unwrap();
    assert_eq!(
        previous,
        find_label_issues_with_ranking(&labels, &rows, Ranking::SelfConfidence).unwrap()
    );
    let mut ranked = find_label_issues_with_ranking(&labels, &rows, Ranking::Neighborhood).unwrap();
    assert_eq!(
        previous.issues.iter().map(|r| r.index).collect::<Vec<_>>(),
        [2, 3, 4]
    );
    // Both rows exactly match the agreeing reference for class 1.
    assert_eq!(
        ranked.issues.iter().map(|r| r.index).collect::<Vec<_>>(),
        [3, 4, 2]
    );
    ranked.issues.sort_by_key(|r| r.index);
    assert_eq!(ranked, previous);
}

#[test]
fn missing_reference_classes_follow_supported_flags_in_input_order() {
    let labels = [0, 1, 2, 2, 0];
    let rows = [
        [0.96, 0.03, 0.01],
        [0.01, 0.98, 0.01],
        [0.97, 0.02, 0.01],
        [0.0, 0.99, 0.01],
        [0.01, 0.98, 0.01],
    ];
    let ranked = find_label_issues_with_ranking(&labels, &rows, Ranking::Neighborhood).unwrap();
    assert_eq!(
        ranked.issues.iter().map(|r| r.index).collect::<Vec<_>>(),
        [4, 2, 3]
    );
}

#[test]
fn validates_dataset_shape_and_labels() {
    let rows = [[0.5, 0.5], [0.5, 0.5]];
    assert_eq!(
        find_label_issues::<[f64; 2]>(&[], &[]),
        Err(AuditError::EmptyInput)
    );
    assert_eq!(
        find_label_issues(&[0], &rows),
        Err(AuditError::RowCount { labels: 1, rows: 2 })
    );
    assert_eq!(
        find_label_issues(&[0], &[[1.0]]),
        Err(AuditError::TooFewColumns { classes: 1 })
    );
    assert_eq!(
        find_label_issues(&[1, 1], &rows),
        Err(AuditError::TooFewObservedClasses)
    );
    assert_eq!(
        find_label_issues(&[0, 2], &rows),
        Err(AuditError::LabelOutOfRange {
            row: 1,
            label: 2,
            classes: 2
        })
    );
    let ragged: &[&[f64]] = &[&[0.5, 0.5], &[1.0]];
    assert_eq!(
        find_label_issues(&[0, 1], ragged),
        Err(AuditError::RowWidth {
            row: 1,
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn rejects_invalid_probability_values_and_row_sums() {
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
        assert!(matches!(
            find_label_issues(&[0, 1], &[[0.5, 0.5], [p, 0.5]]),
            Err(AuditError::InvalidProbability {
                row: 1,
                column: 0,
                ..
            })
        ));
    }
    assert_eq!(
        find_label_issues(&[0, 1], &[[1.0, 0.0], [0.25, 0.25]]),
        Err(AuditError::RowSum { row: 1, sum: 0.5 })
    );
}
