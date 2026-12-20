use crate::{strongest_class, LabelIssue};

const NEIGHBORS: usize = 10;
const PROBABILITY_FLOOR: f64 = 1e-12;
const DISTANCE_FLOOR: f64 = 1e-12;

pub(super) fn rank<R: AsRef<[f64]>>(issues: &mut [LabelIssue], labels: &[usize], rows: &[R]) {
    if issues.len() < 2 {
        return;
    }
    let classes = rows[0].as_ref().len();
    let mut references = vec![Vec::new(); classes];
    let mut profile = vec![0.0; classes];
    for (&given, row) in labels.iter().zip(rows) {
        let row = row.as_ref();
        if strongest_class(row) == given {
            centered_log_probabilities(row, &mut profile);
            references[given].extend_from_slice(&profile);
        }
    }

    // Every supported ratio is non-negative. Unsupported rows follow all scored rows.
    let mut scores = vec![f64::NEG_INFINITY; rows.len()];
    for issue in issues.iter() {
        let own = &references[issue.given_label];
        let suggested = &references[issue.suggested_label];
        if own.is_empty() || suggested.is_empty() {
            continue;
        }
        centered_log_probabilities(rows[issue.index].as_ref(), &mut profile);
        let own_distance = mean_neighbor_distance(&profile, own);
        let suggested_distance = mean_neighbor_distance(&profile, suggested);
        scores[issue.index] = own_distance / suggested_distance.max(DISTANCE_FLOOR);
    }
    issues.sort_unstable_by(|a, b| {
        scores[b.index]
            .total_cmp(&scores[a.index])
            .then_with(|| a.index.cmp(&b.index))
    });
}

fn centered_log_probabilities(row: &[f64], out: &mut [f64]) {
    for (dest, &p) in out.iter_mut().zip(row) {
        *dest = p.max(PROBABILITY_FLOOR).ln();
    }
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    for value in out {
        *value -= mean;
    }
}

/// References are consecutive class-width rows. Keep only the nearest ten,
/// comparing squared distances so only retained distances need square roots.
fn mean_neighbor_distance(query: &[f64], references: &[f64]) -> f64 {
    let count = NEIGHBORS.min(references.len() / query.len());
    let mut nearest = [f64::INFINITY; NEIGHBORS];
    let mut farthest = 0;
    for reference in references.chunks_exact(query.len()) {
        let squared = query
            .iter()
            .zip(reference)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>();
        if squared < nearest[farthest] {
            nearest[farthest] = squared;
            farthest = 0;
            for i in 1..count {
                if nearest[i] > nearest[farthest] {
                    farthest = i;
                }
            }
        }
    }
    nearest[..count].iter().map(|d| d.sqrt()).sum::<f64>() / count as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn averages_the_ten_closest_euclidean_distances() {
        let references = [
            100.0, 8.0, 1.0, 6.0, 3.0, 9.0, 5.0, 2.0, 7.0, 4.0, 10.0, 200.0,
        ];
        assert_eq!(mean_neighbor_distance(&[0.0], &references), 5.5);
        assert_eq!(mean_neighbor_distance(&[0.0, 0.0], &[3.0, 4.0]), 5.0);
    }
}
