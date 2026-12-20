//! Read headerless numeric CSV (given_label,p0,p1,...) on stdin and write the review queue.
use label_audit::{find_label_issues_with_ranking, Ranking};
use std::error::Error;
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let ranking = match args.as_slice() {
        [] => Ranking::SelfConfidence,
        [arg] if arg == "--neighborhood" => Ranking::Neighborhood,
        _ => return Err("usage: audit [--neighborhood] < probabilities.csv".into()),
    };
    let mut labels = Vec::new();
    let mut probabilities = Vec::new();
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let mut fields = line.split(',').map(str::trim);
        let label = fields
            .next()
            .unwrap_or("")
            .parse::<usize>()
            .map_err(|e| format!("invalid label on line {}: {e}", index + 1))?;
        let row: Vec<f64> = fields
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|e| format!("invalid probability on line {}: {e}", index + 1))?;
        labels.push(label);
        probabilities.push(row);
    }

    let report = find_label_issues_with_ranking(&labels, &probabilities, ranking)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "index,given_label,suggested_label,label_quality")?;
    for issue in report.issues {
        writeln!(
            output,
            "{},{},{},{}",
            issue.index, issue.given_label, issue.suggested_label, issue.label_quality
        )?;
    }
    output.flush()?;
    Ok(())
}
