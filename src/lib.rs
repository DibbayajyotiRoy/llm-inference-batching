//! Pure helpers (no GPU): timing statistics and output-correctness checks.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub median: f64,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
}

/// Summary statistics of a non-empty sample. `std` is the sample (n-1) standard deviation.
pub fn stats(xs: &[f64]) -> Stats {
    assert!(!xs.is_empty(), "stats of empty sample");
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let median = if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 };
    let mean = s.iter().sum::<f64>() / n as f64;
    let var = if n > 1 { s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64 } else { 0.0 };
    Stats { median, mean, std: var.sqrt(), min: s[0], max: s[n - 1] }
}

/// Aggregate throughput: every sequence in the batch produced `gen_tokens` tokens in `total_ms`.
pub fn tokens_per_sec(batch: usize, gen_tokens: usize, total_ms: f64) -> f64 {
    (batch * gen_tokens) as f64 / (total_ms / 1000.0)
}

/// Index of the first token where two sequences differ (length mismatch counts), or None if equal.
pub fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len())))
}

/// How many batch rows are token-for-token identical to `reference`.
pub fn rows_matching(rows: &[Vec<u32>], reference: &[u32]) -> usize {
    rows.iter().filter(|r| r.as_slice() == reference).count()
}
