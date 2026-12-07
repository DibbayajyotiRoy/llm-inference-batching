use llm_inference_batching::*;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-3, "{a} != {b}");
}

#[test]
fn stats_odd_median_unsorted() {
    let s = stats(&[9.0, 1.0, 5.0]);
    close(s.median, 5.0);
    close(s.mean, 5.0);
    close(s.min, 1.0);
    close(s.max, 9.0);
}

#[test]
fn stats_even_median() {
    close(stats(&[4.0, 1.0, 3.0, 2.0]).median, 2.5);
}

#[test]
fn stats_sample_std() {
    let s = stats(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    close(s.mean, 5.0);
    close(s.std, 2.13809); // sqrt(32/7)
}

#[test]
fn stats_single_element() {
    let s = stats(&[3.5]);
    close(s.std, 0.0);
    close(s.median, 3.5);
    close(s.min, s.max);
}

#[test]
#[should_panic]
fn stats_empty_panics() {
    stats(&[]);
}

#[test]
fn throughput() {
    close(tokens_per_sec(32, 64, 1000.0), 2048.0);
    close(tokens_per_sec(1, 100, 500.0), 200.0);
}

#[test]
fn divergence() {
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
    assert_eq!(first_divergence(&[9, 2], &[1, 2]), Some(0));
    assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
    assert_eq!(first_divergence(&[1, 2, 3], &[1]), Some(1));
    assert_eq!(first_divergence(&[], &[]), None);
    assert_eq!(first_divergence(&[], &[1]), Some(0));
}

#[test]
fn matching_rows() {
    let r = vec![vec![1, 2], vec![1, 2], vec![1, 3], vec![1]];
    assert_eq!(rows_matching(&r, &[1, 2]), 2);
    assert_eq!(rows_matching(&r, &[7]), 0);
    assert_eq!(rows_matching(&[vec![5], vec![5]], &[5]), 2);
    assert_eq!(rows_matching(&[], &[5]), 0);
}
