//! Renders plots/step_latency.png and plots/throughput.png from results/<gpu>/{benchmark,iterations}.csv.
//! Usage: cargo run --release --bin plot [results-dir] [plots-dir]

use anyhow::{Context, Result, ensure};
use plotters::prelude::*;
use std::{fs, path::Path};

#[derive(serde::Deserialize)]
struct Row {
    gpu: String,
    batch_size: usize,
    decode_step_ms: f64,
    tokens_per_sec: f64,
}

fn read(path: &Path) -> Result<Vec<Row>> {
    csv::Reader::from_path(path)?.deserialize().collect::<Result<_, _>>().with_context(|| format!("reading {}", path.display()))
}

/// One series per GPU: (batch, median, min, max), median from benchmark.csv, range from iterations.csv.
type Series = (String, Vec<(f64, f64, f64, f64)>);

fn series(results: &Path, metric: fn(&Row) -> f64) -> Result<Vec<Series>> {
    let mut out = vec![];
    let entries = fs::read_dir(results).with_context(|| format!("no results dir {} (run ./bench.sh first)", results.display()))?;
    for dir in entries.flatten().map(|e| e.path()).filter(|p| p.join("benchmark.csv").exists()) {
        let summary = read(&dir.join("benchmark.csv"))?;
        let iters = read(&dir.join("iterations.csv"))?;
        let points = summary.iter().map(|s| {
            let vals: Vec<f64> = iters.iter().filter(|r| r.batch_size == s.batch_size).map(metric).collect();
            let (lo, hi) = vals.iter().fold((metric(s), metric(s)), |(a, b), &v| (a.min(v), b.max(v)));
            (s.batch_size as f64, metric(s), lo, hi)
        }).collect();
        out.push((summary[0].gpu.clone(), points));
    }
    ensure!(!out.is_empty(), "no results under {}/*/benchmark.csv (run ./bench.sh first)", results.display());
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn draw(path: &Path, title: &str, y_label: &str, data: &[Series]) -> Result<()> {
    let y_max = data.iter().flat_map(|(_, p)| p.iter().map(|q| q.3)).fold(0.0, f64::max) * 1.15;
    let root = BitMapBackend::new(path, (1000, 650)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 26))
        .margin(20).x_label_area_size(50).y_label_area_size(80)
        .build_cartesian_2d((0.8f64..40.0).log_scale().with_key_points(vec![1.0, 8.0, 32.0]), 0.0..y_max)?;
    chart.configure_mesh().x_desc("Batch size (sequences)").y_desc(y_label).x_label_formatter(&|x| format!("{x}")).draw()?;
    for (i, (gpu, pts)) in data.iter().enumerate() {
        let color = Palette99::pick(i).to_rgba();
        chart.draw_series(LineSeries::new(pts.iter().map(|p| (p.0, p.1)), color.stroke_width(2)))?
            .label(gpu).legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2)));
        chart.draw_series(pts.iter().map(|p| ErrorBar::new_vertical(p.0, p.2, p.1, p.3, color.stroke_width(2), 10)))?;
        chart.draw_series(pts.iter().map(|p| Text::new(format!("{:.1}", p.1), (p.0 * 1.06, p.1 - y_max * 0.05), ("sans-serif", 16))))?;
    }
    chart.configure_series_labels().border_style(BLACK).background_style(WHITE).draw()?;
    root.present()?;
    println!("wrote {}", path.display());
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let results = args.next().unwrap_or_else(|| "results".into());
    let plots = args.next().unwrap_or_else(|| "plots".into());
    let (results, plots) = (Path::new(&results), Path::new(&plots));
    fs::create_dir_all(plots)?;
    draw(&plots.join("step_latency.png"), "Decode step latency vs batch size", "ms per decode step (median)",
        &series(results, |r| r.decode_step_ms)?)?;
    draw(&plots.join("throughput.png"), "Aggregate throughput vs batch size", "generated tokens/sec (median)",
        &series(results, |r| r.tokens_per_sec)?)
}
