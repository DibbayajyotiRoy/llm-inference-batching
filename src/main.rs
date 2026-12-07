//! Batched inference benchmark: Qwen2.5-0.5B, FP16, Candle CUDA.
//! Usage: llm-inference-batching <gpu-label> <batch-size>
//! Run one batch size per process so peak VRAM is not polluted by earlier runs (see bench.sh).

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
use hf_hub::api::sync::Api;
use llm_inference_batching::{first_divergence, rows_matching, stats, tokens_per_sec};
use nvml_wrapper::{Nvml, enum_wrappers::device::{Clock, TemperatureSensor}};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::{fs, path::Path, thread, time::{Duration, Instant}};
use tokenizers::Tokenizer;

const MODEL: &str = "Qwen/Qwen2.5-0.5B";
const PROMPT: &str = "The history of computing began with mechanical calculators, and today modern GPUs";
const GEN_TOKENS: usize = 64; // 1 from prefill + 63 decode steps
const WARMUP: usize = 3;
const ITERS: usize = 10;

struct Run {
    prefill_ms: f64,
    decode_ms: f64,
    tokens: Vec<Vec<u32>>, // [batch][GEN_TOKENS]
}

/// One batched greedy generation. The whole batch goes through each forward call as a single [B, L] tensor.
/// All prompts are identical, so no padding is needed and the model's causal mask covers every row.
fn generate(model: &mut ModelForCausalLM, prompt: &[u32], batch: usize, dev: &Device) -> Result<Run> {
    model.clear_kv_cache();
    let input = Tensor::new(prompt, dev)?.unsqueeze(0)?.repeat((batch, 1))?;
    dev.synchronize()?;
    let t0 = Instant::now();
    let mut next = model.forward(&input, 0)?.squeeze(1)?.argmax(D::Minus1)?; // [B]
    dev.synchronize()?;
    let t1 = Instant::now();
    let mut out = vec![next.clone()];
    for step in 0..GEN_TOKENS - 1 {
        // Tokens stay on the GPU: no per-step host readback inside the timed loop.
        next = model.forward(&next.unsqueeze(1)?, prompt.len() + step)?.squeeze(1)?.argmax(D::Minus1)?;
        out.push(next.clone());
    }
    dev.synchronize()?;
    let t2 = Instant::now();
    let tokens = Tensor::stack(&out, 1)?.to_vec2::<u32>()?;
    ensure!(tokens.len() == batch && tokens.iter().all(|r| r.len() == GEN_TOKENS), "bad output shape");
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    Ok(Run { prefill_ms: ms(t1 - t0), decode_ms: ms(t2 - t1), tokens })
}

fn append_csv<T: serde::Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let new = !path.exists();
    let file = fs::OpenOptions::new().create(true).append(true).open(path)?;
    let mut w = csv::WriterBuilder::new().has_headers(new).from_writer(file);
    rows.iter().try_for_each(|r| w.serialize(r))?;
    Ok(w.flush()?)
}

#[derive(serde::Serialize)]
struct Summary<'a> {
    gpu: &'a str,
    batch_size: usize,
    prefill_ms: f64,
    decode_step_ms: f64,
    total_time_ms: f64,
    tokens_per_sec: f64,
    peak_vram_mb: f64,
}

#[derive(serde::Serialize)]
struct Iteration<'a> {
    gpu: &'a str,
    batch_size: usize,
    iter: usize,
    prefill_ms: f64,
    decode_step_ms: f64,
    total_time_ms: f64,
    tokens_per_sec: f64,
}

struct Monitor {
    base: u64,
    peak: AtomicU64,
    min_clock: AtomicU64,
    max_temp: AtomicU64,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let gpu = args.next().unwrap_or_else(|| "rtx-3070ti".into());
    let batch: usize = args.next().unwrap_or_else(|| "1".into()).parse().context("batch size must be an integer")?;
    ensure!(batch > 0, "batch size must be > 0");

    // NVML device-level sampler. Baseline is taken before CUDA init, so the peak delta includes context + weights.
    let nvml = Nvml::init().context("NVML init failed")?;
    let nv = nvml.device_by_index(0)?;
    let cc = nv.cuda_compute_capability()?;
    println!("GPU: {} (SM {}.{}) | batch {batch}", nv.name()?, cc.major, cc.minor);
    let base = nv.memory_info()?.used;
    let mon = Monitor { base, peak: AtomicU64::new(base), min_clock: AtomicU64::new(u64::MAX), max_temp: AtomicU64::new(0) };
    let stop = AtomicBool::new(false);

    thread::scope(|s| {
        s.spawn(|| {
            // ponytail: 1 ms polling can miss sub-ms spikes; the peak is a lower bound.
            while !stop.load(Relaxed) {
                if let Ok(m) = nv.memory_info() { mon.peak.fetch_max(m.used, Relaxed); }
                thread::sleep(Duration::from_millis(1));
            }
        });
        let result = bench(&gpu, batch, &nv, &mon);
        stop.store(true, Relaxed);
        result
    })
}

fn bench(gpu: &str, batch: usize, nv: &nvml_wrapper::Device, mon: &Monitor) -> Result<()> {
    let dev = Device::new_cuda(0).context("failed to open CUDA device 0")?;
    let repo = Api::new()?.model(MODEL.into());
    let cfg: Config = serde_json::from_slice(&fs::read(repo.get("config.json")?)?)?;
    repo.get("tokenizer_config.json")?;
    let tok = Tokenizer::from_file(repo.get("tokenizer.json")?).map_err(anyhow::Error::msg)?;
    // The checkpoint is stored as BF16; VarBuilder casts every tensor to F16 on load.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[repo.get("model.safetensors")?], DType::F16, &dev)? };
    ensure!(vb.dtype() == DType::F16, "weights not loaded as F16");
    let mut model = ModelForCausalLM::new(&cfg, vb)?;
    let prompt = tok.encode(PROMPT, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    println!("prompt: {} tokens, generating {GEN_TOKENS} per sequence", prompt.len());

    // --- Correctness evals (untimed) ---
    let reference = generate(&mut model, &prompt, 1, &dev)?.tokens.remove(0);
    println!("batch-1 output: {:?}", tok.decode(&reference, true).map_err(anyhow::Error::msg)?);
    let check = generate(&mut model, &prompt, batch, &dev)?.tokens;
    let same = rows_matching(&check, &check[0]);
    ensure!(same == batch, "rows of an identical-prompt batch differ: {same}/{batch} equal row 0");
    match first_divergence(&check[0], &reference) {
        None => println!("eval: all {batch} rows identical to each other and to the batch-1 reference"),
        Some(0) => anyhow::bail!("batched first token differs from the batch-1 reference"),
        Some(i) => println!("eval: all {batch} rows identical; diverge from batch-1 reference at token {i}/{GEN_TOKENS} (FP16 kernel-shape effect)"),
    }

    // --- Benchmark ---
    for _ in 0..WARMUP { generate(&mut model, &prompt, batch, &dev)?; }
    let mut iters = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        let r = generate(&mut model, &prompt, batch, &dev)?;
        if let Ok(c) = nv.clock_info(Clock::SM) { mon.min_clock.fetch_min(c as u64, Relaxed); }
        if let Ok(t) = nv.temperature(TemperatureSensor::Gpu) { mon.max_temp.fetch_max(t as u64, Relaxed); }
        let total = r.prefill_ms + r.decode_ms;
        iters.push(Iteration {
            gpu, batch_size: batch, iter: i,
            prefill_ms: r.prefill_ms,
            decode_step_ms: r.decode_ms / (GEN_TOKENS - 1) as f64,
            total_time_ms: total,
            tokens_per_sec: tokens_per_sec(batch, GEN_TOKENS, total),
        });
    }

    let col = |f: fn(&Iteration) -> f64| stats(&iters.iter().map(f).collect::<Vec<_>>());
    let (pf, step, total) = (col(|r| r.prefill_ms), col(|r| r.decode_step_ms), col(|r| r.total_time_ms));
    let peak_mb = (mon.peak.load(Relaxed) - mon.base) as f64 / 1_048_576.0;
    let tps = tokens_per_sec(batch, GEN_TOKENS, total.median);
    println!("prefill    median {:8.2} ms      (min {:.2}, max {:.2})", pf.median, pf.min, pf.max);
    println!("decode     median {:8.3} ms/step (min {:.3}, max {:.3}, CV {:.1}%)", step.median, step.min, step.max, 100.0 * step.std / step.mean);
    println!("total      median {:8.1} ms", total.median);
    println!("throughput {tps:.1} tok/s aggregate, {:.1} tok/s per sequence", tps / batch as f64);
    println!("peak VRAM  {peak_mb:.0} MB (device delta incl. CUDA context)");
    println!("clocks     min SM {} MHz, max temp {} C during measured iterations", mon.min_clock.load(Relaxed), mon.max_temp.load(Relaxed));

    let dir = Path::new("results").join(gpu);
    fs::create_dir_all(&dir)?;
    append_csv(&dir.join("iterations.csv"), &iters)?;
    append_csv(&dir.join("benchmark.csv"), &[Summary {
        gpu, batch_size: batch,
        prefill_ms: pf.median, decode_step_ms: step.median, total_time_ms: total.median,
        tokens_per_sec: tps, peak_vram_mb: peak_mb,
    }])
}
