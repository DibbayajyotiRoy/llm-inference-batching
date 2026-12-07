# LLM Inference Batching Benchmark: Qwen2.5-0.5B, FP16, Rust + Candle CUDA

The benchmark measures how batch size affects decode latency, throughput and memory. Every batch runs as a **single batched forward pass** of shape `[B, L]`: one `forward` call per step for all B sequences, not B sequential generations.

| | |
|---|---|
| Model | [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B). The checkpoint is stored in BF16 and every tensor is cast to **FP16** at load |
| Engine | Candle 0.11.1 (`candle_transformers::models::qwen2`), CUDA backend, KV cache |
| Workload | One fixed 14-token prompt repeated B times. Greedy decoding of exactly 64 tokens per sequence (1 from prefill, then 63 decode steps); EOS is ignored |
| Batch sizes | 1, 8, 32 |
| Protocol | 3 warm-up and 10 measured iterations. `device.synchronize()` at every timing boundary. Each batch size runs in its own process |

## Results: RTX 3070 Ti Laptop GPU (8 GB, SM 8.6)

All values are medians over 10 measured iterations ([benchmark.csv](results/rtx-3070ti/benchmark.csv); raw per-iteration data in [iterations.csv](results/rtx-3070ti/iterations.csv); full console log in [log.txt](results/rtx-3070ti/log.txt)).

| Batch | Prefill (ms) | Decode step (ms) | Total (ms) | Aggregate tok/s | Per-sequence tok/s | Peak VRAM (MB) | KV cache (MB) | Min SM clock / max temp |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1  | 6.47  | 5.47  | 351.1 | 182.3  | 182.3 | 1260 | 0.9  | 1785 MHz / 84 °C |
| 8  | 14.33 | 6.91  | 449.6 | 1138.7 | 142.3 | 1260 | 7.2  | 1635 MHz / 86 °C |
| 32 | 48.30 | 10.01 | 678.6 | 3017.9 | 94.3  | 1292 | 28.9 | 1350 MHz / 86 °C |

The KV cache column is calculated, not measured: `B × 77 tokens × 24 layers × 2 (K, V) × 2 KV heads × 64 head dim × 2 bytes (FP16)`. That is 12 KiB per token per sequence. At the end of generation the cache holds 77 tokens: the 14-token prompt plus 63 decode steps. The 64th generated token is never fed back into the model.

Formulas: `T_step = T_decode / 63` and `TPS = B × 64 / T_generation`, where `T_generation = prefill + decode`. Per-sequence throughput is `TPS / B`, kept separate from aggregate throughput.

![Decode step latency vs batch size](plots/step_latency.png)
![Aggregate throughput vs batch size](plots/throughput.png)

Error bars show the min..max range across the 10 measured iterations.

## Results: Tesla T4 (16 GB, SM 7.5)

Not yet run. See [Run on a Tesla T4](#run-on-a-tesla-t4-google-colab). The script writes the same files under `results/t4/`, and the plot binary adds the T4 as a second line on both graphs.

## Findings (RTX 3070 Ti)

**How did decode step latency change with batch size?**
It rose much more slowly than the batch size. Going from 1 to 8 sequences (8×) raised per-step latency by only 26% (5.47 → 6.91 ms). Going from 1 to 32 sequences (32×) raised it by 83% (→ 10.01 ms).

**How did aggregate tokens/sec change?**
It grew almost linearly at first and then sub-linearly: 182 → 1139 tok/s (6.2×) at B=8, and 3018 tok/s (16.6×) at B=32. Per-sequence speed fell from 182 to 142 to 94 tok/s: each user waits longer, but the GPU produces far more tokens overall.

**Which batch size delivered the best throughput?**
B=32, at 3018 tok/s. Throughput had not plateaued, so larger batches would probably push it higher (to be tested in Phase 2).

**How much VRAM did each configuration consume?**
1260 MB at B=1, 1260 MB at B=8 and 1292 MB at B=32. These are device-level NVML deltas from before CUDA initialisation, so they include the CUDA context and cuBLAS workspace. The FP16 weights alone are about 988 MB (494M params × 2 bytes). The KV cache is small for this model, because it uses grouped-query attention with only 2 KV heads: 24 layers × 2 (K and V) × 2 heads × 64 dims × 2 bytes ≈ 12 KB per token per sequence. That gives 28.9 MB for 32 sequences × 77 tokens, close to the measured +32 MB at B=32; the remainder is activations and the temporary copies made when the cache grows. At B=8 the cache is 7.2 MB, small enough to fit in memory already reserved, so the reading did not change.

**Did the results match the expected relationship between latency and throughput?**
Yes. Decode at small batch is memory-bandwidth bound: every step reads all ~1 GB of weights no matter how many sequences there are, so more sequences share the same weight read almost for free. The cost is a moderate rise in per-step latency and a drop in per-sequence speed. That is the expected trade-off: batching buys throughput with latency.

**Were there memory or performance bottlenecks?**
- **Bandwidth and kernel-launch bound at B=1.** Reading 988 MB of weights in 5.47 ms is about 181 GB/s, roughly 40% of this GPU's ~448 GB/s peak. The rest is probably per-op overhead: Candle launches many small unfused kernels per layer, with no CUDA graphs and no fused attention. This explanation is inferred and has not been profiled.
- **Prefill scales with B × L.** 6.5 ms → 48.3 ms. Prefill at B=32 processes 448 tokens at once and is compute bound.
- **Thermal and power throttling on the laptop.** The minimum SM clock dropped from 1785 MHz (B=1) to 1350 MHz (B=32), at 84–86 °C. The B=32 numbers were therefore measured on a slower GPU than the B=1 numbers, which makes B=32 look somewhat worse than its real cost. Clocks could not be locked on this laptop GPU; they are recorded instead of hidden.
- **Memory was not a constraint.** 1.3 GB of 8 GB. Batch size is limited by compute and latency here, not by VRAM.

## How the measurements are made trustworthy

- **Real batching.** Each step is one `forward` call on a `[B, L]` tensor. All prompts are identical, so every sequence has the same length: no padding is needed, and Candle's causal mask (expanded over B) is the correct attention mask.
- **Timing boundaries.** `synchronize()` runs before starting the clock, after prefill and after the last decode step. Generated tokens stay on the GPU during the timed loop; there is no per-step host readback. Tokens are copied back once, after the clock stops.
- **Warm-up.** Three untimed warm-ups at each batch size, followed by 10 measured runs. The KV cache is cleared before every run.
- **Robust statistics.** Medians are the headline numbers. Min, max and coefficient of variation are printed, and every raw iteration is saved. Measured CV was 0.8–2.0%.
- **Peak VRAM.** A background thread polls NVML `memory_info().used` every 1 ms. The baseline is taken before CUDA initialisation, and each batch size runs in a fresh process. Limitation: a spike shorter than 1 ms can be missed, so the reported peak is a lower bound.
- **Correctness checks, run before benchmarking. Any failure aborts the run.**
  1. Output shape is exactly B × 64 tokens.
  2. All B rows of an identical-prompt batch are token-identical. *Passed for B = 8 and 32.*
  3. Batched output is compared with a batch-1 reference generation. The first token must match; later divergence is reported, not hidden. *B=8 matched all 64 tokens. B=32 diverged at token 24 of 64.* FP16 GEMMs of different shapes select different cuBLAS kernels and summation orders, so near-tied logits can flip under greedy decoding. That is expected numerical behaviour, not a batching bug: all 32 rows still agree with each other.
  4. The batch-1 output is coherent English (printed in the log).
- **Tests.** `cargo test --release` runs 10 tests:
  - [tests/helpers.rs](tests/helpers.rs): statistics, throughput and divergence helpers, with pass and fail cases (including a panic on empty input, length mismatches and partial matches).
  - [tests/gpu_fp16.rs](tests/gpu_fp16.rs): the Step 3 check, a 1024×1024 FP16 matmul on the GPU that must equal 1024 exactly, plus a shape-mismatch case that must return an error.

## Setup

The project is pure Rust. The plots are drawn by a Rust binary using [`plotters`](https://crates.io/crates/plotters), so you don't need Python.

### 1. Requirements (Linux)

| Requirement | Check with | Notes |
|---|---|---|
| NVIDIA GPU and driver | `nvidia-smi` | Shows the GPU and the driver version |
| CUDA toolkit | `nvcc --version` | Tested with 12.0. Candle compiles its CUDA kernels with `nvcc` |
| Rust (stable) | `cargo --version` | Install from [rustup.rs](https://rustup.rs) |
| Font libraries for plotting | `pkg-config --exists fontconfig freetype2` | Ubuntu/Debian: `sudo apt install pkg-config libfontconfig1-dev libfreetype6-dev` |

### 2. Get the code and build

```bash
git clone https://github.com/DibbayajyotiRoy/llm-inference-batching.git
cd llm-inference-batching
cargo build --release --bins
```

- **The first build takes a few minutes** while Candle's CUDA kernels compile.
- **The kernels are compiled for the GPU in the machine**, detected with `nvidia-smi`. To build on one machine for a different GPU, set `CUDA_COMPUTE_CAP`: `86` for the RTX 3070 Ti, `75` for the T4. Run `cargo clean` first if you change it.
- **The model is downloaded automatically on the first run**, about 1 GB, into `~/.cache/huggingface`. The downloaded files are `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`.

## Test

```bash
cargo test --release
```

This runs 10 tests:

| Test file | Needs GPU | What it checks |
|---|---|---|
| `tests/helpers.rs` (8 tests) | No | Statistics (median, std, min/max), the throughput formula, and the output-comparison helpers. Covers pass and fail cases, including a panic on empty input, length mismatches and partial matches |
| `tests/gpu_fp16.rs` (2 tests) | Yes | A 1024×1024 FP16 matmul on CUDA must equal exactly 1024 everywhere, and a mismatched-shape matmul must return an error, not crash |

Run just one group:

```bash
cargo test --release --test helpers     # CPU only
cargo test --release --test gpu_fp16    # CUDA smoke test
```

## Run the benchmark

One command runs everything:

```bash
./bench.sh rtx-3070ti     # on the T4: ./bench.sh t4
```

What it does:
1. Builds both binaries.
2. Runs batch sizes **1, 8 and 32**, each in its own process, so the peak-VRAM reading of one size isn't affected by another.
3. Before timing, each run does the following correctness checks and stops if one fails:
   - all rows in the batch are identical
   - the first token matches a batch-1 reference run
   - the output shape is exactly B × 64 tokens
4. Each run then does 3 warm-up and 10 measured iterations.
5. Writes:
   - `results/<gpu>/benchmark.csv`: one row of medians per batch size, with the required columns
   - `results/<gpu>/iterations.csv`: every measured iteration
   - `results/<gpu>/log.txt`: the console output, including the generated text, check results, clocks and temperature
6. Redraws `plots/step_latency.png` and `plots/throughput.png` from every GPU found under `results/`.

You can also run each part by hand:

```bash
./target/release/llm-inference-batching <gpu-label> <batch-size>   # one configuration; appends to results/<gpu-label>/
./target/release/plot [results-dir] [plots-dir]                     # redraw the plots only
```

For stable numbers: plug in the laptop's charger, use a high-performance power mode, and close other GPU programs. Check the `clocks` line in the log; if the minimum SM clock is far below boost, the GPU throttled during that run.

## Run on a Tesla T4 (Google Colab)

1. In Colab, open **Runtime → Change runtime type → T4 GPU**.
2. Run these cells in order. Kaggle (**Accelerator → GPU T4 x2**) works the same way; with two GPUs, the benchmark uses GPU 0.

```bash
# 1. Check the GPU: it must say Tesla T4 with compute_cap 7.5
!nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
!/usr/local/cuda/bin/nvcc --version | tail -2

# 2. Install Rust and the font libraries used for plotting
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q
!apt-get -qq install -y pkg-config libfontconfig1-dev libfreetype6-dev

# 3. Get the code (if the repo is private, clone with https://<TOKEN>@github.com/...)
!git clone https://github.com/DibbayajyotiRoy/llm-inference-batching.git
%cd llm-inference-batching
```

Each `!` line runs in a new shell, so set `PATH` once for the whole notebook:

```python
# 4. Put cargo and nvcc on PATH, and build the kernels for the T4 (SM 7.5)
import os
os.environ["PATH"] = f"{os.environ['HOME']}/.cargo/bin:/usr/local/cuda/bin:" + os.environ["PATH"]
os.environ["CUDA_COMPUTE_CAP"] = "75"
```

```bash
# 5. Build and run the GPU smoke test (the first build takes about 10–15 min on Colab's 2 CPUs)
!cargo test --release --test gpu_fp16

# 6. Run the benchmark: batch 1, 8 and 32, then the plots
!./bench.sh t4

# 7. Package the results to download
!zip -r t4_results.zip results/t4
```

Download `t4_results.zip` from Colab's file panel. Then, on your own machine, combine both GPUs in the plots:

```bash
unzip t4_results.zip                  # creates results/t4/
./target/release/plot                 # plots now show rtx-3070ti and t4
git add results/t4 plots && git commit -m "Add T4 results" && git push
```

On a cloud VM with a T4 instead (for example GCP with a T4, or AWS `g4dn.xlarge`), follow [Setup](#setup) as on any Linux machine and run `./bench.sh t4`. Shared cloud T4s are capped at 70 W and can throttle. Check the `clocks` line in `results/t4/log.txt` before trusting a run.

## Layout

```
src/main.rs        benchmark binary: model load, evals, timed batched generation, CSV export
src/bin/plot.rs    plot binary (plotters): results/*/ → plots/*.png
src/lib.rs         pure helpers: stats, throughput, divergence checks
tests/             helper tests (CPU) and the FP16 GPU smoke test
bench.sh           runs B = 1, 8, 32 in separate processes, then plots
results/<gpu>/     benchmark.csv, iterations.csv, log.txt
plots/             step_latency.png, throughput.png
```
