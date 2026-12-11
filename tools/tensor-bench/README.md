# tensor-bench: measure the GeForce tensor cap before and after gpu_unlock

A small CUDA benchmark that measures, on your own card, how much gpu_unlock gains. It also checks that the gain is
real and that the outputs do not change. It only reads from the card and never changes clocks or power settings.

## What it measures

| Kind | Tests | Expected after a working unlock |
|---|---|---|
| Capped on GeForce | `bf16_acc_fp32`, `fp16_acc_fp32`, `tf32_acc_fp32`, `gemm_bf16_acc_fp32`, `gemm_fp16_acc_fp32`, `gemm_tf32` | about 2x per GHz |
| Controls (not capped) | `fp16_acc_fp16`, `int8_acc_int32`, `gemm_fp16_acc_fp16`, `gemm_fp32_plain` | unchanged |

- **Test types:** `mma_peak` tests are register-only `mma.sync` loops, which give the raw tensor rate. `cublas_gemm` tests are 8192x8192 GEMMs, the kind real workloads run.
- **Per GHz:** every result is also given per GHz. Power-limited cards, laptops above all, change clocks between runs, and the per-clock rate is what the unlock changes.
- **Repeats:** a 2 s warm-up runs first, then every test runs 3 times and the median is kept.
- **Verdict:** it comes from two pairs that differ only in the accumulate type, both per GHz:
  - `fp16_acc_fp32 / fp16_acc_fp16`
  - `gemm_bf16_acc_fp32 / gemm_fp16_acc_fp16`
  - About 0.5 in both pairs = `CAPPED`, about 1.0 in both = `UNLOCKED`, anything else = `UNCLEAR`.
- **Checksum:** `bf16_gemm_checksum` hashes a fixed BF16 GEMM. It must be identical before and after.
- **Ceiling:** before you unlock, `max_gain_pct_at_this_power_limit` shows how far an unlocked BF16 GEMM could rise. That is the uncapped control GEMM at the same power limit.

## Build and run

Needs `nvcc` (CUDA 12+), cuBLAS and NVML. `sm_89` is Ada (RTX 40); use `sm_86` for Ampere and `sm_75` for Turing.

```sh
nvcc -O3 -arch=sm_89 -std=c++17 tools/tensor-bench/bench.cu -o bench -lcublas -lnvidia-ml
./bench > before.json        # stock boot, about 2 minutes at full power
# boot with gpu_unlock.targets=..., then:
./bench > after.json
node tools/tensor-bench/compare.js before.json after.json   # exit 0 = PASS, 1 = FAIL, 2 = bad input
```

`compare.js` gives PASS only if all of these hold:
1. It is the same GPU.
2. The before run says `CAPPED` and the after run says `UNLOCKED`.
3. The checksum is identical.
4. Every control is within 10% per GHz, which shows the two runs are comparable.
5. BF16 GEMM is at least 25% faster per GHz.

Options: `--seconds N` (per test, default 3) and `--gemm-n N` (default 8192).

## Example: RTX 4090 Laptop GPU (`10de:2717`, 80 W)

`results/rtx4090-laptop-2717-before.json` and `results/rtx4090-laptop-2717-after.json`, with compare.js giving PASS:

| Test | Before | After | Gain | Per GHz |
|---|---|---|---|---|
| cuBLAS BF16 GEMM | 56.3 TFLOPS | 78.3 TFLOPS | +39% | +94% |
| cuBLAS TF32 GEMM | 32.1 | 52.3 | +63% | +97% |
| cuBLAS FP16 GEMM, FP32 acc | 51.1 | 63.1 | +23% | +49% |
| raw mma BF16 | 83.1 | 143.5 | +73% | +99% |

The checksum was identical and the controls moved less than 1%. At 80 W the clock drops under the heavier load,
so the absolute gain is well under the 2x per-clock rate.
