# Results on Pixel 9a

## Setup

- **Device:** Pixel 9a, Tensor G4.
  - cpu0–3: Cortex-A520, 1.95 GHz
  - cpu4–6: Cortex-A720, 2.6 GHz
  - cpu7: Cortex-X4, 3.1 GHz
  - i8mm, SVE2 and bf16 are present. 64-bit only.
- **Builds:** llama.cpp `26c4f74` with the patches in this repo.
  - NDK 27.2, arm64-v8a, android-28.
  - `i8mm` build: `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`
  - `dotprod` build: `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`
- **How runs were started:** from `adb shell`, with 4 threads on the 4 big cores (cpu4–7). This is slower than inside an app. Use the numbers to compare formats with each other, not as absolute app numbers.

## Correctness

`tools/test-q3k-repack.cpp` compares the repacked matmul (`CPU_REPACK` buffer) against the plain Q3_K CPU path (`vec_dot q3_K × q8_K`).

- **Inputs:** random weights and activations.
- **Shapes (K×N):** 1024×3584, 3584×1024, 1024×6144, 256×8, 512×24.
- **Token counts:** 1, 2, 3, 4, 5, 7, 8, 12, 28, 32, 51, 67, 128.
- **Pass rule:** a case passes when `max|diff| ≤ 1e-4·max|ref| + 1e-6`.

| Build | `GGML_Q3K_ROWS_MIN` | Cases | Fails | max\|diff\| |
|---|---|---:|---:|---|
| i8mm | 2 (default) | 65 | 0 | 0 for T ≥ 2; ≤ 4.77e-7 for T = 1 |
| i8mm | 1 | 65 | 0 | 0 in every case |
| dotprod | 2 (default) | 65 | 0 | 0 for T ≥ 2; ≤ 4.77e-7 for T = 1 |
| dotprod | 1 | 65 | 0 | 0 in every case |

- In these 260 cases, the expanded-weight kernels gave `max|diff| = 0`. They compute the integer sums exactly and keep the partial float sums in the same order as one unbroken accumulation. That is the design; the zero is a measured result on these cases, not a proof.
- **K covered:** 256, 512, 1024, 3584 (1, 2, 4 and 14 super-blocks). Odd super-block counts above 1 and K that does not split evenly into slices were not tested.
- With the default `ROWS_MIN=2`, a 1-row matmul (decode) does not use the new kernel. It goes through the existing dotprod gemv, which sums floats in a different order. The difference is at most 4.77e-7 (relative 1.15e-7).
- The full log is in [results/test-pixel9a.txt](results/test-pixel9a.txt).

## Microbenchmark

- **Run:** `tools/bench-q3k.cpp`, 4 threads on cpu4–7.
- **Value:** the median of 200 runs, in ms. The runs vary a lot.
- **Columns:** Q4_0 is the stock Q4_0 repack. "Q3_K old 8x4" is the dotprod kernel without i8mm.

| Tokens | Shape | Q4_0 | Q3_K i8mm | Q3_K old 8x4 |
|---:|---|---:|---:|---:|
| 29 | up 1024×3584 | 0.825 | **0.654** | 0.802 |
| 29 | down 3584×1024 | 0.792 | 0.908 | 0.918 |
| 29 | qkv 1024×6144 | 1.196 | **1.074** | 1.402 |
| 53 | up | 1.261 | **1.010** | 1.221 |
| 53 | qkv | 2.201 | **1.565** | 2.188 |
| 128 | up | 2.784 | **2.186** | 3.047 |
| 128 | down | 2.913 | **2.700** | 3.800 |
| 128 | qkv | 4.837 | **3.466** | 5.050 |

- Q3_K with i8mm beats Q4_0 on 7 of the 8 shapes.
- The exception is "down" at 29 tokens. There, splitting K into equal slices took it from 0.946 to 0.908 ms, still behind Q4_0's 0.792.

## llama-bench

- **Build:** i8mm.
- **Run:** 4 threads on cpu4–7, mean of 5 runs, tok/s.
- **Models:** three versions of the same small language model.
  - "Q4_0 base": all Q4_0.
  - `d1-udq` and `e7-udq-g02`: two variants with Q3_K FFN weights (internal names).

| Model | pp32 | pp128 | tg32 |
|---|---:|---:|---:|
| Q4_0 base | 312.9 | 333.7 | 50.9 |
| d1-udq | **329.4** | **372.1** | 49.1 |
| e7-udq-g02 | **336.8** | **379.6** | 48.6 |

- **Decode is about the same as Q4_0 or a few % slower.** tg32 was 49.1 / 48.6 vs 50.9 tok/s. In llama-server, decode was 48.5 / 48.7 vs 50.2 tok/s. The gap is 3–5% and always in the same direction.
- In a separate tg64 run (3 times each, alternating models), d1 and the base were close: 66.5 / 60.7 / 58.8 and 66.0 / 60.7 / 58.4 tok/s.
- **RAM:** the repacked Q3_K weights take about 33% more RAM than in the GGUF file (4.56 vs 3.44 bpw).
- **Why decode isn't faster:** the repacked Q3_K uses 4 bits per value (2048 values in 1168 bytes, 4.56 bpw). Decode reads about as many bytes as Q4_0 (4.5 bpw). A decode speed-up would need a packed 3-bit layout, which is not done.

## Notes

- **Use at most as many threads as cores.** If a 4-thread run is pinned to 4 cores but only 3 of them are allowed, the ggml barrier spins and stalls. This can happen when an Android app leaves the top-app cpuset. We measured pp29 dropping from 267 to 7.0 tok/s. Set the thread count from `sched_getaffinity`.
- **Small cores slow it down.** Mixing in the little cores (A520) made it slower. 4 threads on cpu4–7 was the fastest setting.
