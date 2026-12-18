# llama-q3k-arm-i8mm

Q3_K matmul kernels for the llama.cpp / ggml CPU backend on 64-bit ARM (dotprod and i8mm), shipped as patches.

[English](#english) · [日本語](#日本語)

---

## English

### What it is

Stock ggml has no CPU repack for Q3_K weights. Every Q3_K matmul goes through the plain `vec_dot` path. This patch adds:

- **A Q3_K 8x4 repack** for aarch64 with dotprod. It reuses the Q6_K 8x4 kernel layout, with 4-bit nibbles only.
- **An i8mm (`smmla`) gemm for prompt processing (2 rows or more).**
  - For each 8-column block, the weights are expanded once to int8 `w' = −(q3u−4)·scale`. They are stored in the `smmla` 2×8 tile order.
  - `vmmlaq_s32` computes 4 rows × 8 columns at a time.
  - Activations use the existing `q8_Kx4` 8-byte interleaved layout (`ggml_quantize_mat_q8_K_4x8`). The 1–3 leftover rows are read from plain `q8_K`.
  - K is split into equal slices of at most 8 super-blocks, so the scratch stays at 16 KiB.
- **Decode (1 row)** keeps the dotprod gemv.
- **An optional second patch for `libmtmd`:** with `MTMD_CPU_REPACK=1`, the image encoder's 2D matmul weights go into the CPU repack buffer, the same way llama does for text weights.

The new kernel is used only on aarch64 with dotprod. Other targets are unchanged.

### Base version

The patches apply to llama.cpp [`26c4f74c721af944961d61e71f27a9ad41021027`](https://github.com/ggml-org/llama.cpp/commit/26c4f74c721af944961d61e71f27a9ad41021027). They were not tested on other commits.

| Patch | Files |
|---|---|
| `patches/0001-ggml-cpu-q3_K-repack-arm-i8mm.patch` | `ggml/src/ggml-cpu/{arch-fallback.h, arch/arm/repack.cpp, repack.cpp, repack.h}` |
| `patches/0002-mtmd-optional-cpu-repack.patch` (optional) | `tools/mtmd/mtmd-model.{cpp,h}` |

### Apply and build (Android, arm64-v8a)

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 26c4f74c721af944961d61e71f27a9ad41021027
git apply /path/to/llama-q3k-arm-i8mm/patches/0001-ggml-cpu-q3_K-repack-arm-i8mm.patch
git apply /path/to/llama-q3k-arm-i8mm/patches/0002-mtmd-optional-cpu-repack.patch   # optional

cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16
ninja -C build-android llama-bench llama-server
```

- For a CPU without i8mm, use `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`. You get the dotprod 8x4 kernel.
- Tested with NDK 27.2.12479018.

### Check it

`tools/test-q3k-repack.cpp` compares the repacked Q3_K matmul against the plain Q3_K CPU path. It uses random weights, 5 shapes and 13 token counts (1–128).

```sh
CXX=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++
$CXX -O2 -std=c++17 -march=armv8.2-a+dotprod+i8mm+fp16 -I ggml/include \
  /path/to/llama-q3k-arm-i8mm/tools/test-q3k-repack.cpp \
  build-android/ggml/src/libggml.a build-android/ggml/src/libggml-cpu.a build-android/ggml/src/libggml-base.a \
  -static-libstdc++ -o test-q3k-repack
adb push test-q3k-repack /data/local/tmp/ && adb shell /data/local/tmp/test-q3k-repack 4
```

`tools/bench-q3k.cpp` is the microbenchmark used for the table in [RESULTS.md](RESULTS.md). Build it the same way.

### Results on Pixel 9a (Tensor G4)

See [RESULTS.md](RESULTS.md) for the full tables. In short:

- **Correctness:** `fails=0` in every run (i8mm and dotprod builds × `GGML_Q3K_ROWS_MIN` 1 and 2: 260 of 260 cases, random data).
  - In the 260 measured cases, the new multi-row kernels gave `max|diff| = 0` against the reference. The design keeps the integer sums exact and the float sums in the reference order, but this is a measured result, not a proof.
  - K tested: 256, 512, 1024 and 3584 (1, 2, 4 and 14 super-blocks). Odd super-block counts above 1 and K that does not split evenly into slices were not tested.
  - The one exception is 1-row decode on the default path, which uses the existing gemv: it differs by ≤ 4.8e-7 (relative ≤ 1.2e-7).
- **Speed:** on prompt-sized shapes, Q3_K with i8mm is faster than Q4_0 on most of the shapes measured. For example, the FFN up 1024×3584 at 128 tokens takes 2.19 ms with i8mm, 2.78 ms with Q4_0 and 3.05 ms with the old 8x4 kernel.
- **Decode** is about the same as Q4_0 or a few % slower, never faster: tg32 49.1 / 48.6 vs 50.9 tok/s, and 48.5 / 48.7 vs 50.2 tok/s in llama-server. The repacked Q3_K is stored at 4 bits per value, so decode reads as many bytes as Q4_0.
- **Few tokens:** at small token counts some shapes lose to Q4_0. FFN down 3584×1024 at 29 tokens: 0.908 ms with i8mm vs 0.792 ms with Q4_0.

### Environment switches

| Variable | Effect |
|---|---|
| `GGML_NO_Q3K_REPACK=1` | no Q3_K repack (stock path) |
| `GGML_Q3K_NO_I8MM=1` | use the dotprod 8x4 kernel even when i8mm is present |
| `GGML_Q3K_ROWS_MIN=n` | use the expanded-weight kernel from `n` rows on (default 2) |
| `GGML_Q3K_KB8=n` | K slice size of the i8mm kernel, in super-blocks (default 8) |
| `GGML_Q3K_KB=n` | K slice size of the dotprod expand kernel (default 4) |
| `GGML_Q3K_GEMM=o\|x` | dotprod gemm variant: `o` = old per-sub-block, `x` = always expand |
| `GGML_Q3K_GEMV=2` | experimental 16-column gemv (off by default; no measured gain) |
| `MTMD_CPU_REPACK=1` | (patch 0002) image encoder weights in the CPU repack buffer |

### Limits

- aarch64 only. The Q3_K repack is turned off by `#if defined(__aarch64__)`, so 32-bit ARM and x86 are not affected.
- **RAM grows by about 33% for Q3_K weights.** The repacked layout is 4.56 bpw (1168 bytes per 2048 values) against 3.44 bpw in the GGUF file (880 bytes). The repacked copy replaces the file copy, so the Q3_K weights use about 1.33× the file size in RAM.
- **CPU features are decided at compile time.** `ggml_cpu_has_dotprod()` and `ggml_cpu_has_matmul_int8()` return what the build was compiled for, not what the CPU has. An i8mm build run on a CPU without i8mm stops with SIGILL. Build with the `-DGGML_CPU_ARM_ARCH` that matches the target CPU.
- The weight count per tensor (`ne[1]`) must be a multiple of 8, or the tensor stays on the stock path.
- `GGML_Q3K_KB` and `GGML_Q3K_KB8` values of 0 or less fall back to the defaults (4 and 8).
- Patch 0002 (`MTMD_CPU_REPACK`) was tried only with the image encoder of the models in these tests. Check speed and output for your model before turning it on.
- Not upstreamed. The patch is against one fixed commit.

### License

MIT, the same as llama.cpp. See [LICENSE](LICENSE).

---

## 日本語

### 概要

llama.cpp / ggml の CPU 版で、64 bit ARM（dotprod・i8mm）向けの Q3_K の行列積の核を、パッチで配る。

素の ggml には、Q3_K の重みの CPU repack がない。Q3_K の行列積は、すべて普通の `vec_dot` を通る。このパッチは次を足す。

- **aarch64 + dotprod の Q3_K 8x4 repack。** Q6_K の 8x4 の並びを流用し、4 bit の部分だけを持つ。
- **2 行以上（prompt の処理）向けの i8mm（`smmla`）gemm。**
  - 8 列の塊ごとに、重みを int8 の `w' = −(q3u−4)·scale` に 1 回だけ展開する。`smmla` の 2×8 の順に置く。
  - `vmmlaq_s32` で 4 行 × 8 列を計算する。
  - 活性は今ある `q8_Kx4`（8 byte 交互）を使う。余りの 1〜3 行は普通の `q8_K` から読む。
  - K は 8 super-block 以下に等分する。作業域は 16 KiB に収まる。
- **1 行（decode）は今までの dotprod gemv のまま。**
- **任意の 2 つ目のパッチ（`libmtmd`）。** `MTMD_CPU_REPACK=1` で、画像の符号化器の 2 次元の重みを CPU repack の領域に置く。

新しい核は aarch64 + dotprod のときだけ使われる。ほかの環境は変わらない。

### 元の版

llama.cpp の `26c4f74c721af944961d61e71f27a9ad41021027` に当てる。ほかの commit では試していない。

### 当て方とビルド

上の英語の節の手順のとおり（`git apply` → NDK の CMake → `ninja`）。i8mm のない CPU では `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` にすると、dotprod の 8x4 の核になる。

### Pixel 9a（Tensor G4）での結果

細かい表は [RESULTS.md](RESULTS.md) にある。要点は次のとおり。

- **正しさ:** i8mm 版と dotprod 版で、`GGML_Q3K_ROWS_MIN` 1 と 2 の 4 通りを回した（乱数の入力）。260 件すべて `fails=0`。
  - 測った 260 件では、新しい複数行の核の参照との差は 0 だった。整数の和を厳密に取り、小数の和の順を参照と同じにする作りだが、これは測った事実で、保証ではない。
  - 試した K は 256、512、1024、3584（1、2、4、14 super-block）。1 より大きい奇数の super-block 数と、等分できない K の分け方は試していない。
  - 例外は、既定の 1 行 decode だけ。今までの gemv を通るので、差は 4.8e-7 以下（相対 1.2e-7 以下）になる。
- **速さ:** prompt の大きさの形では、i8mm の Q3_K は、測った形の多くで Q4_0 より速い。
  - 例: FFN の up 1024×3584、128 token で、i8mm 2.19 ms、Q4_0 2.78 ms、前の 8x4 3.05 ms。
- **decode** は Q4_0 と同等か数 % 遅い。速くはならない。tg32 で 49.1・48.6 に対し 50.9 tok/s、llama-server で 48.5・48.7 に対し 50.2 tok/s。repack 後の Q3_K は 1 値 4 bit で持つので、読む量が Q4_0 と同じになる。
- **token が少ないとき:** 形によっては Q4_0 に負ける。FFN の down 3584×1024、29 token で、i8mm 0.908 ms、Q4_0 0.792 ms。

### 制約

- aarch64 だけ。Q3_K の repack は `#if defined(__aarch64__)` で切ってあるので、32 bit ARM と x86 は変わらない。
- **Q3_K の重みの RAM が約 33% 増える。** repack 後は 4.56 bpw（2048 値で 1168 byte）、GGUF の中では 3.44 bpw（880 byte）。repack 後の写しがファイルの写しに代わるので、Q3_K の重みは RAM でファイルの約 1.33 倍になる。
- **CPU の機能はコンパイル時に決まる。** `ggml_cpu_has_dotprod()` と `ggml_cpu_has_matmul_int8()` は、CPU ではなくビルドの設定を返す。i8mm 版を i8mm のない CPU で動かすと SIGILL で止まる。動かす CPU に合う `-DGGML_CPU_ARM_ARCH` でビルドすること。
- 重みの `ne[1]` が 8 の倍数でないテンソルは、素の道のまま。
- `GGML_Q3K_KB`・`GGML_Q3K_KB8` に 0 以下を入れると、既定の値（4 と 8）に戻る。
- パッチ 0002（`MTMD_CPU_REPACK`）は、この試験のモデルの画像の符号化器でしか試していない。使う前に、自分のモデルで速さと出力を確かめること。

### ライセンス

llama.cpp と同じ MIT。[LICENSE](LICENSE) を見てください。
