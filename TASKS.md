# `cnn_c` — Engineering Task Board (`v2`: AlexNet & Custom CUDA)

This board tracks every engineering task required to evolve `cnn_c` from the **`v1.0-cpu-baseline`** (pure-C MNIST & CIFAR-10 engine) to training **AlexNet** with **custom CUDA kernels** on an **RTX 5070 (`sm_120`)** — validated first on **Stanford Tiny-ImageNet / Imagenette**, then scaled to **ImageNet-1K**.

> **How to use this board:** Pick an unassigned task, put your GitHub handle in **Owner**, reference the Task ID (e.g., `ARCH-1`, `PERF-2`) in your branch/PR title, and check it off once merged with passing tests.

---

## 0. Active / Work in Progress

| ID | Task | Owner | Target Files | Status |
| :--- | :--- | :---: | :--- | :---: |
| `WIP-1` | **Model Serialization (`network_save` / `network_load`) + FastAPI `/predict/image`** (PR #1 review fixes: opaque `Sample *`, thread lock, cross-platform shared lib, remove committed binaries) | `@Prince-k6` | `cnn/model/network.{h,c}`, `api.py`, `main.c` | In Progress |
| `WIP-2` | **Live Inference Gate (`network_predict(Sample *)`) + Variable-Batch Forward (`in->N`)** — update all 5 layers' `*_forward` to loop over `in->N` (guarded by `in->N <= d_in->N`) and set `layer->out->N = in->N` so `batch_size = 16` models safely predict on `N = 1` `Sample *` | `@Prince-k6` | `cnn/layers/*/*.c`, `cnn/model/network.{h,c}` | In Progress |
| `WIP-3` | **Hyperparameter Grid Search Engine** — zero-copy `train`/`val` slice runner on `Network` with early `NaN`/divergence abort and CSV logging | `@AyaanSanadi123` | `cnn/search/grid_search.{h,c}` | Next Up |

---

## 1. Architecture Upgrades *(Deep-CNN ML Core — Build & Verify on CPU First)*

> **Stage Target:** Train an AlexNet-style deeper CNN on CIFAR-10 with Momentum + Weight Decay + Dropout and push test accuracy from **`54.27%` → `75–82%+`**, matching PyTorch's convergence curve.

- [x] **`ARCH-1` — Overlapping `MaxPool2D` Backprop Fix (`+=` instead of `=`)**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `cnn/layers/maxpool/pool.c`
  - **Why:** AlexNet uses `3×3` MaxPool with `stride = 2` (overlapping windows). Currently `maxpool_backprop` overwrites `d_in` with `=`, losing gradients when one pixel wins multiple windows.
  - **Done when:** `maxpool_backprop` accumulates via `+=` after zeroing `d_in`, verified by `ARCH-4` gradient check on `pool_size = 3, stride = 2`. *(Verified via finite-difference check on `3×3, s=2` overlap, max error `5.06e-05`, ASan+UBSan clean.)*

- [x] **`ARCH-2` — Dedicated Optimizer Module (`SGD + Momentum`, `L2 Weight Decay`, `Step LR Decay`)**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `cnn/optimizer/optimizer.{h,c}`, `cnn/layers/conv/conv.{h,c}`, `cnn/layers/dense/dense.{h,c}`, `cnn/model/network.{h,c}`, `cnn.h`
  - **Why:** Plain SGD stalls or explodes on 5-conv networks like AlexNet. Decoupling gradient accumulation (`d_kernels`, `d_weights`, `d_biases`) from parameter updates (`optimizer_step`) lets us swap optimizers cleanly without touching layer math.
  - **Scope:**
    - Stored `d_kernels` / `d_weights` / `d_biases` on learnable layers (`Conv2D`, `Dense`) and removed `lr` from `conv_backprop` and `dense_backprop`.
    - Implemented PyTorch-parity **SGD + Momentum (`0.9`)**, **L2 Weight Decay (`5e-4` on weights/kernels only, never biases)**, and **Step LR Decay (`optimizer_step_lr`)** with `network_bind_optimizer` (with `OptimizerType` enum ready for optional `AdamW` later).
  - **Done when:** Verified via `tests/unit/test_optimizer.c` (53 checks: PyTorch trajectory parity, bias WD exclusion, StepLR, `NaN`/`Inf` guards) and `tests/integration/test_network.c` (37 checks).

- [x] **`ARCH-3` — Inverted `Dropout` Layer (`train` vs. `eval` Mode)**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `cnn/layers/dropout/dropout.{h,c}`, `cnn/model/network.{h,c}`, `tests/unit/test_dropout.c`, `tests/integration/test_network.c`, `tests/run_tests.py`
  - **Why:** Essential for AlexNet's large `4096`-unit Dense layers to prevent memorization.
  - **Scope:**
    - `training = 1`: randomly zero activations with probability `p`, scale survivors by `1 / (1 - p)`, cache binary mask for `dropout_backprop`.
    - `training = 0`: pass activations through unchanged (`network_evaluate` / `network_predict` automatically run in eval mode).
  - **Done when:** Unit test verifies exact train scaling, backprop mask routing, and identity pass-through in eval mode. *(Verified via `tests/unit/test_dropout.c` — 141/141 checks including finite-difference gradcheck, ASan+UBSan clean — and `network_set_training` / automatic `train` vs `eval` integration checks in `tests/integration/test_network.c`.)*

- [x] **`ARCH-4` — Modular Test Suite & Numerical Gradient Checks (CPU Mathematical Oracle)**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `tests/run_tests.py`, `tests/test_common.h`, `tests/unit/test_*.c`, `tests/data_engine/`, `tests/integration/test_network.c`
  - **Why:** Finite-difference checks `(f(x + ε) - f(x - ε)) / (2ε)` guarantee every layer's forward & backprop math is 100% bug-free *before* porting to CUDA.
  - **Scope:** Modular `unit/` + `data_engine/` + `integration/` test layout with strict minimal linking, unified cross-platform runner (`python tests/run_tests.py`), and finite-difference checks for `Conv2D` (weights, bias, input), `ReLU`, `MaxPool2D` (non-overlapping AND overlapping `3×3 s=2`), `Dense` (weights, bias, input), `Softmax + CE`, and end-to-end `Network`. *(Dropout unit test to be added alongside `ARCH-3`.)*
  - **Done when:** All 9 test targets pass (`python tests/run_tests.py`) under `-Wall -Wextra -Werror` (auto-enabling `-fsanitize=address,undefined` on supported toolchains). *(Also caught & fixed missing `create_tensor` dimension/`NULL` guards in `cnn/tensor/tensor.c`.)*

- [x] **`ARCH-5` — Top-1 & Top-5 Accuracy in `EvalMetrics`**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `cnn/model/network.{h,c}`, `main.c`, `examples/test_cifar_10.c`, `tests/integration/test_network.c`
  - **Why:** Tiny-ImageNet (200 classes) and ImageNet-1K (1,000 classes) are standardly benchmarked on both **Top-1** and **Top-5** accuracy.
  - **Done when:** `EvalMetrics` reports `top1_accuracy` and `top5_accuracy` cleanly for any `num_classes >= 1`. *(Implemented single-pass `O(C)` rank scoring with deterministic lower-index tie-breaking in `score_batch`, `network_evaluate`, and `network_train_epoch`; verified via 26 deterministic boundary, tie-breaker, and `< 5`-class checks in `tests/integration/test_network.c`, ASan+UBSan clean.)*

---

## 2. Performance Upgrades *(Custom CUDA GPU Backend — RTX 5070 `sm_120`)*

> **Stage Targets:**
> - Every CUDA layer matches CPU `cnn_c` oracle to **`~1e-5`**.
> - Publish a 4-way benchmark on RTX 5070: **Pure C (CPU) vs. Naive CUDA vs. Tiled-GEMM CUDA vs. PyTorch CUDA** (target: **20–50×** over CPU with naive kernels; within **2–5×** of PyTorch cuDNN with custom tiled GEMM).

- [ ] **`PERF-1` — Dual-Backend Switch (`-DUSE_CUDA`) & VRAM `Tensor` Lifecycle**
  - **Owner:** Unassigned
  - **Files:** `cnn/tensor/tensor.{h,c}`, `cnn/cuda/cuda_utils.h`, `cnn/model/network.c`
  - **Scope:**
    - Keep `cnn.h` and `Network` API identical across CPU and GPU builds (`gcc`/`clang` stays zero-dependency pure C; GPU compiles with `nvcc -arch=sm_120 -DUSE_CUDA`).
    - Allocate `Tensor->data` in VRAM (`cudaMalloc`) when `USE_CUDA` is enabled; copy only one mini-batch per step (`H2D`) and scalar loss (`D2H`).
    - Add `CUDA_CHECK(...)` error-checking macro on every CUDA API call and kernel launch.
  - **Done when:** Empty/minimal forward pass copies a batch `H2D`, runs on GPU, and copies results `D2H` with zero CUDA errors or leaks.

- [ ] **`PERF-2` — Phase 2A: Handwritten Correctness CUDA Kernels (All Layers + Optimizer)**
  - **Owner:** Unassigned
  - **Files:** `cnn/cuda/` (`conv.cu`, `relu.cu`, `maxpool.cu`, `dense.cu`, `dropout.cu`, `softmax.cu`, `optimizer.cu`)
  - **Scope:**
    - Straightforward 1-thread-per-output-element CUDA kernels for forward & backprop of every layer (`atomicAdd` in `maxpool_backprop` and `conv_backprop` `d_in` / `d_kernels`), plus fused GPU `optimizer_step`.
  - **Done when:** Unit test suite compares every GPU layer's forward & backprop outputs directly against CPU `cnn_c` (`max abs diff < 1e-4`), and MNIST + CIFAR-10 train cleanly on RTX 5070.

- [ ] **`PERF-3` — Phase 2B: High-Performance Kernels (`im2col` + Tiled Shared-Memory GEMM)**
  - **Owner:** Unassigned
  - **Files:** `cnn/cuda/gemm.cu`, `cnn/cuda/conv.cu`, `cnn/cuda/dense.cu`
  - **Why:** Naive sliding-window Conv2D is memory-bandwidth bound; `im2col` + tiled `__shared__` GEMM is what actually saturates RTX 5070 FP32 throughput.
  - **Scope:**
    - Pre-allocated `im2col` / `col2im` VRAM scratch workspace (still zero per-batch `cudaMalloc`!).
    - Tiled shared-memory SGEMM kernel (`16×16` or `32×32` tiles, bank-conflict-free) powering both `Conv2D` and `Dense`.
  - **Done when:** Matches Phase 2A kernel outputs to `1e-4` and delivers major speedup on CIFAR-10 / AlexNet (measured via `PROF-1` and `PROF-2`).

- [ ] **`PERF-4` — Cross-Platform Build System (`Makefile` / `CMakeLists.txt`)**
  - **Owner:** Unassigned
  - **Files:** `Makefile` / `CMakeLists.txt`
  - **Why:** Eliminates hand-typing 10+ `.c`/`.cu` files, builds `libcnn.a` / shared library, and switches cleanly between CPU (`gcc`/`clang`), ASan/UBSan test builds, and GPU (`nvcc -arch=sm_120` with GCC on Linux or MSVC `cl.exe` on Windows).
  - **Done when:** `make`, `make test`, and `make cuda` all build cleanly.

---

## 3. Benchmarking & Profiling *(Built-in Layer Timer + NVIDIA Nsight)*

> **Design Split:** Don't reinvent GPU hardware counters — combine a **tiny built-in per-layer timer** (for cross-platform CPU/GPU README tables) with **NVIDIA Nsight (`nsys` / `ncu`)** for deep RTX 5070 kernel tuning.

- [ ] **`PROF-1` — Lightweight Per-Layer Profiler (`cnn/profiler/`)**
  - **Owner:** Unassigned
  - **Files:** `cnn/profiler/profiler.{h,c}`, `cnn/model/network.c`
  - **Scope:**
    - Toggleable hook around the single layer loop in `network_forward` and `network_backprop`.
    - Uses `clock_gettime(CLOCK_MONOTONIC)` on CPU and `cudaEventRecord` / `cudaEventElapsedTime` on GPU.
    - Prints a clean table: `Layer | Forward (ms) | Backprop (ms) | Total (ms) | % Share | imgs/s | Est. GFLOP/s` (replaces ad-hoc throwaway benchmark scripts!).
  - **Done when:** Any model (`main.c`, `test_cifar_10.c`, `alexnet.c`) prints per-layer CPU or GPU breakdown with one flag/call.

- [ ] **`PROF-2` — NVIDIA Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling Playbook**
  - **Owner:** Unassigned
  - **Files:** `docs/CUDA_PROFILING.md` (or section in `README.md`)
  - **Scope:**
    - Use **`nsys`** to inspect end-to-end timeline (CPU↔GPU transfer gaps, kernel launch overhead, stream overlap).
    - Use **`ncu`** to inspect kernel efficiency (DRAM bandwidth %, FP32 utilization %, shared-memory bank conflicts, warp occupancy) on `conv` and `gemm` kernels before & after `PERF-3`.
  - **Done when:** Documented repeatable commands + before/after Nsight numbers comparing Naive CUDA vs. Tiled-GEMM CUDA on RTX 5070.

---

## 4. Data Engine & ImageNet-Scale Streaming (`cnn/data_engine/`)

- [x] **`DATA-1` — On-the-Fly Training Data Augmentation & Multi-Crop TTA**
  - **Owner:** Ayaan (`@AyaanSanadi123`)
  - **Files:** `cnn/data_engine/augment.{h,c}`, `cnn/data_engine/dataset.{h,c}`, `cnn/model/network.{h,c}`, `tests/unit/test_augment.c`, `tests/integration/test_network.c`, `tests/run_tests.py`, `tests/data_engine/run_data_tests.py`
  - **Scope:** Dedicated `augment.{h,c}` module with opt-in `AugmentConfig` (default OFF) supporting random horizontal flip, Mode 1 pad-and-crop (`crop_pad`), Mode 2 crop-from-larger (`crop_h`, `crop_w` for `256×256 → 224×224` AlexNet), zero-storage on-the-fly `(flip, dy, dx)` extraction, fixed train/test toggle lock (`aug_policy` + `dataset_copy_augment`), and deterministic `2 / 5 / 10`-crop Softmax-averaged TTA in `network_evaluate`. *(Optional PCA RGB color jitter deferred until full-scale tuning.)*
  - **Done when:** Verified via `tests/unit/test_augment.c` (88/88 checks), `tests/data_engine/` (149/149 checks + encapsulation), and 20 new toggle-lock / 10-crop TTA / crop-from-larger checks in `tests/integration/test_network.c` (ASan+UBSan clean).

- [ ] **`DATA-2` — Packer CLI Ergonomics & Tiny-ImageNet Support (`pack_cnnd.py`)**
  - **Owner:** Unassigned
  - **Files:** `cnn/data_engine/pack_cnnd.py`
  - **Scope:**
    - **Stanford Tiny-ImageNet adapter:** handle `train/<class>/images/*.JPEG` (nested `images/` subfolder) and `val/images/*.JPEG` paired with tab-separated `val/val_annotations.txt` (locking val class IDs to `train.cnnd` via `--classes-from`).
    - Add `--dir` auto-discovery for CIFAR batches (no manually typing 5 `.bin` paths), optional `csv` mode for Kaggle flat-folder + `train.csv` datasets, and one-command `fetch` presets (`mnist`, `cifar10`, `tiny-imagenet`, `imagenette`).

- [ ] **`DATA-3` — 64-Bit Sharded Disk-Streaming `.cnnd` DataLoader + Async GPU Prefetch** *(Prerequisite for Full ImageNet-1K)*
  - **Owner:** Unassigned
  - **Files:** `cnn/data_engine/dataset.{h,c}`, `cnn/data_engine/pack_cnnd.py`, `cnn/data_engine/CNND_SPEC.md`
  - **Why:** Full ImageNet-1K (`1.28M × 224×224×3`) hits 3 hard walls in the current in-RAM loader: `~772 GB` `float32` RAM preload, Windows 32-bit `ftell`/`fseek` `2.14 GB` single-file cap, and `pack_cnnd.py`'s in-RAM `all_pixels = bytearray()` (`~193 GB` Python RAM).
  - **Scope:**
    - **Streaming shard packer (`pack_cnnd.py`):** write images directly to disk shard-by-shard (e.g., `train_shard_000.cnnd ..`) instead of buffering the full dataset in `bytearray()` in RAM.
    - **64-bit file offsets in C:** switch `ftell`/`fseek` to `fseeko`/`ftello` (POSIX) and `_fseeki64`/`_ftelli64` (Windows).
    - **Sharded disk-streaming loader in C:** stream mini-batches directly off NVMe SSD (`< 4 GB` host RAM).
    - **Async GPU prefetch:** background CPU thread decodes/augments Batch `t+1` into pinned host memory (`cudaMallocHost`) while RTX 5070 trains Batch `t` on a CUDA stream.

---

## 5. AlexNet & Benchmark Milestones *(Validation Targets — see [AlexNet.md](AlexNet.md))*

- [ ] **`ALEX-1` — AlexNet on Stanford Tiny-ImageNet (`64×64×3`, 200 classes)**
  - **Depends on:** `ARCH-1..5`, `PERF-1..2`, `DATA-1`
  - **Files:** `examples/alexnet_tiny_imagenet.c`
  - **Target:** Train from scratch on RTX 5070 in minutes; reach **~45–55% Top-1 / ~70–75% Top-5** matching an identical PyTorch AlexNet baseline.

- [ ] **`ALEX-2` — Exact 61M-Param `224×224` AlexNet (Pretrained Parity + Imagenette)**
  - **Depends on:** `WIP-1` (`network_save`/`load`), `ARCH-1..5`, `PERF-2`
  - **Files:** `examples/alexnet_224.c`, PyTorch weight exporter script
  - **Targets:**
    1. Export official `torchvision.models.alexnet` weights → verify Top-1 / Top-5 logits match PyTorch to **`~1e-5`** on real `224×224` ImageNet photos.
    2. Train from scratch on **Imagenette (`224×224×3`, 10 classes)** to **~75–80%+ Top-1**.

- [ ] **`ALEX-3` — Full ImageNet-1K Training Run (1.28M images, 1,000 classes)**
  - **Depends on:** `PERF-3` (Tiled GEMM), `DATA-3` (Streaming + Async Prefetch), `ALEX-2`
  - **Target:** Sustain high RTX 5070 utilization streaming from NVMe SSD in `< 4 GB` host RAM, tracking the 2012 Krizhevsky et al. ballpark (**~55–57% Top-1 / ~78–80% Top-5**).
