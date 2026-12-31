# `cnn_c` — Convolutional Neural Network in Pure C

A from-scratch, dataset-agnostic Convolutional Neural Network engine built in pure C with **zero external libraries**, validated against PyTorch on both **MNIST** (`28×28×1` grayscale) and **CIFAR-10** (`32×32×3` RGB).

- **NHWC `Tensor` core:** Every activation, gradient, kernel, and bias uses a single 4D `Tensor (N, H, W, C)` representation.
- **Zero allocations in the training loop:** Every layer pre-allocates its `out` and `d_in` buffers once at creation time.
- **Single umbrella API (`#include "cnn.h"`):** Sequential `Network` builder with auto-shape inference (`Conv2D`, `ReLU`, `MaxPool2D`, `Dense`, fused `Softmax` + Cross-Entropy) and an opaque `.cnnd` Data Layer gatekeeper (`Dataset` / `Sample`).

---

## Architecture (`model-1`)

3-block CNN trained with mini-batch SGD (`batch_size = 16`, `epochs = 3`, `lr = 0.005`, inputs normalized to `[-0.5, 0.5]`):

| Block | Layers | Output Shape `(N, H, W, C)` | Parameters |
| :--- | :--- | :--- | ---: |
| **Input** | Normalized MNIST grayscale | `(16, 28, 28, 1)` | — |
| **Block 1** | `Conv2D(8, 3×3, s=1, p=0)` → `ReLU` → `MaxPool2D(2×2, s=2)` | `(16, 13, 13, 8)` | 80 |
| **Block 2** | `Conv2D(16, 3×3, s=1, p=0)` → `ReLU` → `MaxPool2D(2×2, s=2)` | `(16, 5, 5, 16)` | 1,168 |
| **Block 3** | `Dense(400 → 64, He)` → `ReLU` → `Dense(64 → 10, Xavier)` → `Softmax` | `(16, 1, 1, 10)` | 26,314 |
| **Total** | **10 layers (4 learnable)** | **`(16, 1, 1, 10)`** | **27,562** |

---

## Baseline Benchmarks (`model-1`)

> **Hardware & Build:** 13th Gen Intel Core i5-13420H (single-threaded) · GCC 16.1.0 (MinGW-w64) · `-O3 -march=native`  
> **Run:** 60,000 train × 3 epochs (11,250 batches of 16) · 10,000 test images · `seed = 42`

### End-to-End Results

| Metric | Result |
| :--- | :--- |
| **Test Accuracy** | **97.11%** (`9,711 / 10,000`) *(unseeded run: `97.12%`, loss `0.0956`)* |
| **Test Loss** | **0.0905** |
| **Training Time (3 epochs)** | **107.87 s** (`1,668.7 imgs/s` · `9.59 ms/batch`) |
| **Testing Time (10k images)** | **1.98 s** (`5,048.2 imgs/s` · `0.198 ms/img`) |
| **Total Time (Train + Test)** | **109.85 s** |

### Comparison vs. PyTorch (`2.14.1+cpu`)

Identical 27,562-parameter architecture, Kaiming/Xavier init, `[-0.5, 0.5]` normalization, `SGD(lr=0.005)`, `batch_size=16`, `epochs=3`, and `seed=42` on the same `i5-13420H` CPU:

| Setup | Threads | Test Acc | Test Loss | Train Time (3 ep) | Test Time (10k) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`cnn_c` (`model-1`, pure C)** | 1 | **97.11%** | **0.0905** | 107.87 s | **1.98 s** |
| PyTorch (`datasets.MNIST` + DataLoader) | 1 | 97.03% | 0.0919 | 64.87 s | 2.45 s |
| PyTorch (`datasets.MNIST` + DataLoader) | 8 (default) | 97.04% | 0.0919 | 54.51 s | 1.98 s |
| PyTorch (Preloaded `TensorDataset`) | 1 | 97.03% | 0.0919 | 25.06 s | 0.71 s |
| PyTorch (Preloaded `TensorDataset`) | 8 (default) | 97.04% | 0.0919 | 19.11 s | 0.42 s |

- **Exact numerical parity:** `cnn_c` (`97.11%` / `0.0905` loss) matches PyTorch (`97.03%` / `0.0919` loss) within normal RNG/shuffle variance (`0.08%` acc, `0.0014` loss), validating every layer's forward and backprop math.
- **Compute vs. data loading:** Pure-C inference (`1.98 s`) beats standard single-threaded PyTorch (`2.45 s`) by avoiding Python's per-sample PIL/`ToTensor()` overhead; against preloaded in-RAM PyTorch (pure oneDNN/MKL compute), unoptimized scalar C is ~4.3× slower in training and ~2.8× slower in testing — setting a clear target for future `im2col` + SIMD work.

### Per-Layer Timing Breakdown (Avg. per Batch of 16)

Averaged across all **11,250** training batches (`Forward: 34.94%` · `Backprop: 64.82%` · `Batch Copy: 0.23%`):

| Layer | Forward (ms) | Backprop (ms) | Total (ms) | Share of Train |
| :--- | ---: | ---: | ---: | ---: |
| `conv1` `(3×3, 1→8)` | 1.9089 | 2.5044 | 4.4134 | **46.03%** |
| `relu1` `(26×26×8)` | 0.0189 | 0.1035 | 0.1224 | 1.28% |
| `pool1` `(2×2, s=2)` | 0.1347 | 0.0322 | 0.1669 | 1.74% |
| `conv2` `(3×3, 8→16)` | 1.0060 | 3.1869 | 4.1930 | **43.73%** |
| `relu2` `(11×11×16)` | 0.0073 | 0.0541 | 0.0614 | 0.64% |
| `pool2` `(2×2, s=2)` | 0.0343 | 0.0107 | 0.0450 | 0.47% |
| `fc1` `(400→64)` | 0.2300 | 0.3103 | 0.5404 | 5.64% |
| `relu3` `(64)` | 0.0002 | 0.0032 | 0.0034 | 0.04% |
| `fc2` `(64→10)` | 0.0039 | 0.0084 | 0.0122 | 0.13% |
| `softmax` `(10)` | 0.0060 | 0.0009 | 0.0070 | 0.07% |

**Key takeaway:** `conv1` + `conv2` account for **89.76%** of total training time (with `conv1`/`conv2` backprop alone at **59.36%**), while `fc1` holds 93% of the model's parameters yet takes only **5.64%** of runtime.

---

## RGB Benchmark: CIFAR-10 (`32×32×3`, 10 Classes)

Same 3-block CNN auto-configured from `data/cifar10_train.cnnd` with zero engine changes (`38,970` params: `Conv(8)` → `Pool` → `Conv(16)` → `Pool` → `Dense(576→64)` → `Dense(64→10)` · `SGD(lr=0.01)` · `batch_size=16` · `epochs=3` · `[-0.5, 0.5]` RGB) on the same `i5-13420H` CPU:

| Setup | Threads | Test Acc | Test Loss | Train Time (3 ep) | Test Time (10k) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`cnn_c` (`test_cifar_10.c`, pure C)** | 1 | **54.27%** | **1.2818** | 170.61 s | 3.65 s |
| PyTorch (`datasets.CIFAR10` + DataLoader) | 1 | 53.56% | 1.2995 | 43.73 s | 2.02 s |
| PyTorch (`datasets.CIFAR10` + DataLoader) | 8 (default) | 53.47% | 1.3022 | 45.90 s | 2.09 s |
| PyTorch (Preloaded `TensorDataset`) | 1 | 53.56% | 1.2995 | 28.46 s | 1.05 s |
| PyTorch (Preloaded `TensorDataset`) | 8 (default) | 53.47% | 1.3022 | 22.65 s | 0.68 s |

- **RGB numerical parity:** `cnn_c` (`54.27%` / `1.2818` loss) matches PyTorch (`53.56%` / `1.2995` loss) across 3-channel color images, verifying multi-channel `Conv2D` (`in_C = 3`) and `.cnnd` `CHW → NHWC` packing end-to-end.
- **Data engine throughput (`tests/test_data.c`, 149/149 checks):** Loads 10,000 RGB `32×32×3` `.cnnd` images in **0.118 s** (`249.6 MB/s` · `85,094 imgs/s`) and shuffles + streams batches (`batch=32`) in **0.076 s** (`131,214 imgs/s`).

---

## Quick Start

### 1. Download & Pack Dataset into `.cnnd`
Raw `.ubyte` and packed `.cnnd` binaries are git-ignored. Fetch MNIST (or bring any CIFAR-10 / image folder / `.npy` dataset — see **[cnn/data_engine/CNND_SPEC.md](cnn/data_engine/CNND_SPEC.md)**) and pack it once into `datasets/train.cnnd` and `datasets/test.cnnd`:

```powershell
# Windows (PowerShell)
.\datasets\download_mnist.ps1
```

```bash
# macOS / Linux
bash datasets/download_mnist.sh
```

```bash
# Pack into strictly-NHWC .cnnd binary files
python3 cnn/data_engine/pack_cnnd.py idx --images datasets/train-images-idx3-ubyte --labels datasets/train-labels-idx1-ubyte --out datasets/train.cnnd
python3 cnn/data_engine/pack_cnnd.py idx --images datasets/t10k-images-idx3-ubyte  --labels datasets/t10k-labels-idx1-ubyte  --out datasets/test.cnnd
```

### 2. Compile & Run

```powershell
gcc -O3 -march=native -I. -Wall -Wextra main.c cnn/model/network.c cnn/optimizer/optimizer.c cnn/tensor/tensor.c cnn/layers/relu/relu.c cnn/layers/maxpool/pool.c cnn/layers/dense/dense.c cnn/layers/dropout/dropout.c cnn/layers/softmax/softmax.c cnn/layers/conv/conv.c cnn/data_engine/dataset.c cnn/data_engine/augment.c -lm -o cnn.exe
.\cnn.exe
```

### 3. Running Tests

The `tests/` directory mirrors `cnn/` and is split into three levels:
- **`tests/unit/`** — Isolated single-module tests (`tensor`, `augment`, `conv`, `relu`, `maxpool`, `dense`, `dropout`, `softmax`, `optimizer`) compiled with strict minimal linking (each links only its own `.c` file + `tensor.c`) and finite-difference gradient checks.
- **`tests/data_engine/`** — Packer CLI tests, 149 C gatekeeper/stress checks, and compile-time opaque encapsulation tests (`Dataset` / `Sample`).
- **`tests/integration/`** — End-to-end `Network` + `Optimizer` + `Dataset` training, StepLR decay, divergence abort, and full-network gradient checks.

Run everything, one suite, or a single test with `tests/run_tests.py` (compiles into a temp directory and auto-enables `-fsanitize=address,undefined` when supported by your toolchain):

```bash
# Run the entire test suite (unit + data_engine + integration)
python3 tests/run_tests.py

# Run one suite category
python3 tests/run_tests.py unit
python3 tests/run_tests.py data_engine
python3 tests/run_tests.py integration

# Run one or more specific tests while working on a single module
python3 tests/run_tests.py conv
python3 tests/run_tests.py maxpool optimizer
python3 tests/run_tests.py network

# List all available suites and test targets
python3 tests/run_tests.py --list
```
*(On Windows PowerShell, replace `python3` with `python`.)*

---

## Project Structure

```text
cnn_c/
├── cnn.h                        # Single public umbrella header
├── main.c                       # Dataset-agnostic 3-block CNN trainer & evaluator
├── cnn/
│   ├── tensor/                  # Core NHWC Tensor struct & inline tensor_idx helper
│   ├── data_engine/             # Opaque Dataset/Sample gatekeeper, .cnnd loader, augment.{h,c}, pack_cnnd.py & CNND_SPEC.md
│   ├── optimizer/               # Dedicated SGD + Momentum + L2 Weight Decay + StepLR optimizer
│   ├── layers/
│   │   ├── conv/                # Conv2D layer (He init, sliding-window forward & backprop)
│   │   ├── relu/                # ReLU activation layer
│   │   ├── maxpool/             # MaxPool2D layer with argmax routing cache (supports overlapping +=)
│   │   ├── dense/               # Fully-connected layer (He / Xavier init)
│   │   ├── dropout/             # Inverted Dropout layer (train mask + scaling, eval identity)
│   │   └── softmax/             # Numerically stable Softmax + fused Cross-Entropy loss
│   └── model/                   # Sequential Network container, auto-shape tracking & entry gate
├── examples/
│   └── test_cifar_10.c          # Standalone RGB CIFAR-10 verification harness
├── datasets/                    # Download scripts + git-ignored .cnnd / raw dataset binaries
├── tests/
│   ├── run_tests.py             # Unified cross-platform test runner (all / suite / single target)
│   ├── test_common.h            # Shared lightweight assertion & summary macros
│   ├── unit/                    # Isolated module tests (tensor, augment, conv, relu, maxpool, dense, dropout, softmax, optimizer)
│   ├── data_engine/             # .cnnd packer, 149 C gatekeeper/stress tests & encapsulation checks
│   └── integration/             # End-to-end Network + Optimizer + Dataset integration tests
├── TASKS.md                     # Categorized engineering task board (v2: AlexNet & Custom CUDA)
└── IMPROVEMENTS.md              # High-level roadmap & architectural notes
```

---

## Future Goals & Direction (`v2` — AlexNet & Custom CUDA)

With **`v1.0-cpu-baseline`** validated against PyTorch on both grayscale **MNIST** (`97.11%`) and RGB **CIFAR-10** (`54.27%`), the next major milestone is evolving `cnn_c` into a GPU-accelerated engine capable of training **AlexNet** — first on **Stanford Tiny-ImageNet / Imagenette**, then scaling to **ImageNet-1K** on an **RTX 5070 (`sm_120`)**:

| Stage | Focus | Key Deliverables | Target |
| :--- | :--- | :--- | :--- |
| **1. Deep-CNN ML Core** *(CPU)* | Make deep 5-conv architectures trainable & verified | Overlapping `MaxPool2D` (`+=`), Dedicated Optimizer (`SGD+Momentum`, `L2 Weight Decay`, `LR Decay`, `Adam`), `Dropout` (train/eval), Numerical Gradient Checker, Top-1/Top-5 metrics | CIFAR-10 **`54.27%` → `75–82%+`** matching PyTorch |
| **2. Custom CUDA Backend** *(RTX 5070)* | Port layers to handwritten GPU kernels under `-DUSE_CUDA` | VRAM `Tensor` lifecycle, Phase 2A correctness kernels (`1e-5` CPU parity), Phase 2B `im2col` + Tiled Shared-Memory GEMM, built-in per-layer profiler + NVIDIA Nsight (`nsys`/`ncu`) | **20–50×** over CPU (naive CUDA); **2–5×** of PyTorch cuDNN (tiled GEMM) |
| **3. AlexNet Validation** *(Tiny-ImageNet & Imagenette)* | Prove full AlexNet before tackling 1.28M-image I/O | On-the-fly data augmentation, best-epoch checkpointing, 61M-param AlexNet | Tiny-ImageNet **~45–55% Top-1 / ~70–75% Top-5**; exact `224×224` PyTorch weight parity (`~1e-5`) |
| **4. ImageNet-1K Scale** *(1.28M imgs)* | Break the full-RAM preload wall | 64-bit sharded disk-streaming `.cnnd` DataLoader + async CPU prefetch thread + CUDA pinned memory & streams | Train full AlexNet on ImageNet-1K (**~55–57% Top-1 / ~78–80% Top-5**) in `<4 GB` host RAM |

See **[TASKS.md](TASKS.md)** for the full categorized task breakdown, ownership tracking, and done criteria (and **[IMPROVEMENTS.md](IMPROVEMENTS.md)** for broader notes).
