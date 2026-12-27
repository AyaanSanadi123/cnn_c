# Planned Improvements & Engineering Roadmap

This document tracks architectural and performance upgrades planned after the **`model-1`** baseline.
Core **architecture** improvements are prioritized first; **performance engineering** comes next once the architecture and test safety nets are solid.

---

## Work in Progress

1. **Model Serialization (Save & Load Weights)** *(PR #1)*
   - Add a lightweight binary checkpoint format (header + layer shapes + raw `real_t` weights/biases) to save trained models to disk and reload them for inference or resumed training.

2. **Cleaner Public Model API (De-clutter `main.c`)**
   - Introduce a generic `Layer` interface and `Network` / `Sequential` container (`network_add`, `network_forward`, `network_train_step`, `network_evaluate`).
   - Keep `main.c` focused purely on assembling the model and running experiments rather than manually chaining every forward/backward call.

3. **Live Single-Image Inference (`network_predict`) & Variable-Batch Support (`in->N`)** *(pairs with PR #1: Model Serialization & FastAPI `/predict/image`)*
   - **Variable batch size in forward passes:** `conv_forward` (`conv/conv.c`) and `maxpool_forward` (`MaxPool2D/pool.c`) currently loop over `layer->out->N` (`batch_size`) instead of `in->N`. Passing an `N = 1` `Sample *` from `preprocess_image()` into a `batch_size = 16` `Network` will read past the end of `sample->image->data`. Update every layer's `*_forward` to validate `in->N <= max_batch_size`, loop over `in->N`, and set `layer->out->N = in->N` — fixing both single-image inference and leftover partial batches at the end of an epoch.
   - **Public `network_predict(Network *net, const Sample *s, ...)` entry gate:** validate `sample_height/width/channels(s)` against `net->batch_images` once at entry, run `network_forward` on `sample_tensor(s)`, and return predicted class ID + probability vector for downstream consumers (such as PR #1's FastAPI `/predict/image` endpoint).

---

## Architecture Improvements *(Priority 1)*

1. **Dedicated Optimizer Module**
   - **Decouple gradients from updates:** store explicit `d_kernels` / `d_weights` and `d_biases` gradient buffers inside `Conv2D` and `Dense`, add a `zero_grad` step, and remove `lr` from layer `backprop` functions so optimizers can be swapped cleanly without touching layer code.
   - **SGD + Momentum (e.g., `momentum = 0.9`):** maintain a per-parameter velocity buffer `v` (`v = momentum * v + grad`, `w -= lr * v`) — essential for deeper architectures like AlexNet, where plain SGD struggles to converge.
   - **L2 Weight Decay (e.g., `5e-4`):** apply weight regularization (`grad += weight_decay * w`) on kernels and dense weights (excluding biases) to prevent overfitting and keep weights well-behaved.
   - **Learning-Rate Decay (Schedulers):** support epoch-based LR schedules (step decay, exponential decay, or cosine annealing) so training moves fast early and settles cleanly into lower-loss minima later.
   - **Adam:** add adaptive per-parameter updates with first/second moment buffers (`m`, `v`) and bias correction (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`).

2. **Multi-Dataset Evaluation & PyTorch / Keras Parity**
   - Evaluate the engine on additional datasets (e.g., **Fashion-MNIST**, **CIFAR-10** with 3-channel RGB inputs).
   - Benchmark convergence curves and final test accuracy directly against an identical architecture in PyTorch / Keras.

3. **Hyperparameter Grid Search Engine**
   - Build a clean sweep runner to test combinations of learning rate, batch size, filter counts, and layer depths, logging loss, accuracy, and runtime for every configuration.

4. **Correctness & Developer Ergonomics**
   - **Numerical gradient check suite:** finite-difference tests `(f(x + ε) - f(x - ε)) / (2ε)` for every layer to guarantee backprop accuracy before any refactor or optimization.
   - **Build system & CLI flags:** add a `Makefile` / `CMakeLists.txt` and CLI arguments (`--lr`, `--batch-size`, `--epochs`, `--seed`) so experiments don't require editing and recompiling `main.c`.
   - **Normalization & training utilities:** optional BatchNorm (and inference-time Conv+BN folding) for deeper models.

5. **Dropout & Data Augmentation**
   - **Dropout layer (`dropout/`):** design an inverted-dropout layer with explicit train vs. eval mode (`training = 1` randomly zeroes activations and scales by `1 / (1 - p)` with a cached mask for backprop; `training = 0` passes activations through unchanged).
   - **Data augmentation pipeline:** design on-the-fly image transforms during batch loading (e.g., random horizontal flip, random crop/shift, small rotations, brightness/noise jitter) applied only during training to reduce overfitting on harder datasets like Fashion-MNIST and CIFAR-10.

---

## Performance Engineering *(Priority 2 — After Architecture)*

1. **Dedicated Performance & Diagnostic Toolkit (Separate Directory)**
   - Move profiling out of ad-hoc timers into a standalone module (e.g., `profiler/` or `diag/`) that tracks per-layer forward/backprop time, throughput (`images/sec`), memory footprint, and gradient health/norms to pinpoint bottlenecks before optimizing.

2. **Custom Arena Allocator**
   - Replace individual `malloc` / `calloc` calls with a contiguous, 32-byte-aligned memory arena for faster startup, zero fragmentation, instant teardown, and SIMD-friendly alignment.

3. **SIMD Vectorization**
   - Accelerate hot multiply-accumulate loops in `Conv2D` and `Dense` using AVX2 / FMA intrinsics (or restructuring inner loops for reliable GCC auto-vectorization) to process 8 `float`s per instruction.

4. **Multi-Threading & Concurrency**
   - Parallelize independent batch samples (`n`) and output filters (`f`) across CPU cores using OpenMP or pthreads.

5. **Algorithmic `Conv2D` & Memory Optimizations**
   - **`im2col` + GEMM:** convert sliding-window convolutions into cache-friendly matrix multiplications that pair naturally with SIMD.
   - **Skip `conv1->d_in`:** avoid computing unused input gradients on the very first layer of the network.
   - **Cache-friendly loop ordering:** reduce stride jumps and redundant index calculations inside `conv_patch_dot` and `conv_kernel_grad`.
