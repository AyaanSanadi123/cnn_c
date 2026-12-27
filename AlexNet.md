# AlexNet Architecture Guide & `cnn_c` Implementation Spec

Reference blueprint for implementing **AlexNet** (*"ImageNet Classification with Deep Convolutional Neural Networks"*, Krizhevsky, Sutskever & Hinton, NeurIPS 2012) inside **`cnn_c`**, targeting both **Stanford Tiny-ImageNet (`64×64×3`) / Imagenette (`224×224×3`)** and **ImageNet-1K (`1,000` classes)** on an **RTX 5070**.

---

## 1. High-Level Architecture Overview

AlexNet consists of **8 learnable layers** — **5 Convolutional layers** (feature extraction) followed by **3 Fully-Connected (Dense) layers** (classification) — ending in a `1000`-way Softmax.

```mermaid
flowchart LR
    In["Input<br/>227×227×3<br/>(or 224×224×3, p=2)"]
    C1["Conv1 + ReLU<br/>96 × (11×11, s=4)<br/>55×55×96"]
    P1["MaxPool1<br/>3×3, s=2<br/>27×27×96"]
    C2["Conv2 + ReLU<br/>256 × (5×5, s=1, p=2)<br/>27×27×256"]
    P2["MaxPool2<br/>3×3, s=2<br/>13×13×256"]
    C3["Conv3 + ReLU<br/>384 × (3×3, s=1, p=1)<br/>13×13×384"]
    C4["Conv4 + ReLU<br/>384 × (3×3, s=1, p=1)<br/>13×13×384"]
    C5["Conv5 + ReLU<br/>256 × (3×3, s=1, p=1)<br/>13×13×256"]
    P3["MaxPool3<br/>3×3, s=2<br/>6×6×256"]
    FC6["FC6 + ReLU<br/>Dropout(0.5)<br/>9216 → 4096"]
    FC7["FC7 + ReLU<br/>Dropout(0.5)<br/>4096 → 4096"]
    FC8["FC8 + Softmax<br/>4096 → 1000"]

    In --> C1 --> P1 --> C2 --> P2 --> C3 --> C4 --> C5 --> P3 --> FC6 --> FC7 --> FC8
```

### Two Famous Implementation Notes from the 2012 Paper
1. **`224×224` vs. `227×227` (Paper Typo):**
   Using the output formula $H_{\text{out}} = \lfloor (H_{\text{in}} - K + 2P) / S \rfloor + 1$:
   - With `224×224`, `K = 11, S = 4, P = 0` → $\lfloor (224 - 11)/4 \rfloor + 1 = 54$ (not `55`).
   - To get **`55×55`**, either use **`227×227×3` with `pad = 0`** (what Krizhevsky's `cuda-convnet` actually used) or **`224×224×3` with `pad = 2`** (what `torchvision.models.alexnet` uses).
2. **2-GPU Split vs. Unified Single GPU:**
   The 2012 paper split Conv2/Conv4/Conv5 across two 3 GB GTX 580 GPUs (grouped convolutions with `in_C/2` per GPU). On a single **12 GB RTX 5070**, we run the clean **unified single-GPU AlexNet** (full channel connectivity on every Conv layer — no cross-GPU split needed).

---

## 2. Exact Layer-by-Layer Specification (Unified Single-GPU, NHWC)

Input: `(N, 227, 227, 3)` with `pad = 0` on Conv1 *(or `(N, 224, 224, 3)` with `pad = 2` on Conv1)*.

| # | Layer | Kernel / Pool | Stride | Pad | Output Shape `(N, H, W, C)` | Parameters | Share of Params |
| :-: | :--- | :---: | :---: | :---: | :--- | ---: | ---: |
| 0 | **Input** | — | — | — | `(N, 227, 227, 3)` | — | — |
| 1 | **Conv1** + ReLU | `96 × (11×11×3)` | `4` | `0` | `(N, 55, 55, 96)` | `34,944` | `0.06%` |
| 2 | **MaxPool1** *(overlapping)* | `3×3` | `2` | `0` | `(N, 27, 27, 96)` | `0` | — |
| 3 | **Conv2** + ReLU | `256 × (5×5×96)` | `1` | `2` | `(N, 27, 27, 256)` | `614,656` | `0.99%` |
| 4 | **MaxPool2** *(overlapping)* | `3×3` | `2` | `0` | `(N, 13, 13, 256)` | `0` | — |
| 5 | **Conv3** + ReLU | `384 × (3×3×256)` | `1` | `1` | `(N, 13, 13, 384)` | `885,120` | `1.42%` |
| 6 | **Conv4** + ReLU | `384 × (3×3×384)` | `1` | `1` | `(N, 13, 13, 384)` | `1,327,488` | `2.13%` |
| 7 | **Conv5** + ReLU | `256 × (3×3×384)` | `1` | `1` | `(N, 13, 13, 256)` | `884,992` | `1.42%` |
| 8 | **MaxPool3** *(overlapping)* | `3×3` | `2` | `0` | `(N, 6, 6, 256)` | `0` | — |
| 9 | **FC6** + ReLU + **Dropout(`0.5`)** | `9216 → 4096` | — | — | `(N, 1, 1, 4096)` | `37,752,832` | **60.52%** |
| 10 | **FC7** + ReLU + **Dropout(`0.5`)** | `4096 → 4096` | — | — | `(N, 1, 1, 4096)` | `16,781,312` | **26.90%** |
| 11 | **FC8** + Softmax | `4096 → 1000` | — | — | `(N, 1, 1, 1000)` | `4,097,000` | `6.57%` |
| | **Total** | **5 Conv + 3 Dense** | | | **`(N, 1, 1, 1000)`** | **`62,378,344`** | **100%** |

> **Compute vs. Memory Insight:**
> - **Parameters:** Conv1–Conv5 hold only **`3.75M` params (`6.0%`)**, while FC6–FC8 hold **`58.63M` params (`94.0%`)** (`~238 MB` in `float32`, `~714 MB` with gradients + momentum buffers).
> - **Compute:** Conv1–Conv5 dominate **`>90%` of total FLOPs** — which is why GPU `im2col` + Tiled GEMM (`PERF-3`) is the #1 speed lever.
> - **PyTorch `torchvision.models.alexnet` variant:** Uses `64 → 192 → 384 → 256 → 256` conv filters with `224×224` (`pad=2` on Conv1) and omits LRN (`61.10M` params). When verifying pretrained PyTorch parity (`ALEX-2`), match those exact filter counts.

---

## 3. Core Paper Techniques & `cnn_c` Readiness

| Paper Technique (Section) | Original Paper Details | Status in `cnn_c` | Task ID |
| :--- | :--- | :--- | :---: |
| **ReLU Nonlinearity** (§3.1) | $f(x) = \max(0, x)$ — `6×` faster convergence than `tanh` | **Built** (`cnn/layers/relu`) | Done |
| **Overlapping MaxPool** (§3.4) | `3×3`, `stride = 2` (`-0.4%` Top-1 / `-0.3%` Top-5 error vs `2×2`) | **Built** (`+=` fix verified in `pool.c`) | `ARCH-1` (Done) |
| **Dropout `p = 0.5`** (§4.2) | Applied after FC6 & FC7; prevents co-adaptation in 58M FC params | **Planned** (inverted dropout, train/eval mode) | `ARCH-3` |
| **SGD + Momentum + Weight Decay** (§5) | `batch = 128`, `momentum = 0.9`, `weight_decay = 0.0005`, `lr = 0.01` (÷10 on plateau, 3× over ~90 epochs) | **Planned** (`cnn/optimizer/`) | `ARCH-2` |
| **Data Augmentation** (§4.1) | Random `224×224` crops from `256×256` + horizontal flips (`2048×` expansion) + RGB PCA color jitter | **Planned** (flip + crop in `data_engine`) | `DATA-1` |
| **Local Response Norm (LRN)** (§3.3) | Cross-channel normalization after Conv1 & Conv2 (`k=2, n=5, α=1e-4, β=0.75`) | **Optional** (dropped in modern PyTorch AlexNet; BatchNorm supersedes it) | Optional |
| **Top-1 & Top-5 Evaluation** (§2, §6) | ILSVRC-2010 test: **62.5% Top-1 / 83.0% Top-5** · ILSVRC-2012 1-CNN val: **59.3% Top-1 / 81.8% Top-5** | **Planned** (`EvalMetrics`) | `ARCH-5` |

### Optimizer Update Rule from Paper §5
$$v_{i+1} = 0.9 \cdot v_i - 0.0005 \cdot \epsilon \cdot w_i - \epsilon \cdot \left\langle \frac{\partial L}{\partial w}\Big|_{w_i} \right\rangle_{D_i}$$
$$w_{i+1} = w_i + v_{i+1}$$

---

## 4. Target Assembly in `cnn_c` (`Network` API)

### A. Full `227×227` AlexNet (`Imagenette` / `ImageNet-1K`)
```c
Network *net = create_network(batch_size, 227, 227, 3);

// Feature Extractor (5 Conv + 3 Overlapping MaxPool)
net_add_conv(net, 96, 11, 4, 0);   net_add_relu(net);  net_add_maxpool(net, 3, 2, 0); // -> 27x27x96
net_add_conv(net, 256, 5, 1, 2);   net_add_relu(net);  net_add_maxpool(net, 3, 2, 0); // -> 13x13x256
net_add_conv(net, 384, 3, 1, 1);   net_add_relu(net);                                 // -> 13x13x384
net_add_conv(net, 384, 3, 1, 1);   net_add_relu(net);                                 // -> 13x13x384
net_add_conv(net, 256, 3, 1, 1);   net_add_relu(net);  net_add_maxpool(net, 3, 2, 0); // -> 6x6x256

// Classifier (3 Dense + Dropout 0.5 + Softmax)
net_add_dense(net, 4096, INIT_HE); net_add_relu(net);  net_add_dropout(net, 0.5f);    // -> 4096
net_add_dense(net, 4096, INIT_HE); net_add_relu(net);  net_add_dropout(net, 0.5f);    // -> 4096
net_add_dense(net, num_classes, INIT_XAVIER);
net_add_softmax(net);
```

### B. Adapted `64×64` AlexNet for Stanford Tiny-ImageNet (`200` Classes)
On `64×64` inputs, an `11×11, stride = 4` Conv1 collapses spatial size to `14×14` immediately (leaving `1×1` after Pool3). Replacing only the Conv1 stem with `5×5, stride = 2, pad = 2` (or `3×3, stride = 1, pad = 1`) keeps the exact 5-Conv + 3-Overlapping-Pool + 3-FC structure healthy:

- `Conv1(64, 5×5, s=2, p=2)` → `32×32×64` → `Pool1(3×3, s=2, p=1)` → `16×16×64`
- `Conv2(192, 5×5, s=1, p=2)` → `16×16×192` → `Pool2(3×3, s=2, p=1)` → `8×8×192`
- `Conv3(384, 3×3, s=1, p=1)` → `Conv4(256, 3×3, s=1, p=1)` → `Conv5(256, 3×3, s=1, p=1)` → `Pool3(3×3, s=2, p=1)` → `4×4×256` (`4096` features)
- `FC6(4096 → 1024)` + `Dropout(0.5)` → `FC7(1024 → 1024)` + `Dropout(0.5)` → `FC8(1024 → 200)` + `Softmax`

---

## 5. `cnn/data_engine/` Compatibility Matrix (Tiny-ImageNet vs. ImageNet-1K)

| Dataset | Images (Train / Val) | Resolution | `.cnnd` Disk Size (`uint8`) | In-RAM `float32` Tensor | Ready in `cnn/data_engine/` Today? |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MNIST** | `60k / 10k` | `28×28×1` | `47 MB / 8 MB` | `~220 MB` | **Yes** (`pack_cnnd.py idx`) |
| **CIFAR-10** | `50k / 10k` | `32×32×3` | `147 MB / 29 MB` | `~703 MB` | **Yes** (`pack_cnnd.py cifar`) |
| **Imagenette** *(10-class ImageNet)* | `9.5k / 3.9k` | `224×224×3` | `1.42 GB / 0.59 GB` | `~8.1 GB` | **Yes** (`pack_cnnd.py folder` works out of the box!) |
| **Stanford Tiny-ImageNet** *(200 classes)* | `100k / 10k` | `64×64×3` | `1.23 GB / 123 MB` | `~5.4 GB` | **C loader: Yes (`0` C changes).** `pack_cnnd.py` needs a tiny helper for Tiny-ImageNet's `train/<cls>/images/*.JPEG` nesting + `val/val_annotations.txt`. |
| **Full ImageNet-1K** *(1,000 classes)* | `1.28M / 50k` | `224×224×3` | `~193 GB / ~7.5 GB` | `~772 GB` | **No — needs `DATA-3`:** hits 3 hard walls (772 GB RAM preload, Windows 32-bit 2.1 GB `ftell`/`fseek` cap, and `pack_cnnd.py` in-RAM `bytearray`). Requires 64-bit sharded disk-streaming + async prefetch. |
