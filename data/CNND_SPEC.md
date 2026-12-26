# `.cnnd` Binary Dataset Format Specification (v1)

`.cnnd` is the canonical, self-describing binary dataset container for `cnn_c`.

Instead of shipping fragile parsers (JPEG, PNG, CSV, CIFAR `.bin`, IDX, NCHW transposes, string tokenizers) inside the pure-C neural network engine, `cnn_c` uses a **two-tier gatekeeper architecture**:

```text
TIER 1 — Offline Packer (data/pack_cnnd.py)
  • Decodes IDX, CIFAR-10 .bin, PNG/JPG folders, and NumPy .npy arrays
  • Transposes NCHW -> NHWC, resizes photos, encodes string labels -> int32
  • Emits ONE clean, verified, strictly-NHWC binary file: dataset.cnnd

        ══════════════ HARD BOUNDARY (.cnnd v1 Spec) ══════════════

TIER 2 — Pure-C Data Layer (data/dataset.c)
  • load_cnnd_dataset("dataset.cnnd") validates magic, version, layout == NHWC,
    exact byte length, class name table, and every label in [0 .. num_classes - 1]
  • Unpacks uint8 [0..255] -> float [-0.5, 0.5] into an opaque Dataset *
```

---

## 1. File Structure Overview

Every `.cnnd` file consists of **4 contiguous sections** with zero padding between sections:

```text
┌─────────────────────────────────────────────────────────────┐
│ Section 1: HEADER (32 bytes, big-endian)                    │
│   magic="CNND", version=1, layout=0 (NHWC),                 │
│   pixel_type=0 (uint8), reserved=0,                         │
│   N, H, W, C, num_classes, class_names_bytes                │
├─────────────────────────────────────────────────────────────┤
│ Section 2: CLASS NAME TABLE (class_names_bytes, 0 if none)  │
│   "airplane\0automobile\0bird\0cat\0...\0truck\0"           │
├─────────────────────────────────────────────────────────────┤
│ Section 3: IMAGE PIXELS (N * H * W * C bytes)               │
│   Raw uint8 [0..255] pixels strictly in NHWC order          │
├─────────────────────────────────────────────────────────────┤
│ Section 4: INTEGER LABELS (N * 4 bytes, big-endian int32)   │
│   Encoded class IDs strictly in [0 .. num_classes - 1]      │
└─────────────────────────────────────────────────────────────┘
```

### Exact File-Size Invariant
Every valid `.cnnd` file **must** satisfy:

$$\text{total\_bytes} = 32 + \text{class\_names\_bytes} + (N \cdot H \cdot W \cdot C) + (N \cdot 4)$$

`load_cnnd_dataset()` rejects any file whose byte length differs by even 1 byte.

---

## 2. The 32-Byte Header Specification

All 4-byte integers are **big-endian** (most-significant byte first, portable across x86, ARM, macOS, Linux, and Windows).

| Offset | Size | Type | Field | v1 Contract |
| :---: | :---: | :--- | :--- | :--- |
| `0` | 4 B | `char[4]` | `magic` | Exact ASCII bytes `'C'`, `'N'`, `'N'`, `'D'` (`0x434E4E44`) |
| `4` | 1 B | `uint8` | `version` | Must be `1` |
| `5` | 1 B | `uint8` | `layout` | Must be `0` (`NHWC` interleaved — `cnn_c` strictly rejects `!= 0`) |
| `6` | 1 B | `uint8` | `pixel_type` | Must be `0` (`uint8` in `[0, 255]`) |
| `7` | 1 B | `uint8` | `reserved` | Must be `0` (4-byte alignment padding for future flags) |
| `8` | 4 B | `int32` | `N` | Number of samples (`> 0`) |
| `12` | 4 B | `int32` | `H` | Image height in pixels (`> 0`) |
| `16` | 4 B | `int32` | `W` | Image width in pixels (`> 0`) |
| `20` | 4 B | `int32` | `C` | Channels: `1` for grayscale, `3` for RGB, etc. (`> 0`) |
| `24` | 4 B | `int32` | `num_classes` | Explicit number of classes (`> 0`) |
| `28` | 4 B | `int32` | `class_names_bytes` | Byte length of Section 2 (`>= 0`; `0` means no embedded names) |

---

## 3. Payload Sections & Validation Rules

### Section 2 — Class Name Table *(Optional)*
- If `class_names_bytes == 0`: omitted; `dataset_class_name(ds, id)` returns `NULL`.
- If `class_names_bytes > 0`: contains **exactly `num_classes`** non-empty UTF-8/ASCII strings placed back-to-back, each terminated by a NUL byte (`'\0'`).
  - Example (`3` classes, `13` bytes): `"bird\0cat\0dog\0"`
- In C, `load_cnnd_dataset()` loads the entire block in **one `malloc` + one `fread`** (`names_buf`), verifies the last byte is `'\0'`, and builds an $O(1)$ pointer index `class_names[0 .. num_classes - 1]` pointing directly into `names_buf`.

### Section 3 — Image Pixels (Strictly NHWC)
- `N * H * W * C` raw `unsigned char` (`0..255`) bytes.
- Byte offset of pixel `(n, h, w, c)`:
  $$\text{offset} = \bigl(((n \cdot H + h) \cdot W + w) \cdot C\bigr) + c$$
- During `load_cnnd_dataset()`, every byte is normalized through the shared `unpack_nhwc_to_tensor()` helper:
  $$\text{value} = \frac{\text{pixel}}{255.0} - 0.5 \in [-0.5, +0.5]$$

### Section 4 — Integer Labels (`int32`)
- `N` big-endian signed 32-bit integers (supports up to `2,147,483,647` classes with zero `uint8`/`int32` branching).
- Every label is range-checked on load: `0 <= label < num_classes`.
- During training, `Network` and `Softmax` operate strictly on `int *labels` — zero string overhead.

---

## 4. Packing Datasets with `data/pack_cnnd.py`

### IDX Binary Datasets *(MNIST, Fashion-MNIST, KMNIST, EMNIST — pure Python stdlib)*
```bash
python3 data/pack_cnnd.py idx \
  --images data/train-images-idx3-ubyte \
  --labels data/train-labels-idx1-ubyte \
  --out data/mnist_train.cnnd

python3 data/pack_cnnd.py idx \
  --images data/t10k-images-idx3-ubyte \
  --labels data/t10k-labels-idx1-ubyte \
  --out data/mnist_test.cnnd
```

### CIFAR-10 Binary Files *(CHW → NHWC automatically — pure Python stdlib)*
```bash
python3 data/pack_cnnd.py cifar \
  --inputs data/cifar10/data_batch_1.bin data/cifar10/data_batch_2.bin \
           data/cifar10/data_batch_3.bin data/cifar10/data_batch_4.bin \
           data/cifar10/data_batch_5.bin \
  --meta   data/cifar10/batches.meta.txt \
  --out    data/cifar10_train.cnnd

python3 data/pack_cnnd.py cifar \
  --inputs       data/cifar10/test_batch.bin \
  --classes-from data/cifar10_train.cnnd \
  --out          data/cifar10_test.cnnd
```

### Image Folders with String Labels *(PNG/JPG/BMP — requires `pillow`)*
```bash
# Pack training split (sorted alphabetically -> embeds class table)
python3 data/pack_cnnd.py folder \
  --dir data/pets/train --size 32 32 --channels 3 \
  --out data/pets_train.cnnd

# Pack test split reusing the EXACT same string -> int mapping
python3 data/pack_cnnd.py folder \
  --dir data/pets/test --size 32 32 --channels 3 \
  --classes-from data/pets_train.cnnd \
  --out data/pets_test.cnnd
```

### NumPy Arrays *(NHWC or NCHW, integer or string labels — requires `numpy`)*
```bash
python3 data/pack_cnnd.py npy \
  --images x_train.npy --labels y_train.npy --layout nchw \
  --out data/custom_train.cnnd

python3 data/pack_cnnd.py npy \
  --images x_test.npy --labels y_test.npy --layout nchw \
  --classes-from data/custom_train.cnnd \
  --out data/custom_test.cnnd
```

---

## 5. Loading in Pure C (`cnn_c`)

```c
#include <stdio.h>
#include "cnn.h"

int main(void) {
    Dataset *train = load_cnnd_dataset("data/cifar10_train.cnnd");
    if (train == NULL) {
        return 1;
    }

    printf("Loaded %d samples of (%d, %d, %d), %d classes\n",
           dataset_count(train),
           dataset_height(train),
           dataset_width(train),
           dataset_channels(train),
           dataset_num_classes(train));

    const char *name0 = dataset_class_name(train, 0);
    if (name0 != NULL) {
        printf("Class 0 = %s\n", name0);
    }

    free_dataset(train);
    return 0;
}
```
