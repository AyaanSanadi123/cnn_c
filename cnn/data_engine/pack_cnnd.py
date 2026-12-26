#!/usr/bin/env python3
"""
data/pack_cnnd.py — Offline dataset packer for cnn_c (.cnnd v1 binary format).

Converts messy real-world datasets (IDX, CIFAR-10 .bin, image folders with
string labels, or NumPy .npy arrays) into a single, verified, strictly-NHWC
.cnnd file ready for load_cnnd_dataset() in C.

See data/CNND_SPEC.md for the exact 32-byte binary specification.

Subcommands:
  idx     Pack binary IDX3/IDX4 image + IDX1 label files (e.g., MNIST, Fashion-MNIST)
  cifar   Pack one or more CIFAR-10 .bin files (planar CHW -> NHWC)
  folder  Pack a directory of PNG/JPG/BMP images organized by class subfolders
  npy     Pack NumPy images.npy + labels.npy (supports NHWC/NCHW & int/string labels)
"""

import argparse
import os
import struct
import sys
from typing import List, Optional, Sequence, Tuple

CNND_MAGIC = b"CNND"
CNND_VERSION = 1
CNND_LAYOUT_NHWC = 0
CNND_PIXEL_UINT8 = 0
CNND_HEADER_FMT = ">4sBBBBiiiiii"
CNND_HEADER_BYTES = 32  # struct.calcsize(CNND_HEADER_FMT) == 32

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".pgm", ".webp", ".tif", ".tiff"}


# ===========================================================================
# Shared CNND Serialization & Class-Name Helpers
# ===========================================================================

def read_classes_from_txt(path: str) -> List[str]:
    """Reads one non-empty class name per line from a plain text file."""
    with open(path, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f"Class file is empty: {path}")
    return names


def read_classes_from_cnnd(path: str) -> List[str]:
    """Reads the embedded Section 2 class name table from an existing .cnnd file."""
    with open(path, "rb") as f:
        hdr = f.read(CNND_HEADER_BYTES)
        if len(hdr) != CNND_HEADER_BYTES:
            raise ValueError(f"File too short to be a valid .cnnd: {path}")

        magic, version, layout, pixel_type, reserved, n, h, w, c, num_classes, names_bytes = (
            struct.unpack(CNND_HEADER_FMT, hdr)
        )
        if magic != CNND_MAGIC or version != CNND_VERSION:
            raise ValueError(f"Invalid .cnnd header in {path}")
        if names_bytes == 0:
            raise ValueError(f"Reference .cnnd has no embedded class names: {path}")

        raw_names = f.read(names_bytes)
        if len(raw_names) != names_bytes or not raw_names.endswith(b"\x00"):
            raise ValueError(f"Corrupt class name table in {path}")

        names = [part.decode("utf-8") for part in raw_names[:-1].split(b"\x00")]
        if len(names) != num_classes:
            raise ValueError(
                f"Expected {num_classes} class names in {path}, found {len(names)}"
            )
        return names


def resolve_class_names(classes_txt: Optional[str],
                        classes_from: Optional[str]) -> Optional[List[str]]:
    """Loads explicit class names if provided via --classes or --classes-from."""
    if classes_txt and classes_from:
        raise ValueError("Pass either --classes or --classes-from, not both.")
    if classes_from:
        return read_classes_from_cnnd(classes_from)
    if classes_txt:
        return read_classes_from_txt(classes_txt)
    return None


def encode_class_names(class_names: Optional[Sequence[str]]) -> bytes:
    """Packs class names as back-to-back NUL-terminated UTF-8 C strings."""
    if not class_names:
        return b""
    chunks = []
    for i, name in enumerate(class_names):
        if not name or "\x00" in name:
            raise ValueError(f"Invalid class name at index {i}: {name!r}")
        chunks.append(name.encode("utf-8") + b"\x00")
    return b"".join(chunks)


def chw_image_to_hwc(raw_chw: bytes, h: int, w: int, c: int) -> bytes:
    """Converts one planar CHW uint8 image into interleaved HWC bytes (pure stdlib)."""
    plane = h * w
    out = bytearray(plane * c)
    for ch in range(c):
        src_start = ch * plane
        out[ch::c] = raw_chw[src_start:src_start + plane]
    return bytes(out)


def write_cnnd(out_path: str,
               n: int, h: int, w: int, c: int,
               pixel_bytes: bytes,
               labels: Sequence[int],
               num_classes: int,
               class_names: Optional[Sequence[str]] = None) -> None:
    """Validates all invariants and writes a strictly-NHWC .cnnd v1 file."""
    if n <= 0 or h <= 0 or w <= 0 or c <= 0:
        raise ValueError(f"Invalid shape: ({n}, {h}, {w}, {c})")
    if num_classes <= 0:
        raise ValueError(f"Invalid num_classes: {num_classes}")
    if len(labels) != n:
        raise ValueError(f"Label count ({len(labels)}) != image count ({n})")

    expected_pixels = n * h * w * c
    if len(pixel_bytes) != expected_pixels:
        raise ValueError(
            f"Pixel byte length ({len(pixel_bytes)}) != N*H*W*C ({expected_pixels})"
        )

    for idx, lbl in enumerate(labels):
        if lbl < 0 or lbl >= num_classes:
            raise ValueError(
                f"Label {lbl} at sample {idx} is outside [0, {num_classes - 1}]"
            )

    if class_names is not None and len(class_names) != num_classes:
        raise ValueError(
            f"class_names length ({len(class_names)}) != num_classes ({num_classes})"
        )

    names_blob = encode_class_names(class_names)
    header = struct.pack(
        CNND_HEADER_FMT,
        CNND_MAGIC,
        CNND_VERSION,
        CNND_LAYOUT_NHWC,
        CNND_PIXEL_UINT8,
        0,  # reserved
        n,
        h,
        w,
        c,
        num_classes,
        len(names_blob),
    )

    label_blob = struct.pack(f">{n}i", *labels)

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(out_path, "wb") as f:
        f.write(header)
        if names_blob:
            f.write(names_blob)
        f.write(pixel_bytes)
        f.write(label_blob)

    expected_total = CNND_HEADER_BYTES + len(names_blob) + len(pixel_bytes) + len(label_blob)
    actual_total = os.path.getsize(out_path)
    if actual_total != expected_total:
        raise IOError(f"Size verification failed: expected {expected_total}, wrote {actual_total}")

    size_mb = actual_total / (1024.0 * 1024.0)
    print(f"Packed {out_path}")
    print(f"  Shape:       ({n}, {h}, {w}, {c}) [NHWC, uint8]")
    print(f"  Classes:     {num_classes}" + (f" {list(class_names)}" if class_names else " (integer IDs only)"))
    print(f"  File size:   {actual_total:,} bytes ({size_mb:.2f} MB)")


# ===========================================================================
# Mode 1: IDX Binary Files (MNIST, Fashion-MNIST, KMNIST, EMNIST, IDX4)
# ===========================================================================

def cmd_idx(args: argparse.Namespace) -> None:
    with open(args.images, "rb") as f:
        magic, n, d1, d2 = struct.unpack(">iiii", f.read(16))
        if magic == 2051:
            h, w, c = d1, d2, 1
        elif magic == 2052:
            (d3,) = struct.unpack(">i", f.read(4))
            if args.layout == "nhwc":
                h, w, c = d1, d2, d3
            else:
                c, h, w = d1, d2, d3
        else:
            raise ValueError(f"Unsupported IDX image magic: {magic} (expected 2051 or 2052)")

        raw_pixels = f.read()

    expected_px = n * h * w * c
    if len(raw_pixels) != expected_px:
        raise ValueError(f"IDX pixel size mismatch: expected {expected_px}, got {len(raw_pixels)}")

    if magic == 2052 and args.layout == "nchw" and c > 1:
        img_bytes = h * w * c
        converted = bytearray(expected_px)
        for i in range(n):
            chunk = raw_pixels[i * img_bytes:(i + 1) * img_bytes]
            converted[i * img_bytes:(i + 1) * img_bytes] = chw_image_to_hwc(chunk, h, w, c)
        pixel_bytes = bytes(converted)
    else:
        pixel_bytes = raw_pixels

    with open(args.labels, "rb") as f:
        lbl_magic, num_labels = struct.unpack(">ii", f.read(8))
        if num_labels != n:
            raise ValueError(f"Image count ({n}) != label count ({num_labels})")
        if lbl_magic == 2049:
            raw_lbls = f.read()
            if len(raw_lbls) != n:
                raise ValueError("IDX uint8 label file truncated.")
            labels = list(raw_lbls)
        elif lbl_magic == 3073:
            raw_lbls = f.read()
            if len(raw_lbls) != n * 4:
                raise ValueError("IDX int32 label file truncated.")
            labels = list(struct.unpack(f">{n}i", raw_lbls))
        else:
            raise ValueError(f"Unsupported IDX label magic: {lbl_magic} (expected 2049 or 3073)")

    class_names = resolve_class_names(args.classes, args.classes_from)
    inferred_classes = max(labels) + 1
    num_classes = len(class_names) if class_names else (args.num_classes or inferred_classes)

    write_cnnd(args.out, n, h, w, c, pixel_bytes, labels, num_classes, class_names)


# ===========================================================================
# Mode 2: CIFAR-10 Binary Files ([1 label byte + 3072 planar CHW bytes])
# ===========================================================================

def cmd_cifar(args: argparse.Namespace) -> None:
    record_size = 1 + 32 * 32 * 3  # 3073 bytes per CIFAR-10 image
    h, w, c = 32, 32, 3
    img_bytes = h * w * c

    all_pixels = bytearray()
    all_labels: List[int] = []

    for path in args.inputs:
        with open(path, "rb") as f:
            blob = f.read()
        if len(blob) == 0 or len(blob) % record_size != 0:
            raise ValueError(
                f"Invalid CIFAR-10 binary size in {path}: {len(blob)} bytes (not a multiple of {record_size})"
            )
        count = len(blob) // record_size
        for i in range(count):
            offset = i * record_size
            all_labels.append(blob[offset])
            raw_chw = blob[offset + 1:offset + 1 + img_bytes]
            all_pixels.extend(chw_image_to_hwc(raw_chw, h, w, c))

    class_names = resolve_class_names(args.meta, args.classes_from)
    num_classes = len(class_names) if class_names else (max(all_labels) + 1)

    write_cnnd(
        args.out,
        len(all_labels),
        h,
        w,
        c,
        bytes(all_pixels),
        all_labels,
        num_classes,
        class_names,
    )


# ===========================================================================
# Mode 3: Image Folder (subfolders = string class labels, PNG/JPG/BMP)
# ===========================================================================

def _letterbox_pil(img, target_h: int, target_w: int, channels: int):
    """Aspect-preserving letterbox resize matching C's preprocess_image behavior."""
    from PIL import Image

    src_w, src_h = img.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, int(src_w * scale + 0.5)))
    new_h = max(1, min(target_h, int(src_h * scale + 0.5)))

    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    mode = "L" if channels == 1 else "RGB"
    bg = 0 if channels == 1 else (0, 0, 0)
    canvas = Image.new(mode, (target_w, target_h), bg)
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))
    return canvas


def cmd_folder(args: argparse.Namespace) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for 'folder' mode. Install it with: pip install pillow"
        ) from exc

    target_h, target_w = args.size
    channels = args.channels
    if channels not in (1, 3):
        raise ValueError("--channels must be 1 (grayscale) or 3 (RGB)")

    subdirs = sorted(
        d for d in os.listdir(args.dir)
        if os.path.isdir(os.path.join(args.dir, d)) and not d.startswith(".")
    )
    if not subdirs:
        raise ValueError(f"No class subdirectories found in {args.dir}")

    ref_names = resolve_class_names(args.classes, args.classes_from)
    if ref_names is not None:
        unknown = [d for d in subdirs if d not in ref_names]
        if unknown:
            raise ValueError(
                f"Found class folders not present in reference class list: {unknown}"
            )
        class_names = ref_names
    else:
        class_names = subdirs

    name_to_id = {name: i for i, name in enumerate(class_names)}
    mode = "L" if channels == 1 else "RGB"

    all_pixels = bytearray()
    all_labels: List[int] = []

    for cls_name in subdirs:
        cls_dir = os.path.join(args.dir, cls_name)
        cls_id = name_to_id[cls_name]
        files = sorted(
            fn for fn in os.listdir(cls_dir)
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        )
        for fn in files:
            img_path = os.path.join(cls_dir, fn)
            with Image.open(img_path) as im:
                im = im.convert(mode)
                if im.size != (target_w, target_h):
                    im = _letterbox_pil(im, target_h, target_w, channels)
                all_pixels.extend(im.tobytes())
                all_labels.append(cls_id)

    if not all_labels:
        raise ValueError(f"No supported image files found under {args.dir}")

    write_cnnd(
        args.out,
        len(all_labels),
        target_h,
        target_w,
        channels,
        bytes(all_pixels),
        all_labels,
        len(class_names),
        class_names,
    )


# ===========================================================================
# Mode 4: NumPy (.npy) Arrays (NHWC or NCHW, int or string labels)
# ===========================================================================

def cmd_npy(args: argparse.Namespace) -> None:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "NumPy is required for 'npy' mode. Install it with: pip install numpy"
        ) from exc

    imgs = np.load(args.images)
    lbls = np.load(args.labels)

    if imgs.ndim == 3:
        # Grayscale (N, H, W) -> (N, H, W, 1)
        imgs = imgs[:, :, :, np.newaxis]
    elif imgs.ndim == 4:
        if args.layout == "nchw":
            imgs = np.transpose(imgs, (0, 2, 3, 1))
    else:
        raise ValueError(f"Expected 3D or 4D image array, got shape {imgs.shape}")

    if imgs.dtype != np.uint8:
        if np.issubdtype(imgs.dtype, np.floating) and float(imgs.max()) <= 1.0 and float(imgs.min()) >= 0.0:
            imgs = np.clip(np.rint(imgs * 255.0), 0, 255).astype(np.uint8)
        else:
            raise ValueError(
                f"Expected uint8 [0..255] (or float [0..1]) images, got dtype={imgs.dtype} "
                f"range=[{imgs.min()}, {imgs.max()}]"
            )

    imgs = np.ascontiguousarray(imgs, dtype=np.uint8)
    n, h, w, c = [int(x) for x in imgs.shape]

    lbls = np.asarray(lbls).reshape(-1)
    if len(lbls) != n:
        raise ValueError(f"Image count ({n}) != label count ({len(lbls)})")

    ref_names = resolve_class_names(args.classes, args.classes_from)

    # Handle string labels vs integer labels cleanly
    if lbls.dtype.kind in ("U", "S", "O"):
        str_labels = [
            v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
            for v in lbls.tolist()
        ]
        if ref_names is not None:
            class_names = ref_names
            unknown = sorted({s for s in str_labels if s not in class_names})
            if unknown:
                raise ValueError(
                    f"Found labels not present in reference class list: {unknown}"
                )
        else:
            class_names = sorted(set(str_labels))

        name_to_id = {name: i for i, name in enumerate(class_names)}
        int_labels = [name_to_id[s] for s in str_labels]
        num_classes = len(class_names)
    elif np.issubdtype(lbls.dtype, np.integer):
        int_labels = [int(x) for x in lbls.tolist()]
        class_names = ref_names
        inferred = max(int_labels) + 1
        num_classes = len(class_names) if class_names else (args.num_classes or inferred)
    else:
        raise ValueError(f"Unsupported label dtype: {lbls.dtype}")

    write_cnnd(
        args.out,
        n,
        h,
        w,
        c,
        imgs.tobytes(),
        int_labels,
        num_classes,
        class_names,
    )


# ===========================================================================
# CLI Entry Point
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack external image datasets into a strictly-NHWC .cnnd v1 binary file."
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # idx
    p_idx = sub.add_parser("idx", help="Pack IDX3/IDX4 image + IDX1 label files.")
    p_idx.add_argument("--images", required=True, help="Path to IDX3/IDX4 image file.")
    p_idx.add_argument("--labels", required=True, help="Path to IDX1 label file.")
    p_idx.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc",
                       help="Layout of 4D IDX4 input (ignored for 3D IDX3). Default: nhwc.")
    p_idx.add_argument("--classes", help="Optional text file with one class name per line.")
    p_idx.add_argument("--classes-from", help="Copy class names from an existing .cnnd file.")
    p_idx.add_argument("--num-classes", type=int, help="Explicit class count (optional).")
    p_idx.add_argument("--out", required=True, help="Output .cnnd file path.")
    p_idx.set_defaults(func=cmd_idx)

    # cifar
    p_cif = sub.add_parser("cifar", help="Pack one or more CIFAR-10 .bin files (CHW -> NHWC).")
    p_cif.add_argument("--inputs", nargs="+", required=True, help="CIFAR-10 .bin file(s).")
    p_cif.add_argument("--meta", help="Optional batches.meta.txt with one class name per line.")
    p_cif.add_argument("--classes-from", help="Copy class names from an existing .cnnd file.")
    p_cif.add_argument("--out", required=True, help="Output .cnnd file path.")
    p_cif.set_defaults(func=cmd_cifar)

    # folder
    p_fld = sub.add_parser("folder", help="Pack subfolder-labeled PNG/JPG/BMP images.")
    p_fld.add_argument("--dir", required=True, help="Root directory containing class subfolders.")
    p_fld.add_argument("--size", nargs=2, type=int, metavar=("H", "W"), required=True,
                       help="Target image height and width.")
    p_fld.add_argument("--channels", type=int, choices=[1, 3], required=True,
                       help="Target channel count: 1 (grayscale) or 3 (RGB).")
    p_fld.add_argument("--classes", help="Optional text file fixing class order.")
    p_fld.add_argument("--classes-from", help="Reuse exact class order from an existing .cnnd.")
    p_fld.add_argument("--out", required=True, help="Output .cnnd file path.")
    p_fld.set_defaults(func=cmd_folder)

    # npy
    p_npy = sub.add_parser("npy", help="Pack NumPy images.npy + labels.npy arrays.")
    p_npy.add_argument("--images", required=True, help="Path to images .npy file.")
    p_npy.add_argument("--labels", required=True, help="Path to labels .npy file (int or str).")
    p_npy.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc",
                       help="Layout of 4D input images.npy. Default: nhwc.")
    p_npy.add_argument("--classes", help="Optional text file with one class name per line.")
    p_npy.add_argument("--classes-from", help="Reuse exact class order from an existing .cnnd.")
    p_npy.add_argument("--num-classes", type=int, help="Explicit class count for int labels.")
    p_npy.add_argument("--out", required=True, help="Output .cnnd file path.")
    p_npy.set_defaults(func=cmd_npy)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
