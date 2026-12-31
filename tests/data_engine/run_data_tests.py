#!/usr/bin/env python3
"""
tests/run_data_tests.py — Comprehensive test & stress runner for cnn_c's data/ engine.

Runs:
  1. data/pack_cnnd.py CLI tests (idx, cifar, folder*, npy*, --classes-from, negative CLI checks)
  2. Builds & runs tests/test_data.c with -fsanitize=address,undefined -Wall -Wextra -Werror
     (linking ONLY data/dataset.c + tensor/tensor.c to verify zero Network coupling)
  3. Compile-time opaque encapsulation checks (proving external callers cannot inspect Dataset/Sample)
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKER = os.path.join(REPO_ROOT, "cnn", "data_engine", "pack_cnnd.py")
TEST_C = os.path.join(REPO_ROOT, "tests", "data_engine", "test_data.c")


def find_compiler():
    for cc in ("cc", "gcc", "clang"):
        if shutil.which(cc):
            return cc
    raise RuntimeError("No C compiler found on PATH (tried cc, gcc, clang).")


def supports_sanitizers(cc, tmp_dir):
    probe_c = os.path.join(tmp_dir, "_asan_probe.c")
    probe_bin = os.path.join(tmp_dir, "_asan_probe")
    with open(probe_c, "w", encoding="utf-8") as f:
        f.write("int main(void) { return 0; }\n")
    proc = subprocess.run(
        [cc, "-fsanitize=address,undefined", probe_c, "-o", probe_bin],
        cwd=REPO_ROOT, capture_output=True, text=True
    )
    return proc.returncode == 0

CNND_HEADER_FMT = ">4sBBBBiiiiii"


def run_packer(args, expect_ok=True):
    cmd = [sys.executable, PACKER] + args
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"pack_cnnd.py failed unexpectedly:\nCMD: {cmd}\nSTDERR:\n{proc.stderr}"
        )
    if not expect_ok and proc.returncode == 0:
        raise AssertionError(
            f"pack_cnnd.py succeeded when failure was expected:\nCMD: {cmd}\nSTDOUT:\n{proc.stdout}"
        )
    return proc


def write_raw_cnnd(path, magic=b"CNND", version=1, layout=0, pixel_type=0, reserved=0,
                   n=2, h=2, w=2, c=1, num_classes=3, names_blob=b"",
                   pixels=None, labels=None, names_bytes_override=None):
    if pixels is None:
        pixels = bytes([10] * (n * h * w * c))
    if labels is None:
        labels = [0] * n
    names_len = len(names_blob) if names_bytes_override is None else names_bytes_override
    hdr = struct.pack(
        CNND_HEADER_FMT, magic, version, layout, pixel_type, reserved,
        n, h, w, c, num_classes, names_len
    )
    lbl_blob = struct.pack(f">{len(labels)}i", *labels)
    with open(path, "wb") as f:
        f.write(hdr + names_blob + pixels + lbl_blob)


def build_fixtures(tmp_dir):
    print("[Python] Generating valid, stress & adversarial .cnnd fixtures via data/pack_cnnd.py...")

    # 1. IDX3 grayscale (4 images, 4x4x1, no class names)
    idx_img = os.path.join(tmp_dir, "raw_idx3_img")
    idx_lbl = os.path.join(tmp_dir, "raw_idx1_lbl")
    with open(idx_img, "wb") as f:
        f.write(struct.pack(">iiii", 2051, 4, 4, 4))
        f.write(bytes([0] * 16) + bytes([128] * 16) + bytes([255] * 16) + bytes([64] * 16))
    with open(idx_lbl, "wb") as f:
        f.write(struct.pack(">ii", 2049, 4) + bytes([0, 1, 2, 0]))
    run_packer(["idx", "--images", idx_img, "--labels", idx_lbl,
                "--out", os.path.join(tmp_dir, "idx_gray.cnnd")])

    # 2. Multi-file CIFAR-10 .bin (2 files merged -> 3 images, CHW -> NHWC + meta names)
    cif1 = os.path.join(tmp_dir, "cif1.bin")
    cif2 = os.path.join(tmp_dir, "cif2.bin")
    meta = os.path.join(tmp_dir, "meta.txt")
    with open(meta, "w", encoding="utf-8") as f:
        f.write("airplane\nautomobile\nbird\n")
    with open(cif1, "wb") as f:
        f.write(bytes([1]) + bytes([255] * 1024) + bytes([0] * 1024) + bytes([128] * 1024))
        f.write(bytes([0]) + bytes([0] * 1024)   + bytes([255] * 1024) + bytes([0] * 1024))
    with open(cif2, "wb") as f:
        f.write(bytes([2]) + bytes([10] * 1024)  + bytes([20] * 1024) + bytes([30] * 1024))
    cifar_out = os.path.join(tmp_dir, "cifar_rgb.cnnd")
    run_packer(["cifar", "--inputs", cif1, cif2, "--meta", meta, "--out", cifar_out])

    # Verify --classes-from works on cifar mode
    run_packer(["cifar", "--inputs", cif2, "--classes-from", cifar_out,
                "--out", os.path.join(tmp_dir, "cifar_test_from.cnnd")])

    # 3. IDX4 NCHW + IDX1 int32 (>256 classes: 500 classes)
    idx4_img = os.path.join(tmp_dir, "raw_idx4_nchw")
    idx4_lbl = os.path.join(tmp_dir, "raw_idx1_i32")
    with open(idx4_img, "wb") as f:
        f.write(struct.pack(">iiiii", 2052, 4, 3, 4, 4))  # N=4, C=3, H=4, W=4 (NCHW)
        # img 0: R=200, G=100, B=50 (planar)
        f.write(bytes([200] * 16) + bytes([100] * 16) + bytes([50] * 16))
        for _ in range(3):
            f.write(bytes([10] * 48))
    with open(idx4_lbl, "wb") as f:
        f.write(struct.pack(">ii4i", 3073, 4, 0, 255, 256, 499))
    run_packer(["idx", "--images", idx4_img, "--labels", idx4_lbl, "--layout", "nchw",
                "--out", os.path.join(tmp_dir, "idx4_nchw_500cls.cnnd")])

    # 4. 100-sample shuffle isolation fixture (sample i has pixel=i, label=i)
    shuf_img = os.path.join(tmp_dir, "shuf_img")
    shuf_lbl = os.path.join(tmp_dir, "shuf_lbl")
    with open(shuf_img, "wb") as f:
        f.write(struct.pack(">iiii", 2051, 100, 2, 2))
        for i in range(100):
            f.write(bytes([i] * 4))
    with open(shuf_lbl, "wb") as f:
        f.write(struct.pack(">ii", 2049, 100) + bytes(range(100)))
    run_packer(["idx", "--images", shuf_img, "--labels", shuf_lbl,
                "--out", os.path.join(tmp_dir, "shuffle_100.cnnd")])

    # 5. Stress fixture A: 10,000 RGB 32x32x3 images (~30.7 MB)
    stress_10k = os.path.join(tmp_dir, "stress_10k_rgb.cnnd")
    one_rgb = bytes([(i * 37) % 256 for i in range(32 * 32 * 3)])
    hdr_10k = struct.pack(CNND_HEADER_FMT, b"CNND", 1, 0, 0, 0, 10000, 32, 32, 3, 10, 0)
    lbl_10k = struct.pack(">10000i", *(i % 10 for i in range(10000)))
    with open(stress_10k, "wb") as f:
        f.write(hdr_10k)
        for _ in range(10000):
            f.write(one_rgb)
        f.write(lbl_10k)

    # 6. Stress fixture B: 1,000 embedded string class names
    cls_names_1k = b"".join(f"class_{c:04d}\x00".encode("utf-8") for c in range(1000))
    write_raw_cnnd(
        os.path.join(tmp_dir, "stress_1000_classes.cnnd"),
        n=10, h=2, w=2, c=1, num_classes=1000,
        names_blob=cls_names_1k,
        labels=[0, 1, 127, 128, 255, 256, 500, 750, 998, 999],
    )

    # 7. Optional Pillow (folder mode) & NumPy (npy mode) tests
    test_optional_folder_mode(tmp_dir)
    test_optional_npy_mode(tmp_dir)

    # 8. Negative CLI tests for pack_cnnd.py
    bad_cif = os.path.join(tmp_dir, "bad_cif.bin")
    with open(bad_cif, "wb") as f:
        f.write(bytes([0] * 100))  # not multiple of 3073
    run_packer(["cifar", "--inputs", bad_cif, "--out", os.path.join(tmp_dir, "x.cnnd")], expect_ok=False)
    run_packer(["cifar", "--inputs", cif1, "--meta", meta, "--classes-from", cifar_out,
                "--out", os.path.join(tmp_dir, "x.cnnd")], expect_ok=False)

    # 9. Adversarial / malformed .cnnd files for C gatekeeper
    open(os.path.join(tmp_dir, "bad_empty.cnnd"), "wb").write(b"")
    open(os.path.join(tmp_dir, "bad_short_hdr.cnnd"), "wb").write(b"CNND\x01\x00\x00\x00\x00\x01")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_magic.cnnd"), magic=b"NOPE")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_version0.cnnd"), version=0)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_version2.cnnd"), version=2)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_layout1.cnnd"), layout=1)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_layout99.cnnd"), layout=99)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_pixel_type.cnnd"), pixel_type=1)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_reserved.cnnd"), reserved=1)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_zero_n.cnnd"), n=0, pixels=b"", labels=[])
    write_raw_cnnd(os.path.join(tmp_dir, "bad_neg_h.cnnd"), h=-5, pixels=b"")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_zero_cls.cnnd"), num_classes=0)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_neg_names_bytes.cnnd"), names_bytes_override=-4)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_overflow_dims.cnnd"),
                   n=2000000000, h=2000000000, w=2000000000, c=3, pixels=b"", labels=[])

    # Truncated (-1 byte) & trailing garbage (+1 byte)
    good_bytes = open(cifar_out, "rb").read()
    open(os.path.join(tmp_dir, "bad_trunc_1b.cnnd"), "wb").write(good_bytes[:-1])
    open(os.path.join(tmp_dir, "bad_extra_1b.cnnd"), "wb").write(good_bytes + b"\x00")

    # Corrupt class name tables
    write_raw_cnnd(os.path.join(tmp_dir, "bad_names_no_nul.cnnd"), num_classes=2, names_blob=b"cat\x00dog")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_names_empty.cnnd"), num_classes=2, names_blob=b"\x00dog\x00")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_names_too_few.cnnd"), num_classes=3, names_blob=b"cat\x00dog\x00")
    write_raw_cnnd(os.path.join(tmp_dir, "bad_names_too_many.cnnd"), num_classes=2, names_blob=b"a\x00b\x00c\x00")

    # Corrupt labels (negative, == num_classes, huge, high-bit 0x80000000)
    write_raw_cnnd(os.path.join(tmp_dir, "bad_label_neg.cnnd"), num_classes=3, labels=[0, -1])
    write_raw_cnnd(os.path.join(tmp_dir, "bad_label_eq_k.cnnd"), num_classes=3, labels=[0, 3])
    write_raw_cnnd(os.path.join(tmp_dir, "bad_label_huge.cnnd"), num_classes=3, labels=[0, 999999])
    write_raw_cnnd(os.path.join(tmp_dir, "bad_label_highbit.cnnd"), num_classes=3, labels=[0, -2147483648])


def test_optional_folder_mode(tmp_dir):
    try:
        from PIL import Image
    except ImportError:
        print("  [Skip] Pillow not installed — verifying folder mode fails gracefully.")
        run_packer(["folder", "--dir", tmp_dir, "--size", "8", "8", "--channels", "3",
                    "--out", os.path.join(tmp_dir, "f.cnnd")], expect_ok=False)
        return

    tr_dir = os.path.join(tmp_dir, "fld_train")
    te_dir = os.path.join(tmp_dir, "fld_test")
    bad_dir = os.path.join(tmp_dir, "fld_bad")
    os.makedirs(os.path.join(tr_dir, "dog"))
    os.makedirs(os.path.join(tr_dir, "bird"))
    os.makedirs(os.path.join(te_dir, "dog"))
    os.makedirs(os.path.join(bad_dir, "unknown_animal"))

    Image.new("RGB", (16, 12), (255, 0, 0)).save(os.path.join(tr_dir, "dog", "1.png"))
    Image.new("RGB", (10, 10), (0, 255, 0)).save(os.path.join(tr_dir, "bird", "1.png"))
    Image.new("RGB", (12, 16), (0, 0, 255)).save(os.path.join(te_dir, "dog", "1.png"))
    Image.new("RGB", (8, 8), (128, 128, 128)).save(os.path.join(bad_dir, "unknown_animal", "1.png"))

    tr_out = os.path.join(tmp_dir, "fld_train.cnnd")
    te_out = os.path.join(tmp_dir, "fld_test.cnnd")
    run_packer(["folder", "--dir", tr_dir, "--size", "8", "8", "--channels", "3", "--out", tr_out])
    run_packer(["folder", "--dir", te_dir, "--size", "8", "8", "--channels", "3",
                "--classes-from", tr_out, "--out", te_out])
    # Unknown subfolder in test must be rejected!
    run_packer(["folder", "--dir", bad_dir, "--size", "8", "8", "--channels", "3",
                "--classes-from", tr_out, "--out", os.path.join(tmp_dir, "fld_bad.cnnd")],
               expect_ok=False)
    print("  [Pass] folder mode (Pillow) + --classes-from alignment & unknown-class rejection")


def test_optional_npy_mode(tmp_dir):
    try:
        import numpy as np
    except ImportError:
        print("  [Skip] NumPy not installed — verifying npy mode fails gracefully.")
        run_packer(["npy", "--images", "a.npy", "--labels", "b.npy",
                    "--out", os.path.join(tmp_dir, "n.cnnd")], expect_ok=False)
        return

    x_tr = np.zeros((2, 3, 6, 6), dtype=np.float32)
    x_tr[0, 0, :, :] = 1.0  # R=255
    x_tr[1, 2, :, :] = 1.0  # B=255
    y_tr = np.array(["dog", "bird"])
    np.save(os.path.join(tmp_dir, "x_tr.npy"), x_tr)
    np.save(os.path.join(tmp_dir, "y_tr.npy"), y_tr)

    tr_out = os.path.join(tmp_dir, "npy_train.cnnd")
    run_packer(["npy", "--images", os.path.join(tmp_dir, "x_tr.npy"),
                "--labels", os.path.join(tmp_dir, "y_tr.npy"),
                "--layout", "nchw", "--out", tr_out])

    x_te = np.zeros((1, 3, 6, 6), dtype=np.uint8)
    y_te = np.array(["dog"])
    y_bad = np.array(["fish"])
    np.save(os.path.join(tmp_dir, "x_te.npy"), x_te)
    np.save(os.path.join(tmp_dir, "y_te.npy"), y_te)
    np.save(os.path.join(tmp_dir, "y_bad.npy"), y_bad)

    run_packer(["npy", "--images", os.path.join(tmp_dir, "x_te.npy"),
                "--labels", os.path.join(tmp_dir, "y_te.npy"),
                "--layout", "nchw", "--classes-from", tr_out,
                "--out", os.path.join(tmp_dir, "npy_test.cnnd")])
    run_packer(["npy", "--images", os.path.join(tmp_dir, "x_te.npy"),
                "--labels", os.path.join(tmp_dir, "y_bad.npy"),
                "--layout", "nchw", "--classes-from", tr_out,
                "--out", os.path.join(tmp_dir, "npy_bad.cnnd")], expect_ok=False)
    print("  [Pass] npy mode (NumPy) + NCHW->NHWC + string labels & --classes-from")


def test_opaque_encapsulation(cc, tmp_dir):
    print("[Suite 5] Compile-time opaque encapsulation checks (must FAIL to compile)...")
    illegal_snippets = {
        "mutate_ds_count": '#include "cnn/data_engine/dataset.h"\nvoid f(Dataset *d){ d->count = 0; }\n',
        "sizeof_dataset":  '#include "cnn/data_engine/dataset.h"\nsize_t f(void){ return sizeof(Dataset); }\n',
        "mutate_sample":   '#include "cnn/data_engine/dataset.h"\nvoid f(Sample *s){ s->image = 0; }\n',
        "sizeof_sample":   '#include "cnn/data_engine/dataset.h"\nsize_t f(void){ return sizeof(Sample); }\n',
    }
    for name, code in illegal_snippets.items():
        src = os.path.join(tmp_dir, f"encap_{name}.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        proc = subprocess.run(
            [cc, "-I.", "-fsyntax-only", src],
            cwd=REPO_ROOT, capture_output=True, text=True
        )
        if proc.returncode == 0:
            raise AssertionError(f"Encapsulation broken: {name} compiled when it must fail!")
    print("  [Pass] All 4 illegal direct-access snippets rejected by compiler.")


def main():
    tmp_dir = tempfile.mkdtemp(prefix="cnn_c_data_tests_")
    try:
        cc = find_compiler()
        use_san = supports_sanitizers(cc, tmp_dir)
        build_fixtures(tmp_dir)

        # Compile tests/data_engine/test_data.c linking ONLY cnn/data_engine/dataset.c + cnn/tensor/tensor.c
        ext = ".exe" if os.name == "nt" else ""
        test_bin = os.path.join(tmp_dir, "test_data" + ext)
        compile_cmd = [cc, "-O1", "-g"]
        if use_san:
            compile_cmd.append("-fsanitize=address,undefined")
        compile_cmd.extend([
            "-I.", "-Wall", "-Wextra", "-Werror",
            TEST_C, "cnn/data_engine/dataset.c", "cnn/data_engine/augment.c", "cnn/tensor/tensor.c",
            "-lm", "-o", test_bin,
        ])
        san_label = "with ASan + UBSan" if use_san else "without sanitizers (unsupported on this toolchain)"
        print(f"[Build] Compiling tests/data_engine/test_data.c ({cc}, {san_label})...")
        subprocess.check_call(compile_cmd, cwd=REPO_ROOT)

        print("[Run] Executing C unit, gatekeeper & stress tests...")
        subprocess.check_call([test_bin, tmp_dir], cwd=REPO_ROOT)

        test_opaque_encapsulation(cc, tmp_dir)
        print("\nALL DATA ENGINE TESTS PASSED!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
