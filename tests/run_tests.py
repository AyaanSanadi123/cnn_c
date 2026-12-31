#!/usr/bin/env python3
"""
tests/run_tests.py — Unified cross-platform test runner for cnn_c.

Usage:
  python tests/run_tests.py                # Run ALL suites (unit + data_engine + integration)
  python tests/run_tests.py unit           # Run all isolated unit tests
  python tests/run_tests.py data_engine    # Run the data_engine test suite
  python tests/run_tests.py integration    # Run all integration tests
  python tests/run_tests.py conv maxpool   # Run one or more specific tests by name
  python tests/run_tests.py --list         # List all available suites and tests
"""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Minimal C sources per test — enforces strict architectural decoupling.
ALL_ENGINE_SRCS = [
    "cnn/tensor/tensor.c",
    "cnn/data_engine/dataset.c",
    "cnn/data_engine/augment.c",
    "cnn/optimizer/optimizer.c",
    "cnn/layers/conv/conv.c",
    "cnn/layers/relu/relu.c",
    "cnn/layers/maxpool/pool.c",
    "cnn/layers/dense/dense.c",
    "cnn/layers/dropout/dropout.c",
    "cnn/layers/softmax/softmax.c",
    "cnn/model/network.c",
]

TESTS = [
    # --- Unit Tests (strict minimal linking) ---
    {
        "name": "tensor",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_tensor.c",
        "deps": ["cnn/tensor/tensor.c"],
    },
    {
        "name": "augment",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_augment.c",
        "deps": ["cnn/data_engine/augment.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "conv",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_conv.c",
        "deps": ["cnn/layers/conv/conv.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "relu",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_relu.c",
        "deps": ["cnn/layers/relu/relu.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "maxpool",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_maxpool.c",
        "deps": ["cnn/layers/maxpool/pool.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "dense",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_dense.c",
        "deps": ["cnn/layers/dense/dense.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "dropout",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_dropout.c",
        "deps": ["cnn/layers/dropout/dropout.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "softmax",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_softmax.c",
        "deps": ["cnn/layers/softmax/softmax.c", "cnn/tensor/tensor.c"],
    },
    {
        "name": "optimizer",
        "suite": "unit",
        "kind": "c",
        "src": "tests/unit/test_optimizer.c",
        "deps": ["cnn/optimizer/optimizer.c", "cnn/tensor/tensor.c"],
    },
    # --- Data Engine Suite (Python + 149 C checks + encapsulation) ---
    {
        "name": "data",
        "suite": "data_engine",
        "kind": "script",
        "script": "tests/data_engine/run_data_tests.py",
    },
    # --- Integration Tests (full engine stack) ---
    {
        "name": "network",
        "suite": "integration",
        "kind": "c",
        "src": "tests/integration/test_network.c",
        "deps": ALL_ENGINE_SRCS,
        "needs_synth_cnnd": True,
    },
]

SUITES = ("unit", "data_engine", "integration")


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
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    return proc.returncode == 0


def build_synthetic_cnnd(path):
    """Generates a tiny 32-sample 7x7x2 (3-class) .cnnd fixture for integration tests."""
    rng = random.Random(42)
    n, h, w, c, classes = 32, 7, 7, 2, 3
    header = struct.pack(">4sBBBBIIIIII", b"CNND", 1, 0, 0, 0, n, h, w, c, classes, 0)
    pixels = bytearray()
    labels = bytearray()
    for i in range(n):
        lbl = i % classes
        labels.extend(struct.pack(">I", lbl))
        base = 30 if lbl == 0 else (128 if lbl == 1 else 225)
        for _ in range(h * w * c):
            pixels.append(max(0, min(255, base + rng.randint(-15, 15))))
    with open(path, "wb") as f:
        f.write(header + bytes(pixels) + bytes(labels))


def select_tests(args):
    if not args or "all" in args:
        return list(TESTS)

    selected = []
    seen = set()
    valid_suites = set(SUITES)
    by_name = {t["name"]: t for t in TESTS}

    for token in args:
        if token in valid_suites:
            for t in TESTS:
                if t["suite"] == token and t["name"] not in seen:
                    selected.append(t)
                    seen.add(t["name"])
        elif token in by_name:
            if token not in seen:
                selected.append(by_name[token])
                seen.add(token)
        else:
            valid = ", ".join(list(SUITES) + [t["name"] for t in TESTS])
            print(f"Error: Unknown suite or test '{token}'.\nValid targets: {valid}", file=sys.stderr)
            sys.exit(2)
    return selected


def run_c_test(test, cc, use_san, tmp_dir, synth_cnnd):
    ext = ".exe" if os.name == "nt" else ""
    out_bin = os.path.join(tmp_dir, f"test_{test['name']}{ext}")

    cmd = [cc, "-O1", "-g"]
    if use_san:
        cmd.append("-fsanitize=address,undefined")
    cmd.extend(["-I.", "-Wall", "-Wextra", "-Werror", test["src"]] + test["deps"] + ["-lm", "-o", out_bin])

    build = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if build.returncode != 0:
        print(f"[BUILD FAIL] {test['suite']}/{test['name']}\n{build.stderr}", file=sys.stderr)
        return False

    run_cmd = [out_bin]
    if test.get("needs_synth_cnnd"):
        run_cmd.append(synth_cnnd)

    run = subprocess.run(run_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if run.stdout.strip():
        print(run.stdout.rstrip())
    if run.returncode != 0:
        if run.stderr.strip():
            print(run.stderr.rstrip(), file=sys.stderr)
        return False
    return True


def run_script_test(test):
    sys.stdout.flush()
    script_path = os.path.join(REPO_ROOT, test["script"])
    run = subprocess.run([sys.executable, script_path], cwd=REPO_ROOT)
    return run.returncode == 0


def print_list():
    print("Available suites: unit, data_engine, integration\n")
    for suite in SUITES:
        names = [t["name"] for t in TESTS if t["suite"] == suite]
        print(f"  {suite:<13}: {', '.join(names)}")


def main():
    args = sys.argv[1:]
    if "--list" in args or "-l" in args:
        print_list()
        return 0
    if "--help" in args or "-h" in args:
        print(__doc__.strip())
        return 0

    selected = select_tests(args)
    tmp_dir = tempfile.mkdtemp(prefix="cnn_c_tests_")

    try:
        cc = find_compiler()
        use_san = supports_sanitizers(cc, tmp_dir)
        san_str = "ASan+UBSan ON" if use_san else "ASan+UBSan skipped (unsupported on toolchain)"
        print(f"=== cnn_c Test Runner ({cc} | {san_str}) ===\n")

        synth_cnnd = os.path.join(tmp_dir, "synth_network.cnnd")
        if any(t.get("needs_synth_cnnd") for t in selected):
            build_synthetic_cnnd(synth_cnnd)

        results = []
        for test in selected:
            t0 = time.perf_counter()
            if test["kind"] == "c":
                ok = run_c_test(test, cc, use_san, tmp_dir, synth_cnnd)
            else:
                ok = run_script_test(test)
            dt = time.perf_counter() - t0
            results.append((test["suite"], test["name"], ok, dt))

        print("\n=== Summary ===")
        failed = 0
        for suite, name, ok, dt in results:
            status = "PASS" if ok else "FAIL"
            if not ok:
                failed += 1
            print(f"  [{status}] {suite:<12} / {name:<10} ({dt:.2f} s)")

        total = len(results)
        print(f"\nResult: {total - failed}/{total} passed.")
        return 0 if failed == 0 else 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
