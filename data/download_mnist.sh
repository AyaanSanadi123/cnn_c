#!/usr/bin/env bash
# Downloads and extracts the MNIST dataset into the data/ folder (macOS / Linux)
set -euo pipefail

BASE="https://storage.googleapis.com/cvdf-datasets/mnist"
DIR="$(cd "$(dirname "$0")" && pwd)"

for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    echo "Downloading ${f}.gz..."
    curl -fsSL -o "${DIR}/${f}.gz" "${BASE}/${f}.gz"
    echo "Extracting ${f}..."
    gunzip -f "${DIR}/${f}.gz"
done

echo "Done! MNIST files are ready in ${DIR}"
