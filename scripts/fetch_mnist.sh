#!/bin/sh
# Download the four raw MNIST IDX files into data/mnist/.
set -eu
dir="${1:-data/mnist}"
mkdir -p "$dir"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    if [ ! -f "$dir/$f" ]; then
        curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz" -o "$dir/$f.gz"
        gunzip -f "$dir/$f.gz"
    fi
done
ls -l "$dir"
