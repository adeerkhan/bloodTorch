#!/bin/sh
# Copy the BendTorch reference data (initial weights, tiny-Llama batches, Tiny Shakespeare)
# from a local BendTorch checkout into data/bendtorch/.
set -eu
src="${BENDTORCH_DIR:-../../bend/bendtorch}/data"
dst="${1:-data/bendtorch}"
mkdir -p "$dst/mnist" "$dst/tiny"
cp "$src/mnist/init.bin" "$src/mnist/"*idx*-ubyte "$dst/mnist/"
cp "$src/tiny/init.bin" "$src/tiny/batches.bin" "$src/tiny/vocab.txt" "$src/tiny/input.txt" "$dst/tiny/"
rm -rf "$dst/tiny/init" && cp -r "$src/tiny/init" "$dst/tiny/init"
ls -l "$dst/mnist" "$dst/tiny" | head
