#!/bin/sh
# Copy Bend-lab's looped-transformer puzzle data (train.bin, eval-all.bin, eval-hop-1.bin).
set -eu
src="${BENDLAB_LOOPED_DATA:-../../bend/bend-lab/examples/looped_transformer/data}"
dst="${1:-data/bendtorch/looped}"
mkdir -p "$dst"
cp "$src/train.bin" "$src/eval-all.bin" "$src/eval-hop-1.bin" "$dst/"
ls -l "$dst"
