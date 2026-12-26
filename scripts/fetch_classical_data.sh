#!/bin/sh
# Copy the three Bend-lab classical datasets (iris, wine, breast cancer) from a
# local bend-lab cache into data/bendtorch/classical/.
set -eu
CACHE="${BENDLAB_CACHE:-../../bend/bend-lab/reference/.cache/datasets/mstz}"
dst="${1:-data/bendtorch/classical}"
mkdir -p "$dst"
cp "$CACHE/iris/iris.data" "$dst/iris.data"
cp "$CACHE/wine/wine/train.csv" "$dst/wine_train.csv"
cp "$CACHE/breast/cancer/train.csv" "$dst/cancer_train.csv"
cp "$CACHE/optdigits/optdigits.data" "$dst/optdigits.data"
ls -l "$dst"
