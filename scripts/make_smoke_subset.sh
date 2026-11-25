#!/bin/bash
# Copy the scenes listed in a split file (+ all 3 betas, clear image, GT) out of the full dataset.
# usage: make_smoke_subset.sh <cityscapes_root> <out_dir> [splits/pilot_scenes.txt]
set -e
SRC=$1; OUT=$2; LIST=${3:-splits/pilot_scenes.txt}
grep -v '^\s*#' "$LIST" | grep -v '^\s*$' | while read key; do
  city=${key%%_*}
  mkdir -p $OUT/leftImg8bit_foggy/val/$city $OUT/leftImg8bit/val/$city $OUT/gtFine/val/$city
  for b in 0.005 0.01 0.02; do
    cp $SRC/leftImg8bit_foggy/val/$city/${key}_leftImg8bit_foggy_beta_$b.png $OUT/leftImg8bit_foggy/val/$city/
  done
  cp $SRC/leftImg8bit/val/$city/${key}_leftImg8bit.png $OUT/leftImg8bit/val/$city/
  cp $SRC/gtFine/val/$city/${key}_gtFine_instanceIds.png $OUT/gtFine/val/$city/
done
echo "done -> $OUT ($(ls $OUT/leftImg8bit_foggy/val/*/* | wc -l) foggy files). Keep PRIVATE: the license forbids redistribution."
