#!/bin/sh
# UWB ranges of the same 18 training sequences as published in the ULoc
# repository (about 80 MB). Optional, for a comparison with MCDUWB.zip.
#   sh docker/fetch_measured.sh measured
#   docker run --rm -v "$PWD/measured:/work/Calibration/MCDUWB/train:ro" \
#       gp-uwb-calibration
set -eu
dir=${1:-measured}
base=https://raw.githubusercontent.com/brytsknguyen/uloc/9e0c71f121521e540ca3ad391a922d3925d4fede/data/MCDUWB_gndtruth/train
mkdir -p "$dir"
for s in day_01 day_03 day_04 day_05 day_06 day_07 day_08 day_09 \
         night_01 night_03 night_05 night_06 night_07 night_08 night_09 \
         night_10 night_11 night_12; do
  curl -fsSL --retry 8 -o "$dir/ntu_${s}_packed.csv" "$base/ntu_${s}_packed.csv"
done
