#!/usr/bin/env bash
set -euo pipefail
: "${GRASPNET_ROOT:?Set GRASPNET_ROOT to the GraspNet data directory}"
camera=${1:?Usage: evaluate.sh CAMERA CHECKPOINT OUTPUT [--cd]}
ckpt=${2:?Specify a checkpoint}
out=${3:?Choose a new output directory}
shift 3
if (( $# > 1 )) || [[ $# == 1 && $1 != --cd ]]; then echo "Only --cd is optional" >&2; exit 2; fi
python_bin=${PYTHON:-python}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$(dirname "$out")"
mkdir "$out"
for split in seen similar novel; do
  "$python_bin" -u "$root/test.py" --camera "$camera" --dataset-root "$GRASPNET_ROOT" \
    --checkpoint "$ckpt" --split "$split" --output "$out/$split" "$@" 2>&1 | tee "$out/$split.log"
done
"$python_bin" "$root/test.py" --summarize "$out" > "$out/summary.txt"
