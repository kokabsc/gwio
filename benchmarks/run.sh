#!/usr/bin/env bash
# Time the benchmarks with one Python and write a pytest-benchmark JSON file.
#
# Usage: benchmarks/run.sh PYTHON OUTPUT.json
#
# Everything here is to make two runs comparable on a noisy machine: one CPU, one
# thread in the numerical libraries, the loaders' files in memory, the garbage
# collector off, and enough rounds for the fastest call to be a steady number.
set -euo pipefail

python=$1
output=$2

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

pin=()
if command -v taskset > /dev/null 2>&1; then
    # The last CPU: the first is where the system's own work tends to land.
    pin=(taskset -c "$(($(nproc) - 1))")
fi

basetemp=()
if [ -d /dev/shm ] && [ -w /dev/shm ]; then
    basetemp=(--basetemp "$(mktemp -d /dev/shm/gwio-bench-XXXXXX)/tmp")
fi

"${pin[@]}" "${python}" -m pytest benchmarks \
    --benchmark-only \
    --benchmark-disable-gc \
    --benchmark-warmup=on \
    --benchmark-warmup-iterations=2 \
    --benchmark-min-rounds=15 \
    --benchmark-max-time=1.5 \
    --benchmark-json="${output}" \
    "${basetemp[@]}" \
    -p no:cacheprovider -q

if [ ${#basetemp[@]} -gt 0 ]; then
    rm -rf "$(dirname "${basetemp[1]}")"
fi
