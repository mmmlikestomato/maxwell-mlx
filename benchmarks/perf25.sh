#!/bin/sh
set -eu
out=$1
py=${PYTHON:-.venv/bin/python}
export MAXWELL_MLX_PROFILE="$out/profile.json"
test -f "$MAXWELL_MLX_PROFILE"
for e in reuse pipeline; do
    "$py" benchmarks/perf25_check.py "$out" pml "$e" auto
done
for i in 1 2; do
    mkdir "$out/$i"
    if [ "$i" = 1 ]; then order="reuse pipeline auto"; else order="auto pipeline reuse"; fi
    for c in pml pec mzi; do
        if [ "$c" = mzi ]; then "$py" benchmarks/perf25_check.py "$out/$i" "$c" stream; fi
        for e in $order; do
            "$py" benchmarks/perf25_check.py "$out/$i" "$c" "$e"
        done
    done
done
