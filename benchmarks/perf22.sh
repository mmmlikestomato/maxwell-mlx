#!/bin/sh
set -eu
out=$1
py=${PYTHON:-.venv/bin/python}
mkdir "$out"
for c in pec pml; do
    "$py" benchmarks/perf22.py "$out" "$c" pipeline reuse
done
for i in 1 2; do
    mkdir "$out/$i"
    if [ "$i" = 1 ]; then order="pipeline reuse"; else order="reuse pipeline"; fi
    for c in pec pml mzi; do
        for e in $order; do
            "$py" benchmarks/perf22.py "$out/$i" "$c" "$e"
        done
    done
done
