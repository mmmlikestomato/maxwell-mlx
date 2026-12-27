#!/bin/sh
set -eu
py=${PYTHON:-.venv/bin/python}
out=$1
mkdir "$out"
for load in 0 1 3; do
    "$py" benchmarks/perf34.py "$out" pair "$load"
done
for i in 1 2; do
    mkdir "$out/$i"
    if [ "$i" = 1 ]; then order="sync async fifo"; else order="fifo async sync"; fi
    for engine in $order; do
        "$py" benchmarks/perf34.py "$out/$i" "$engine" 0
    done
done
