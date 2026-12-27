#!/bin/sh
set -eu
py=${PYTHON:-.venv/bin/python}
out=$1
mkdir "$out"
for load in 0 1 3; do
    "$py" benchmarks/perf31.py "$out" pair "$load"
done
for i in 1 2; do
    mkdir "$out/$i"
    if [ "$i" = 1 ]; then order="resident prepared"; else order="prepared resident"; fi
    for engine in $order; do
        "$py" benchmarks/perf31.py "$out/$i" "$engine" 0
    done
done
