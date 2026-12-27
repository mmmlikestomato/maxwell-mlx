#!/bin/sh
set -eu
py=${PYTHON:-.venv/bin/python}
mkdir "$1"
for c in pml pec tiny square wide large mzi; do
    for e in pipeline stream reuse resident; do
        if [ "$e" = resident ] && { [ "$c" = mzi ] || [ "$c" = large ]; }; then continue; fi
        "$py" benchmarks/perf28.py "$1" "$c" "$e" cal
    done
done
