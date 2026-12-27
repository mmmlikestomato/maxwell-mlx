#!/bin/sh
set -eu
py=${PYTHON:-.venv/bin/python}
out=$1
export MAXWELL_MLX_PROFILE="$out/profile.json"
"$py" benchmarks/perf28_check.py "$out"
for i in 1 2; do
    mkdir "$out/$i"
    if [ "$i" = 1 ]; then order="before after"; else order="after before"; fi
    for c in pml pec tiny square wide large mzi; do
        case "$c" in
            large) budget=82 ;;
            mzi) budget=160 ;;
            *) budget=75 ;;
        esac
        for mode in $order; do
            if [ "$mode" = before ]; then
                MAXWELL_MLX_PROFILE="$out/before.json" "$py" benchmarks/perf28.py "$out/$i" "$c" auto check
            else
                "$py" benchmarks/perf28.py "$out/$i" "$c" auto check "$budget"
            fi
            mv "$out/$i/$c-auto.json" "$out/$i/$c-$mode.json"
        done
    done
done
