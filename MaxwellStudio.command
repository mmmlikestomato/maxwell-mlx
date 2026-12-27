#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d tmp/gui15/qt/PySide6 ]; then
    export PYTHONPATH="$PWD/tmp/gui15/qt${PYTHONPATH:+:$PYTHONPATH}"
fi
exec .venv/bin/python -m maxwell_mlx.studio
