#!/bin/sh
# Optional source-tree backend. Compile locally with Apple's command line tools.
set -eu
cd "$(dirname "$0")/../src/maxwell_mlx/fdtd"
xcrun clang -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal dispatch.m -o _dispatch.dylib
