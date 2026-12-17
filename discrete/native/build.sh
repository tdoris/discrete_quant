#!/bin/sh
# Build the native kernels into discrete/native/. Needs g++ and pybind11:
#   uv pip install --python discrete/.venv/bin/python pybind11
#   sh discrete/native/build.sh [python]
set -e
PY=${1:-discrete/.venv/bin/python}
HERE=$(dirname "$0")
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -O3 -march=native -std=c++17 -shared -fPIC -fvisibility=hidden -pthread \
    $($PY -m pybind11 --includes) "$HERE/kernels.cpp" -o "$HERE/_kernels$EXT"
echo "built $HERE/_kernels$EXT"
