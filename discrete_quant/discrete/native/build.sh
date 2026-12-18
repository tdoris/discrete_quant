#!/bin/sh
# Build the native extensions into discrete_quant/discrete/native/. Needs g++ and pybind11:
#   uv pip install --python discrete_quant/discrete/.venv/bin/python pybind11
#   sh discrete_quant/discrete/native/build.sh [python]
#
# _kernels and _modular have no other dependencies. _bigint needs GMP: with
# libgmp-dev installed it is found automatically; without root, fetch the
# headers next to the system library with
#   (cd /tmp && apt-get download libgmp-dev) && dpkg -x /tmp/libgmp-dev_*.deb discrete_quant/discrete/native/.gmp
set -e
PY=${1:-discrete/.venv/bin/python}
HERE=$(dirname "$0")
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
INC=$($PY -m pybind11 --includes)
FLAGS="-O3 -march=native -std=c++17 -shared -fPIC -fvisibility=hidden"

g++ $FLAGS -pthread $INC "$HERE/kernels.cpp" -o "$HERE/_kernels$EXT"
echo "built _kernels"
g++ $FLAGS -fopenmp $INC "$HERE/modular.cpp" -o "$HERE/_modular$EXT"
echo "built _modular"

LOCAL="$HERE/.gmp/usr"
if [ -f /usr/include/gmp.h ] || [ -f /usr/include/x86_64-linux-gnu/gmp.h ]; then
    g++ $FLAGS -fopenmp $INC "$HERE/bigint.cpp" -lgmp -o "$HERE/_bigint$EXT"
    echo "built _bigint (system GMP)"
elif [ -f "$LOCAL/include/x86_64-linux-gnu/gmp.h" ]; then
    LIB=$(ls /usr/lib/x86_64-linux-gnu/libgmp.so.10 2>/dev/null || ls "$LOCAL"/lib/x86_64-linux-gnu/libgmp.a)
    g++ $FLAGS -fopenmp $INC -I"$LOCAL/include/x86_64-linux-gnu" -I"$LOCAL/include" \
        "$HERE/bigint.cpp" "$LIB" -o "$HERE/_bigint$EXT"
    echo "built _bigint (headers from $LOCAL, library $LIB)"
else
    echo "skipped _bigint: GMP headers not found (see the note at the top of this script)"
fi
