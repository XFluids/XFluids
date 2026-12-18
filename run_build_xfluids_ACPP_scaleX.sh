#!/usr/bin/env bash
set -eo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")" && pwd)
source "$PROJECT_ROOT/run_load_env_scaleX.sh"

cmake -S "$PROJECT_ROOT" -B "$PROJECT_ROOT/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DSYCL_COMPILE_SYSTEM=ACPP \
    -DAdaptiveCpp_DIR="$ADAPTIVECPP_ROOT/lib/cmake/AdaptiveCpp" \
    -DBOOST_ROOT="$BOOST_ROOT" \
    -DCMAKE_CXX_COMPILER="${CXX:-$HOME/Apps/llvm-17.06/bin/clang++}" \
    -DCMAKE_INSTALL_RPATH="$ADAPTIVECPP_ROOT/lib;$BOOST_ROOT/lib" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build "$PROJECT_ROOT/build" -j "${JOBS:-$(nproc)}"
