#!/usr/bin/env bash
# Configure and build both arms with this script. Media archives are from fetch-media-sources.sh.
set -euo pipefail
src=$(realpath "${1:?source checkout}")
build=$(realpath -m "${2:?build directory}")
shift 2
cuda=${CUDA_ROOT:-/usr/local/cuda-12.9}
args=(-S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CUDA_ARCHITECTURES=70 -DNINFER_CUDA_PTX=OFF -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc"
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
      -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DBUILD_TESTING=ON -DNINFER_MULTICALL=OFF
      -DNINFER_BUILD_BENCHMARKS=OFF -DNINFER_MEDIA_SOURCES_DIR="${MEDIA_DIR:?pinned media archives}")
if [[ -n ${CUTLASS_DIR:-} ]]; then args+=(-DNINFER_VOLTA_CUTLASS_DIR="$CUTLASS_DIR"); fi
if command -v ccache >/dev/null; then
    for lang in C CXX CUDA; do args+=("-DCMAKE_${lang}_COMPILER_LAUNCHER=ccache"); done
fi
cmake "${args[@]}"
if (( $# == 0 )); then set -- ninfer-serve ninfer-perplexity; fi
cmake --build "$build" --parallel "${JOBS:-6}" --target "$@"
