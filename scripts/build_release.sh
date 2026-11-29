#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build-cuda}"
CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH:-86;89}"

if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /storage/slurm/apps/cuda/12.2/bin; do
        if [ -x "${d}/nvcc" ]; then
            export PATH="${d}:${PATH}"
            break
        fi
    done
fi

if command -v cmake >/dev/null 2>&1; then
    cmake -S . -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCH}"
    cmake --build "${BUILD_DIR}" -j
else
    echo "cmake not found; falling back to direct g++ and nvcc Release build."
    mkdir -p "${BUILD_DIR}"

    GENCODE_FLAGS=""
    IFS=';' read -ra ARCHS <<< "${CMAKE_CUDA_ARCH}"
    for arch in "${ARCHS[@]}"; do
        [ -n "${arch}" ] && GENCODE_FLAGS="${GENCODE_FLAGS} -gencode arch=compute_${arch},code=sm_${arch}"
    done

    g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Isrc \
        src/common/grid.cpp src/common/cli.cpp src/common/benchmark.cpp \
        src/cpu/life_cpu.cpp tests/test_cpu.cpp \
        -o "${BUILD_DIR}/life_cpu_tests"

    g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Isrc \
        src/common/grid.cpp src/common/cli.cpp src/common/benchmark.cpp \
        src/cpu/life_cpu.cpp src/cpu/main_cpu.cpp \
        -o "${BUILD_DIR}/life_cpu"

    CCBIN_ARGS=()
    for candidate in g++-12 g++-11; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            CCBIN_ARGS=(-ccbin "$(command -v "${candidate}")")
            break
        fi
    done

    # shellcheck disable=SC2086
    nvcc -std=c++17 -O3 -DNDEBUG --allow-unsupported-compiler ${CCBIN_ARGS[@]+"${CCBIN_ARGS[@]}"} \
        -Isrc/cuda/shim -Isrc ${GENCODE_FLAGS} \
        src/common/grid.cpp src/common/cli.cpp src/common/benchmark.cpp \
        src/cuda/life_kernels.cu src/cuda/main_gpu.cu \
        -o "${BUILD_DIR}/life_gpu"
fi
