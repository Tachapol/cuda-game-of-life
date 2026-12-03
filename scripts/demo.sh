#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUDA_DIR="${BUILD_DIR:-build-cuda}"
CPU_DIR="${CPU_BUILD_DIR:-build}"

mkdir -p results
trap 'rm -f results/tmp_demo_*.txt' EXIT

if [ -x "${CUDA_DIR}/life_gpu" ] && [ -x "${CUDA_DIR}/life_cpu" ]; then
    echo "=== Running Unit Tests (${CUDA_DIR}) ==="
    if command -v ctest >/dev/null 2>&1 && [ -f "${CUDA_DIR}/CTestTestfile.cmake" ]; then
        ctest --test-dir "${CUDA_DIR}" --output-on-failure
    else
        "${CUDA_DIR}/life_cpu_tests" data
    fi

    echo "=== Live Demo: 33x35 Grid, 25 Generations (CPU vs GPU Naive & Shared) ==="
    "${CUDA_DIR}/life_cpu" --input data/grid_33x35.txt --steps 25 --output results/tmp_demo_cpu_33x35_25.txt
    "${CUDA_DIR}/life_gpu" --kernel naive --input data/grid_33x35.txt --steps 25 --output results/tmp_demo_gpu_naive_33x35_25.txt
    "${CUDA_DIR}/life_gpu" --kernel shared --input data/grid_33x35.txt --steps 25 --output results/tmp_demo_gpu_shared_33x35_25.txt

    diff -u results/tmp_demo_cpu_33x35_25.txt results/tmp_demo_gpu_naive_33x35_25.txt
    diff -u results/tmp_demo_cpu_33x35_25.txt results/tmp_demo_gpu_shared_33x35_25.txt
    echo "[PASS] 33x35 (25 steps): exact 0-diff match across live CPU, GPU naive, and GPU shared."
else
    if [ ! -x "${CPU_DIR}/life_cpu" ] || [ ! -x "${CPU_DIR}/life_cpu_tests" ]; then
        echo "=== Building CPU Reference (${CPU_DIR}) ==="
        cmake -S . -B "${CPU_DIR}" -DCMAKE_BUILD_TYPE=Release
        cmake --build "${CPU_DIR}" -j
    fi

    echo "=== Running Unit Tests (${CPU_DIR}) ==="
    "${CPU_DIR}/life_cpu_tests" data

    echo "=== Demo (CPU-Only Host): 33x35 Grid, 25 Generations ==="
    "${CPU_DIR}/life_cpu" --input data/grid_33x35.txt --steps 25 --output results/tmp_demo_cpu_33x35_25.txt

    diff -u results/tmp_demo_cpu_33x35_25.txt results/gpu_naive_33x35_25.txt
    diff -u results/tmp_demo_cpu_33x35_25.txt results/gpu_shared_33x35_25.txt
    echo "[PASS] 33x35 (25 steps): exact 0-diff match between live CPU output and saved RTX 3060 GPU naive/shared outputs."
    echo "Note: Running on a CUDA node with ./${CUDA_DIR}/life_gpu executes both GPU kernels live."
fi
