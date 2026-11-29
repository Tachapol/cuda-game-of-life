#!/usr/bin/env bash
#SBATCH --job-name=life-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=results/slurm-%x-%j.out
#SBATCH --error=results/slurm-%x-%j.err
# Cluster-specific settings (override via sbatch CLI or uncomment below):
# #SBATCH --partition=YOUR_PARTITION
# #SBATCH --account=YOUR_ACCOUNT

set -euo pipefail

# Configurable environment overrides
CUDA_MODULE="${CUDA_MODULE:-cuda/12.2}"
CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH:-86;89}"
BUILD_DIR="${BUILD_DIR:-build-cuda}"

if [ ! -f CMakeLists.txt ] && [ -f ../CMakeLists.txt ]; then
    cd ..
fi

set +u
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh
    [ -f /etc/profile.d/lmod.sh ] && . /etc/profile.d/lmod.sh
fi
if command -v module >/dev/null 2>&1; then
    module load "${CUDA_MODULE}"
fi
set -u

mkdir -p results

echo "=== Node & GPU ==="
hostname
nvidia-smi

echo "=== Configure & Build (Release, ENABLE_CUDA=ON) ==="
CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH}" bash scripts/build_release.sh "${BUILD_DIR}"

echo "=== Run CPU Unit Tests ==="
if command -v ctest >/dev/null 2>&1 && [ -f "${BUILD_DIR}/CTestTestfile.cmake" ]; then
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
else
    "${BUILD_DIR}/life_cpu_tests" data
fi

echo "=== Smoke Test: 33x35 Grid, 25 Steps ==="
"${BUILD_DIR}/life_cpu" --input data/grid_33x35.txt --steps 25 --output results/cpu_33x35_25.txt
"${BUILD_DIR}/life_gpu" --kernel naive --input data/grid_33x35.txt --steps 25 --output results/gpu_naive_33x35_25.txt
"${BUILD_DIR}/life_gpu" --kernel shared --input data/grid_33x35.txt --steps 25 --output results/gpu_shared_33x35_25.txt

diff -u results/cpu_33x35_25.txt results/gpu_naive_33x35_25.txt
diff -u results/cpu_33x35_25.txt results/gpu_shared_33x35_25.txt
echo "[PASS] 33x35 (25 steps) exact match across CPU, GPU naive, and GPU shared."

echo "=== Smoke Test: Fixtures (odd & even steps) ==="
for pair in "block_4x4.txt 1" "block_4x4.txt 2" "blinker_5x5.txt 1" "blinker_5x5.txt 2" "glider_8x8.txt 5" "glider_8x8.txt 32"; do
    set -- $pair
    fixture="$1"
    steps="$2"
    "${BUILD_DIR}/life_cpu" --input "data/${fixture}" --steps "${steps}" --output "results/tmp_cpu_${fixture}_${steps}.txt" >/dev/null
    "${BUILD_DIR}/life_gpu" --kernel naive --input "data/${fixture}" --steps "${steps}" --output "results/tmp_naive_${fixture}_${steps}.txt" >/dev/null
    "${BUILD_DIR}/life_gpu" --kernel shared --input "data/${fixture}" --steps "${steps}" --output "results/tmp_shared_${fixture}_${steps}.txt" >/dev/null
    diff -u "results/tmp_cpu_${fixture}_${steps}.txt" "results/tmp_naive_${fixture}_${steps}.txt"
    diff -u "results/tmp_cpu_${fixture}_${steps}.txt" "results/tmp_shared_${fixture}_${steps}.txt"
    rm -f "results/tmp_cpu_${fixture}_${steps}.txt" "results/tmp_naive_${fixture}_${steps}.txt" "results/tmp_shared_${fixture}_${steps}.txt"
    echo "[PASS] ${fixture} steps=${steps}"
done
