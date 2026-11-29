#!/usr/bin/env bash
#SBATCH --job-name=life-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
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

SIZES="${SIZES:-512,1024,2048,4096,8192}"
CPU_SIZES="${CPU_SIZES:-512,1024,2048,4096,8192}"
STEPS="${STEPS:-1000}"
WARMUP="${WARMUP:-1}"
REPS="${REPS:-5}"
SEED="${SEED:-42}"
DENSITY="${DENSITY:-0.3}"
RUN_CPU="${RUN_CPU:-1}"
CSV_FILE="${CSV_FILE:-results/benchmark_${SLURM_JOB_ID:-local}.csv}"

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

echo "=== Hardware Info ==="
hostname
lscpu 2>/dev/null | head -n 20 || true
nvidia-smi

echo "=== Configure & Build (Release, ENABLE_CUDA=ON) ==="
CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH}" bash scripts/build_release.sh "${BUILD_DIR}"

rm -f "${CSV_FILE}"

echo "=== GPU Benchmark: Naive ==="
"${BUILD_DIR}/life_gpu" --kernel naive --benchmark \
    --sizes "${SIZES}" --steps "${STEPS}" \
    --warmup "${WARMUP}" --reps "${REPS}" \
    --seed "${SEED}" --density "${DENSITY}" \
    --csv "${CSV_FILE}"

echo "=== GPU Benchmark: Shared ==="
"${BUILD_DIR}/life_gpu" --kernel shared --benchmark \
    --sizes "${SIZES}" --steps "${STEPS}" \
    --warmup "${WARMUP}" --reps "${REPS}" \
    --seed "${SEED}" --density "${DENSITY}" \
    --csv "${CSV_FILE}" --append

if [ "${RUN_CPU}" = "1" ]; then
    echo "=== CPU Benchmark (Same Slurm Node) ==="
    "${BUILD_DIR}/life_cpu" --benchmark \
        --sizes "${CPU_SIZES}" --steps "${STEPS}" \
        --warmup "${WARMUP}" --reps "${REPS}" \
        --seed "${SEED}" --density "${DENSITY}" \
        --csv "${CSV_FILE}" --append
fi

echo "=== Benchmark Complete ==="
echo "CSV written to: ${CSV_FILE}"
