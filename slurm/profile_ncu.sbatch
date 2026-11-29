#!/usr/bin/env bash
#SBATCH --job-name=life-ncu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%x-%j.out
#SBATCH --error=results/slurm-%x-%j.err

set -euo pipefail

CUDA_MODULE="${CUDA_MODULE:-cuda/12.2}"
CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH:-86;89}"
BUILD_DIR="${BUILD_DIR:-build-cuda}"
NCU_SIZE="${NCU_SIZE:-4096}"
NCU_STEPS="${NCU_STEPS:-10}"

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

CMAKE_CUDA_ARCH="${CMAKE_CUDA_ARCH}" bash scripts/build_release.sh "${BUILD_DIR}"

echo "=== Nsight Compute: Naive ==="
ncu --target-processes all -f -o "results/profile_naive_${SLURM_JOB_ID:-local}" \
    "${BUILD_DIR}/life_gpu" --kernel naive --benchmark \
    --size "${NCU_SIZE}" --steps "${NCU_STEPS}" --warmup 0 --reps 1

echo "=== Nsight Compute: Shared ==="
ncu --target-processes all -f -o "results/profile_shared_${SLURM_JOB_ID:-local}" \
    "${BUILD_DIR}/life_gpu" --kernel shared --benchmark \
    --size "${NCU_SIZE}" --steps "${NCU_STEPS}" --warmup 0 --reps 1
