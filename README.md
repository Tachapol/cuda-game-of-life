# CPE393 Final Project: GPU Acceleration of Conway's Game of Life Using CUDA

Single-repository, single-CMake implementation of Conway's Game of Life with:
- A single-threaded C++17 CPU reference (`life_cpu`) for macOS and Linux
- A CUDA GPU implementation (`life_gpu`) with `--kernel naive` (global memory) and `--kernel shared` (16×16 shared-memory tile with 1-cell halo including corners)
- Row-major grids, toroidal (wrap-around) boundaries, and double-buffered state updates
- Identical text I/O format, deterministic benchmark grid generation, and Slurm batch scripts

## Project Structure

```text
cuda-game-of-life/
├── CMakeLists.txt
├── README.md
├── .gitignore
├── data/
│   ├── block_4x4.txt
│   ├── blinker_5x5.txt
│   ├── glider_8x8.txt
│   └── grid_33x35.txt
├── results/
├── slurm/
│   ├── smoke.sbatch
│   └── benchmark.sbatch
├── src/
│   ├── common/
│   │   ├── benchmark.{hpp,cpp}
│   │   ├── cli.{hpp,cpp}
│   │   └── grid.{hpp,cpp}
│   ├── cpu/
│   │   ├── life_cpu.{hpp,cpp}
│   │   └── main_cpu.cpp
│   └── cuda/
│       ├── life_kernels.{hpp,cu}
│       └── main_gpu.cu
└── tests/
    └── test_cpu.cpp
```

## Grid File Format

Both `--input` and `--output` use the same plain-text format:
- Line 1: `<width> <height>`
- Next `<height>` lines: `<width>` characters of `0` (dead) and `1` (alive)

## Building and Running on macOS (CPU Reference)

`ENABLE_CUDA` defaults to `OFF`, so no CUDA toolkit is required on macOS:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run the 33×35 milestone test (25 generations) on Mac:

```bash
./build/life_cpu --input data/grid_33x35.txt --steps 25 --output results/mac_cpu_33x35_25.txt
```

## Slurm Cluster Setup & Configuration

Before submitting jobs, supply your cluster-specific values either by editing the `#SBATCH` header in `slurm/smoke.sbatch` and `slurm/benchmark.sbatch` or passing them on the `sbatch` command line:

| Setting | Description | Example |
|---|---|---|
| Partition | Slurm partition with GPU nodes | `--partition=gpu` |
| Account | Slurm billing/project account | `--account=cpe393` |
| GPU request | GRES or GPU flag required by your cluster | `--gres=gpu:1` (or `--gpus=1`, `--gres=gpu:a100:1`) |
| `CUDA_MODULE` | Environment module name for CUDA toolkit | `CUDA_MODULE=cuda/12.2` |
| `CMAKE_CUDA_ARCH` | Target SM architecture(s) for `nvcc` | `CMAKE_CUDA_ARCH=80` (A100), `86` (A10), `75` (T4), `70` (V100) |

### 1. Submit Smoke Test (Build + Correctness)

```bash
sbatch --partition=<YOUR_PARTITION> --account=<YOUR_ACCOUNT> \
  --export=ALL,CUDA_MODULE=cuda/12.2,CMAKE_CUDA_ARCH=80 \
  slurm/smoke.sbatch
```

Monitor with `squeue -u $USER`. The job builds `life_cpu` and `life_gpu` in Release mode, runs `ctest`, runs both `naive` and `shared` kernels on `data/grid_33x35.txt` for 25 steps, and checks all fixtures.

### 2. Retrieve Outputs and Compare on Mac

Copy the GPU outputs from the cluster to your Mac and compare against your Mac CPU output with `diff`:

```bash
scp <user>@<cluster>:<repo>/results/gpu_naive_33x35_25.txt results/
scp <user>@<cluster>:<repo>/results/gpu_shared_33x35_25.txt results/

diff -u results/mac_cpu_33x35_25.txt results/gpu_naive_33x35_25.txt
diff -u results/mac_cpu_33x35_25.txt results/gpu_shared_33x35_25.txt
```

No output from `diff` (exit code 0) confirms an exact cell-by-cell match.

### 3. Submit Benchmarks (512²–8192², 1,000 Generations)

```bash
sbatch --partition=<YOUR_PARTITION> --account=<YOUR_ACCOUNT> \
  --export=ALL,CUDA_MODULE=cuda/12.2,CMAKE_CUDA_ARCH=80,REPS=5,WARMUP=1 \
  slurm/benchmark.sbatch
```

Configurable environment variables for `slurm/benchmark.sbatch`:
- `SIZES` (default: `512,1024,2048,4096,8192`)
- `CPU_SIZES` (default: `512,1024,2048,4096,8192`; runs on the same Slurm node)
- `STEPS` (default: `1000`)
- `WARMUP` (default: `1`)
- `REPS` (default: `5`)
- `SEED` (default: `42`)
- `RUN_CPU` (default: `1`; set `0` to skip CPU)
- `CSV_FILE` (default: `results/benchmark_${SLURM_JOB_ID}.csv`)

#### Benchmarking Methodology
- Both CPU and GPU generate identical starting grids from the same deterministic seed.
- Raw timings for every repetition and the post-warmup median are saved to CSV and printed to stdout.
- CPU time is measured with `std::chrono::steady_clock`.
- GPU kernel time is measured with CUDA events (`cudaEventElapsedTime`) around the generation loop; GPU end-to-end time includes host-to-device and device-to-host `cudaMemcpy` transfers.
- **Speedup reporting:** Report CPU-to-GPU speedup only when both CPU and GPU timings come from the **same Slurm node**. Use **Naive vs Shared** on the same GPU to measure the effect of shared-memory tiling.

## Profiling with Nsight Compute (`ncu`)

Submit a dedicated Nsight Compute batch job (uses a small step count `--steps 10` so profiling finishes quickly):

```bash
sbatch --partition=<YOUR_PARTITION> slurm/profile_ncu.sbatch
```

Or run interactively:

```bash
srun --partition=<YOUR_PARTITION> --account=<YOUR_ACCOUNT> --gres=gpu:1 --pty bash
module load cuda/12.2

ncu --set full -o results/profile_naive \
  ./build-cuda/life_gpu --kernel naive --benchmark --size 4096 --steps 10 --warmup 0 --reps 1

ncu --set full -o results/profile_shared \
  ./build-cuda/life_gpu --kernel shared --benchmark --size 4096 --steps 10 --warmup 0 --reps 1
```

Key metrics to compare between `naive` and `shared`:
- `sm__throughput.avg.pct_of_peak_sustained_elapsed` (SM compute throughput)
- `dram__throughput.avg.pct_of_peak_sustained_elapsed` (DRAM bandwidth utilization)
- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` (global memory load sectors reduced by shared-memory halo reuse)
- `launch__occupancy_achieved` (achieved occupancy)
