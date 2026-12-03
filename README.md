# CPE393 Final Project: GPU Acceleration of Conway's Game of Life Using CUDA

Single-repository, single-CMake implementation of Conway's Game of Life with:
- A single-threaded C++17 CPU reference (`life_cpu`) for macOS and Linux
- A CUDA GPU implementation (`life_gpu`) with `--kernel naive` (global memory) and `--kernel shared` (16×16 shared-memory tile with 1-cell halo including corners)
- Row-major grids, toroidal (wrap-around) boundaries, and double-buffered state updates
- Identical text I/O format, deterministic benchmark grid generation, Slurm batch scripts, and plotting tools

## Team Members and Contributions

- **Tachapol Chaimongkolsup (66070503427)** — Project setup (CMake, Slurm scripts, grid I/O & CLI), CPU reference + unit tests, Naive CUDA kernel, correctness checks, and paper/slides 1–4 (problem, motivation & baseline).
- **Phudid Pimpasan (66070503450)** — Shared-memory CUDA kernel (16×16 tile + 1-cell halo), modulo-to-comparison optimization, experiment setup, and paper/slides 5–6 (shared memory & method).
- **Pakkawat Kaolim (66070503446)** — Benchmarking (`512²`–`8192²`), result plots, Nsight Systems profiling & performance analysis, and paper/slides 7–10 (results, analysis & conclusion).

## Hardware and Software Environment

- **Development / Reference (macOS):** MacBook Air (Apple Silicon `arm64`), Apple Clang 21.0.0 (`-std=c++17 -O3`)
- **Slurm Compute Node (`gpu02.slurm.cpe.kmutt.ac.th`):**
  - **CPU:** AMD Ryzen Threadripper 3960X (single-threaded baseline for same-node comparison)
  - **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, Ampere SM 8.6)
  - **Software:** CUDA Toolkit `12.2`, NVIDIA Driver `595.71.05`, GCC 13 (`g++` / `nvcc`)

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
├── scripts/
│   ├── build_release.sh
│   ├── demo.sh
│   └── plot_benchmark.py
├── slurm/
│   ├── benchmark.sbatch
│   ├── profile_ncu.sbatch
│   ├── profile_nsys.sbatch
│   └── smoke.sbatch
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

## Live Demonstration (33×35, 25 Generations)

Run the representative demo and correctness check with a single command:

```bash
bash scripts/demo.sh
```

The script executes the unit test suite (`life_cpu_tests`), runs the `33×35` grid for `25` generations (`data/grid_33x35.txt`), and verifies an exact 0-diff match using `diff -u` across CPU, Naive CUDA, and Shared-Memory CUDA (falling back on CPU-only hosts to comparing live CPU output against the saved RTX 3060 GPU outputs `results/gpu_naive_33x35_25.txt` and `results/gpu_shared_33x35_25.txt`).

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

## Profiling Evidence (Nsight Systems & Nsight Compute)

### Nsight Systems (`nsys`) Timeline Results (4096×4096, 100 Generations)

Timeline profiling on `gpu02` (RTX 3060) via `slurm/profile_nsys.sbatch` is recorded in [`results/slurm-life-nsys-31000.out`](results/slurm-life-nsys-31000.out):

| Metric (`4096×4096`, 100 steps, RTX 3060) | Naive (`life_naive_kernel`) | Shared (`life_shared_kernel`) |
|---|---:|---:|
| Kernel Launches (`cuda_gpu_kern_sum`) | 100 | 100 |
| Avg / Median Kernel Time per Step | **335.2 µs** / 335.2 µs | **536.6 µs** / 536.5 µs |
| Total GPU Kernel Time (100 steps) | **33.520 ms** | **53.655 ms** |
| HtoD `cudaMemcpy` (16.777 MB, 1 call) | 1.400 ms | 1.377 ms |
| DtoH `cudaMemcpy` (16.777 MB, 1 call) | 1.325 ms | 1.372 ms |
| End-to-End App Time (`median_total_ms`) | 37.255 ms | 56.932 ms |
| Final Alive Cell Count | 1,606,452 | 1,606,452 |

- **Zero per-step transfer overhead:** Exactly 1 `HtoD` and 1 `DtoH` `cudaMemcpy` (`16.777 MB` each, `~2.7 ms` combined) confirm double-buffered GPU state across all 100 generations.
- **Per-launch kernel gap:** `life_naive_kernel` averages **335.2 µs/step** vs. **536.6 µs/step** for `life_shared_kernel` (**1.60×** faster per launch at `4096×4096`), while `cudaLaunchKernel` host API overhead averages `~5.5 µs` (`~0.55 ms` total over 100 launches).

### Profiling with Nsight Compute (`ncu`)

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

> **Cluster Permission Note:** On `gpu02.slurm.cpe.kmutt.ac.th`, `ncu` reports `ERR_NVGPUCTRPERM` ([`results/slurm-life-ncu-30997.out`](results/slurm-life-ncu-30997.out)) because NVIDIA GPU hardware performance counters are restricted to administrators (`NVreg_RestrictProfilingToAdminUsers=1`). For user-space CUDA API & kernel timeline statistics, use Nsight Systems (`slurm/profile_nsys.sbatch`):
>
> ```bash
> sbatch --partition=gpu3060 slurm/profile_nsys.sbatch
> ```

## Measured Results Summary (`gpu02`: Threadripper 3960X + RTX 3060, 1,000 Generations)

All results below are medians of 5 repetitions after warm-up on the same Slurm node (`results/benchmark_combined_gpu02.csv`). End-to-end GPU times include H2D and D2H `cudaMemcpy` transfers.

| Grid Size | CPU Median (ms) | Naive Kernel (ms) | Naive Total (ms) | Shared Kernel (ms) | Shared Total (ms) | CPU / Naive (Total) | CPU / Shared (Total) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512×512 | 788.475 | 5.958 | 6.039 | 8.417 | 8.501 | **130.57×** | **92.75×** |
| 1024×1024 | 2,867.565 | 18.333 | 18.600 | 27.684 | 27.955 | **154.17×** | **102.58×** |
| 2048×2048 | 11,349.010 | 74.325 | 75.144 | 125.290 | 126.175 | **151.03×** | **89.95×** |
| 4096×4096 | 44,536.301 | 293.448 | 296.328 | 494.292 | 497.176 | **150.29×** | **89.58×** |
| 8192×8192 | 201,744.662 | 1,173.782 | 1,184.722 | 1,973.625 | 1,985.023 | **170.29×** | **101.63×** |

### Key Optimization Findings
1. **Eliminating Integer Modulo (`%`) in Toroidal Indexing (`benchmark_30996.csv` → `benchmark_30999.csv`):** Replacing `% width`/`% height` with branch-based wrap-around reduced `8192×8192` Naive kernel time from **1,769.1 ms → 1,173.8 ms** (**1.51× faster**) and Shared kernel time from **2,171.8 ms → 1,973.6 ms**.
2. **Naive vs. Shared Memory on Ampere (RTX 3060):** With 1-byte (`uint8_t`) cells, the naive kernel achieves **170.29×** end-to-end speedup over CPU and outperforms the shared-memory kernel (**1,173.8 ms** vs. **1,973.6 ms** at `8192×8192`; **335.2 µs/step** vs. **536.6 µs/step** in Nsight Systems at `4096×4096`). Because `ncu` hardware performance counters were blocked on the cluster (`ERR_NVGPUCTRPERM`), cache hit rates were not measured directly; however, given Ampere's unified 128 KB/SM L1/shared-memory architecture, the naive kernel **likely benefits from cache reuse** without paying explicit halo-loading, shared-memory store/load, or `__syncthreads()` barrier overhead.

Regenerate plots and summary tables from any benchmark CSV with:

```bash
python3 scripts/plot_benchmark.py results/benchmark_combined_gpu02.csv
```

## Credits and Acknowledgments

- Implemented from scratch in C++17 and CUDA Runtime API without external Game of Life solver libraries.
- `src/cuda/shim/bits/` provides minimal glibc 2.38+ / GCC 13 compatibility headers for CUDA 12.2 `nvcc` compilation on modern Linux nodes.
