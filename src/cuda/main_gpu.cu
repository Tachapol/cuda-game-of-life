#include "common/benchmark.hpp"
#include "common/cli.hpp"
#include "common/grid.hpp"
#include "cuda/life_kernels.hpp"

#include <cuda_runtime.h>

#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    try {
        const life::CliOptions opts = life::parse_cli(argc, argv, true);
        if (opts.help) {
            life::print_usage(argv[0], true);
            return 0;
        }

        const life::KernelKind kind = life::parse_kernel_kind(opts.kernel);

        int device_id = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&device_id) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
            std::cout << "[gpu:" << opts.kernel << "] device=" << prop.name << '\n';
        }

        if (!opts.benchmark) {
            const life::Grid initial = life::load_grid_file(opts.input_path);
            life::GpuRunTimings timings{};
            const life::Grid final_grid =
                life::run_gpu(initial, opts.steps, kind, &timings);

            life::save_grid_file(opts.output_path, final_grid);
            std::cout << "[gpu:" << opts.kernel << "] "
                      << initial.width << "x" << initial.height
                      << " steps=" << opts.steps
                      << " kernel_ms=" << timings.kernel_ms
                      << " total_ms=" << timings.total_ms
                      << " alive=" << life::count_alive(final_grid) << '\n';
            return 0;
        }

        bool append_mode = opts.append_csv;
        for (int n : opts.sizes) {
            const life::Grid initial =
                life::generate_random_grid(n, n, opts.seed, opts.density);
            life::Grid output(n, n, 0);
            life::GpuWorkspace ws(n, n);

            for (int w = 0; w < opts.warmup; ++w) {
                (void)life::run_gpu_with_workspace(initial, output, opts.steps, kind, ws);
            }

            life::BenchmarkResult res;
            res.impl = "gpu_" + opts.kernel;
            res.size = n;
            res.steps = opts.steps;
            res.warmup = opts.warmup;
            res.reps = opts.reps;
            res.seed = opts.seed;

            for (int r = 0; r < opts.reps; ++r) {
                const life::GpuRunTimings t =
                    life::run_gpu_with_workspace(initial, output, opts.steps, kind, ws);
                res.kernel_ms.push_back(t.kernel_ms);
                res.total_ms.push_back(t.total_ms);
                if (r == 0) {
                    res.final_alive = life::count_alive(output);
                }
            }

            res.median_kernel_ms = life::compute_median(res.kernel_ms);
            res.median_total_ms = life::compute_median(res.total_ms);
            life::print_benchmark_summary(res);
            std::cout << std::flush;

            if (!opts.csv_path.empty()) {
                life::write_benchmark_csv(opts.csv_path, {res}, append_mode);
                append_mode = true;
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
