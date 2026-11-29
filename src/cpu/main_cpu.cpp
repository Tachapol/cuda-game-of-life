#include "common/benchmark.hpp"
#include "common/cli.hpp"
#include "common/grid.hpp"
#include "cpu/life_cpu.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    try {
        const life::CliOptions opts = life::parse_cli(argc, argv, false);
        if (opts.help) {
            life::print_usage(argv[0], false);
            return 0;
        }

        if (!opts.benchmark) {
            const life::Grid initial = life::load_grid_file(opts.input_path);
            const auto t0 = std::chrono::steady_clock::now();
            const life::Grid final_grid = life::run_cpu(initial, opts.steps);
            const auto t1 = std::chrono::steady_clock::now();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            life::save_grid_file(opts.output_path, final_grid);
            std::cout << "[cpu] " << initial.width << "x" << initial.height
                      << " steps=" << opts.steps
                      << " time_ms=" << elapsed_ms
                      << " alive=" << life::count_alive(final_grid) << '\n';
            return 0;
        }

        bool append_mode = opts.append_csv;
        for (int n : opts.sizes) {
            const life::Grid initial =
                life::generate_random_grid(n, n, opts.seed, opts.density);

            for (int w = 0; w < opts.warmup; ++w) {
                (void)life::run_cpu(initial, opts.steps);
            }

            life::BenchmarkResult res;
            res.impl = "cpu";
            res.size = n;
            res.steps = opts.steps;
            res.warmup = opts.warmup;
            res.reps = opts.reps;
            res.seed = opts.seed;

            for (int r = 0; r < opts.reps; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                const life::Grid out = life::run_cpu(initial, opts.steps);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                res.kernel_ms.push_back(ms);
                res.total_ms.push_back(ms);
                if (r == 0) {
                    res.final_alive = life::count_alive(out);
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
