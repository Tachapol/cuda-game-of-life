#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace life {

struct BenchmarkResult {
    std::string impl;
    int size = 0;
    int steps = 0;
    int warmup = 0;
    int reps = 0;
    uint64_t seed = 0;
    std::vector<double> kernel_ms;
    std::vector<double> total_ms;
    double median_kernel_ms = 0.0;
    double median_total_ms = 0.0;
    std::size_t final_alive = 0;
};

double compute_median(std::vector<double> values);
void print_benchmark_summary(const BenchmarkResult& res);
void write_benchmark_csv(const std::string& path,
                         const std::vector<BenchmarkResult>& results,
                         bool append = false);

}  // namespace life
