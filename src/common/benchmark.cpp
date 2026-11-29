#include "common/benchmark.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace life {

double compute_median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2 == 1) {
        return values[n / 2];
    }
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

void print_benchmark_summary(const BenchmarkResult& res) {
    std::cout << std::fixed << std::setprecision(3)
              << "[" << res.impl << "] size=" << res.size << "x" << res.size
              << " steps=" << res.steps
              << " warmup=" << res.warmup
              << " reps=" << res.reps
              << " median_kernel_ms=" << res.median_kernel_ms
              << " median_total_ms=" << res.median_total_ms
              << " final_alive=" << res.final_alive
              << "\n  raw_kernel_ms: ";
    for (std::size_t i = 0; i < res.kernel_ms.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << res.kernel_ms[i];
    }
    std::cout << "\n  raw_total_ms:  ";
    for (std::size_t i = 0; i < res.total_ms.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << res.total_ms[i];
    }
    std::cout << '\n';
}

void write_benchmark_csv(const std::string& path,
                         const std::vector<BenchmarkResult>& results,
                         bool append) {
    bool write_header = !append;
    if (append) {
        std::ifstream check(path);
        if (!check.good() || check.peek() == std::ifstream::traits_type::eof()) {
            write_header = true;
        }
    }

    std::ofstream out(path, append ? std::ios::app : std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output file: " + path);
    }

    if (write_header) {
        out << "impl,size,steps,warmup,reps,seed,rep,kernel_ms,total_ms,"
               "median_kernel_ms,median_total_ms,final_alive\n";
    }

    out << std::fixed << std::setprecision(4);
    for (const auto& r : results) {
        for (int rep = 0; rep < static_cast<int>(r.total_ms.size()); ++rep) {
            const double kms = rep < static_cast<int>(r.kernel_ms.size())
                                   ? r.kernel_ms[static_cast<std::size_t>(rep)]
                                   : r.total_ms[static_cast<std::size_t>(rep)];
            out << r.impl << ','
                << r.size << ','
                << r.steps << ','
                << r.warmup << ','
                << r.reps << ','
                << r.seed << ','
                << (rep + 1) << ','
                << kms << ','
                << r.total_ms[static_cast<std::size_t>(rep)] << ','
                << r.median_kernel_ms << ','
                << r.median_total_ms << ','
                << r.final_alive << '\n';
        }
    }
}

}  // namespace life
