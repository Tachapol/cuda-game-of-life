#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace life {

struct CliOptions {
    std::string input_path;
    std::string output_path;
    int steps = -1;
    std::string kernel = "shared";  // "naive" or "shared" (GPU only)
    bool benchmark = false;
    std::vector<int> sizes;
    int warmup = 1;
    int reps = 5;
    uint64_t seed = 42;
    double density = 0.3;
    std::string csv_path;
    bool append_csv = false;
    bool help = false;
};

CliOptions parse_cli(int argc, char** argv, bool is_gpu);
void print_usage(const char* prog_name, bool is_gpu);

}  // namespace life
