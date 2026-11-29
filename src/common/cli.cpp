#include "common/cli.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace life {

namespace {

std::vector<int> parse_sizes_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        int val = std::stoi(item);
        if (val <= 0) {
            throw std::runtime_error("Grid size must be positive: " + item);
        }
        out.push_back(val);
    }
    if (out.empty()) {
        throw std::runtime_error("No valid sizes provided in: " + s);
    }
    return out;
}

std::string require_value(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for argument: " + flag);
    }
    return argv[++i];
}

}  // namespace

void print_usage(const char* prog_name, bool is_gpu) {
    std::cout << "Usage:\n"
              << "  File mode:\n"
              << "    " << prog_name << " --input <file> --steps <N> --output <file>";
    if (is_gpu) {
        std::cout << " [--kernel naive|shared]";
    }
    std::cout << "\n\n"
              << "  Benchmark mode:\n"
              << "    " << prog_name
              << " --benchmark [--size N | --sizes N1,N2,...] [--steps 1000]"
              << " [--warmup 1] [--reps 5] [--seed 42] [--density 0.3]"
              << " [--csv path] [--append]";
    if (is_gpu) {
        std::cout << " [--kernel naive|shared]";
    }
    std::cout << "\n";
}

CliOptions parse_cli(int argc, char** argv, bool is_gpu) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opts.help = true;
            return opts;
        } else if (arg == "--input") {
            opts.input_path = require_value(i, argc, argv, arg);
        } else if (arg == "--output") {
            opts.output_path = require_value(i, argc, argv, arg);
        } else if (arg == "--steps") {
            opts.steps = std::stoi(require_value(i, argc, argv, arg));
        } else if (arg == "--kernel") {
            if (!is_gpu) {
                throw std::runtime_error("--kernel is only supported by life_gpu");
            }
            opts.kernel = require_value(i, argc, argv, arg);
            if (opts.kernel != "naive" && opts.kernel != "shared") {
                throw std::runtime_error("Invalid --kernel value (expected naive or shared): " +
                                         opts.kernel);
            }
        } else if (arg == "--benchmark") {
            opts.benchmark = true;
        } else if (arg == "--size") {
            int n = std::stoi(require_value(i, argc, argv, arg));
            if (n <= 0) {
                throw std::runtime_error("--size must be positive");
            }
            opts.sizes.push_back(n);
        } else if (arg == "--sizes") {
            auto parsed = parse_sizes_list(require_value(i, argc, argv, arg));
            opts.sizes.insert(opts.sizes.end(), parsed.begin(), parsed.end());
        } else if (arg == "--warmup") {
            opts.warmup = std::stoi(require_value(i, argc, argv, arg));
        } else if (arg == "--reps") {
            opts.reps = std::stoi(require_value(i, argc, argv, arg));
        } else if (arg == "--seed") {
            opts.seed = std::stoull(require_value(i, argc, argv, arg));
        } else if (arg == "--density") {
            opts.density = std::stod(require_value(i, argc, argv, arg));
        } else if (arg == "--csv") {
            opts.csv_path = require_value(i, argc, argv, arg);
        } else if (arg == "--append") {
            opts.append_csv = true;
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (opts.benchmark) {
        if (opts.sizes.empty()) {
            opts.sizes = {512, 1024, 2048, 4096, 8192};
        }
        if (opts.steps < 0) {
            opts.steps = 1000;
        }
        if (opts.warmup < 0 || opts.reps <= 0) {
            throw std::runtime_error("--warmup must be >= 0 and --reps must be > 0");
        }
    } else {
        if (opts.input_path.empty() || opts.output_path.empty()) {
            throw std::runtime_error(
                "File mode requires --input and --output (or pass --benchmark)");
        }
        if (opts.steps < 0) {
            opts.steps = 1;
        }
    }

    return opts;
}

}  // namespace life
