#include "common/grid.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace life {

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

Grid load_grid_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open input grid file: " + path);
    }

    int width = 0;
    int height = 0;
    if (!(in >> width >> height) || width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid grid dimensions in file: " + path);
    }

    Grid grid(width, height, 0);
    std::string line;
    std::getline(in, line);  // consume remainder of header line

    for (int y = 0; y < height; ++y) {
        if (!std::getline(in, line)) {
            throw std::runtime_error("Unexpected EOF reading row " + std::to_string(y) +
                                     " from " + path);
        }
        int x = 0;
        for (char ch : line) {
            if (std::isspace(static_cast<unsigned char>(ch))) {
                continue;
            }
            if (ch != '0' && ch != '1') {
                throw std::runtime_error(std::string("Invalid cell character '") + ch +
                                         "' in " + path);
            }
            if (x >= width) {
                throw std::runtime_error("Row " + std::to_string(y) +
                                         " exceeds expected width in " + path);
            }
            grid.cells[static_cast<std::size_t>(y) * width + x] =
                static_cast<uint8_t>(ch - '0');
            ++x;
        }
        if (x != width) {
            throw std::runtime_error("Row " + std::to_string(y) +
                                     " has fewer cells than width in " + path);
        }
    }

    return grid;
}

void save_grid_file(const std::string& path, const Grid& grid) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output grid file: " + path);
    }

    out << grid.width << ' ' << grid.height << '\n';
    std::string row(static_cast<std::size_t>(grid.width), '0');
    for (int y = 0; y < grid.height; ++y) {
        const std::size_t offset = static_cast<std::size_t>(y) * grid.width;
        for (int x = 0; x < grid.width; ++x) {
            row[static_cast<std::size_t>(x)] = grid.cells[offset + x] ? '1' : '0';
        }
        out << row << '\n';
    }
}

Grid generate_random_grid(int width, int height, uint64_t seed, double alive_prob) {
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Grid dimensions must be positive");
    }
    Grid grid(width, height, 0);
    uint64_t state = seed;
    const double scale = 1.0 / static_cast<double>(1ULL << 53);
    for (std::size_t i = 0; i < grid.cells.size(); ++i) {
        const double u = static_cast<double>(splitmix64(state) >> 11) * scale;
        grid.cells[i] = (u < alive_prob) ? 1 : 0;
    }
    return grid;
}

bool grids_equal(const Grid& a, const Grid& b) {
    return a.width == b.width && a.height == b.height && a.cells == b.cells;
}

std::size_t count_alive(const Grid& g) {
    std::size_t total = 0;
    for (uint8_t c : g.cells) {
        total += (c != 0) ? 1 : 0;
    }
    return total;
}

}  // namespace life
