#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace life {

struct Grid {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> cells;

    Grid() = default;
    Grid(int w, int h, uint8_t init_val = 0)
        : width(w), height(h), cells(static_cast<std::size_t>(w) * h, init_val) {}

    std::size_t size() const { return cells.size(); }
};

Grid load_grid_file(const std::string& path);
void save_grid_file(const std::string& path, const Grid& grid);
Grid generate_random_grid(int width, int height, uint64_t seed, double alive_prob = 0.3);
bool grids_equal(const Grid& a, const Grid& b);
std::size_t count_alive(const Grid& g);

}  // namespace life
