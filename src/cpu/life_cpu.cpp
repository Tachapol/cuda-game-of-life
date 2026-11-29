#include "cpu/life_cpu.hpp"

#include <utility>

namespace life {

void step_cpu(const Grid& curr, Grid& next) {
    const int w = curr.width;
    const int h = curr.height;
    const uint8_t* src = curr.cells.data();
    uint8_t* dst = next.cells.data();

    for (int y = 0; y < h; ++y) {
        const int y_up = (y == 0) ? (h - 1) : (y - 1);
        const int y_dn = (y + 1 == h) ? 0 : (y + 1);
        const int row_up = y_up * w;
        const int row_mid = y * w;
        const int row_dn = y_dn * w;

        for (int x = 0; x < w; ++x) {
            const int x_lt = (x == 0) ? (w - 1) : (x - 1);
            const int x_rt = (x + 1 == w) ? 0 : (x + 1);

            const int neighbors =
                src[row_up + x_lt] + src[row_up + x] + src[row_up + x_rt] +
                src[row_mid + x_lt] +                  src[row_mid + x_rt] +
                src[row_dn + x_lt] + src[row_dn + x] + src[row_dn + x_rt];

            const uint8_t alive = src[row_mid + x];
            dst[row_mid + x] = (neighbors == 3 || (alive && neighbors == 2)) ? 1 : 0;
        }
    }
}

Grid run_cpu(const Grid& initial, int steps) {
    Grid curr = initial;
    Grid next(initial.width, initial.height, 0);
    for (int s = 0; s < steps; ++s) {
        step_cpu(curr, next);
        std::swap(curr.cells, next.cells);
    }
    return curr;
}

}  // namespace life
