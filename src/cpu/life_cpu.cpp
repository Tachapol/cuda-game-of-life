#include "cpu/life_cpu.hpp"

#include <utility>

namespace life {

namespace {

inline int wrap_coord(int c, int n) {
    int r = c % n;
    return r < 0 ? r + n : r;
}

}  // namespace

void step_cpu(const Grid& curr, Grid& next) {
    const int w = curr.width;
    const int h = curr.height;
    const uint8_t* src = curr.cells.data();
    uint8_t* dst = next.cells.data();

    for (int y = 0; y < h; ++y) {
        const int y_up = wrap_coord(y - 1, h);
        const int y_dn = wrap_coord(y + 1, h);
        const int row_up = y_up * w;
        const int row_mid = y * w;
        const int row_dn = y_dn * w;

        for (int x = 0; x < w; ++x) {
            const int x_lt = wrap_coord(x - 1, w);
            const int x_rt = wrap_coord(x + 1, w);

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
