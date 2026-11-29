#pragma once

#include "common/grid.hpp"

namespace life {

void step_cpu(const Grid& curr, Grid& next);
Grid run_cpu(const Grid& initial, int steps);

}  // namespace life
