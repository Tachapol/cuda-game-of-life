#pragma once

#include "common/grid.hpp"

#include <cstdint>
#include <string>

namespace life {

enum class KernelKind {
    Naive,
    Shared
};

KernelKind parse_kernel_kind(const std::string& name);
std::string kernel_kind_name(KernelKind kind);

struct GpuRunTimings {
    double kernel_ms = 0.0;
    double total_ms = 0.0;
};

struct GpuWorkspace {
    uint8_t* d_curr = nullptr;
    uint8_t* d_next = nullptr;
    int width = 0;
    int height = 0;

    GpuWorkspace(int w, int h);
    ~GpuWorkspace();

    GpuWorkspace(const GpuWorkspace&) = delete;
    GpuWorkspace& operator=(const GpuWorkspace&) = delete;
};

// Runs `steps` generations on the GPU using preallocated device buffers.
// Measures kernel-only time via CUDA events and end-to-end time (H2D + kernels + D2H).
GpuRunTimings run_gpu_with_workspace(const Grid& initial,
                                     Grid& output,
                                     int steps,
                                     KernelKind kind,
                                     GpuWorkspace& ws);

Grid run_gpu(const Grid& initial, int steps, KernelKind kind, GpuRunTimings* timings = nullptr);

}  // namespace life
