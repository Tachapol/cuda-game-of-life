#include "cuda/life_kernels.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <sstream>
#include <stdexcept>
#include <utility>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::ostringstream oss__;                                                    \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #call   \
                  << "): " << cudaGetErrorString(err__);                                 \
            throw std::runtime_error(oss__.str());                                       \
        }                                                                                \
    } while (0)

namespace life {

namespace {

constexpr int TILE_DIM = 16;
constexpr int HALO_DIM = TILE_DIM + 2;
constexpr int SMEM_STRIDE = HALO_DIM + 2;  // 20-byte row stride for 4-byte bank alignment

__device__ __forceinline__ int fast_wrap_dev(int c, int n) {
    if (c < 0) {
        c += n;
        return (c >= 0) ? c : ((c % n) + n) % n;
    }
    if (c >= n) {
        c -= n;
        return (c < n) ? c : (c % n);
    }
    return c;
}

__global__ void life_naive_kernel(const uint8_t* __restrict__ curr,
                                  uint8_t* __restrict__ next,
                                  int width,
                                  int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int y_up = (y == 0) ? (height - 1) : (y - 1);
    const int y_dn = (y + 1 == height) ? 0 : (y + 1);
    const int x_lt = (x == 0) ? (width - 1) : (x - 1);
    const int x_rt = (x + 1 == width) ? 0 : (x + 1);

    const int row_up = y_up * width;
    const int row_mid = y * width;
    const int row_dn = y_dn * width;

    const int neighbors =
        curr[row_up + x_lt] + curr[row_up + x] + curr[row_up + x_rt] +
        curr[row_mid + x_lt] +                   curr[row_mid + x_rt] +
        curr[row_dn + x_lt] + curr[row_dn + x] + curr[row_dn + x_rt];

    const uint8_t alive = curr[row_mid + x];
    next[row_mid + x] = (neighbors == 3 || (alive && neighbors == 2)) ? 1 : 0;
}

__global__ void life_shared_kernel(const uint8_t* __restrict__ curr,
                                   uint8_t* __restrict__ next,
                                   int width,
                                   int height) {
    __shared__ uint8_t smem[HALO_DIM][SMEM_STRIDE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_DIM + tx;
    const int tile_x = blockIdx.x * TILE_DIM;
    const int tile_y = blockIdx.y * TILE_DIM;

    // 1. Coalesced load of the 16x16 interior tile
    const int gx_center = fast_wrap_dev(tile_x + tx, width);
    const int gy_center = fast_wrap_dev(tile_y + ty, height);
    smem[ty + 1][tx + 1] = curr[gy_center * width + gx_center];

    // 2. Coalesced load of top and bottom 16-cell halos (both inside warp 0)
    if (ty == 0) {
        const int gy_top = fast_wrap_dev(tile_y - 1, height);
        smem[0][tx + 1] = curr[gy_top * width + gx_center];
    } else if (ty == 1) {
        const int gy_bot = fast_wrap_dev(tile_y + TILE_DIM, height);
        smem[TILE_DIM + 1][tx + 1] = curr[gy_bot * width + gx_center];
    }

    // 3. Load left and right 18-cell halo columns (including all 4 corners)
    if (tid >= 32 && tid < 32 + HALO_DIM) {
        const int sy = tid - 32;
        const int gy_halo = fast_wrap_dev(tile_y + sy - 1, height);
        const int gx_left = fast_wrap_dev(tile_x - 1, width);
        smem[sy][0] = curr[gy_halo * width + gx_left];
    } else if (tid >= 64 && tid < 64 + HALO_DIM) {
        const int sy = tid - 64;
        const int gy_halo = fast_wrap_dev(tile_y + sy - 1, height);
        const int gx_right = fast_wrap_dev(tile_x + TILE_DIM, width);
        smem[sy][TILE_DIM + 1] = curr[gy_halo * width + gx_right];
    }

    // All threads in the block reach synchronization before any valid thread writes output
    __syncthreads();

    const int gx = tile_x + tx;
    const int gy = tile_y + ty;
    if (gx >= width || gy >= height) {
        return;
    }

    const int sx = tx + 1;
    const int sy = ty + 1;
    const int neighbors =
        smem[sy - 1][sx - 1] + smem[sy - 1][sx] + smem[sy - 1][sx + 1] +
        smem[sy][sx - 1]     +                    smem[sy][sx + 1] +
        smem[sy + 1][sx - 1] + smem[sy + 1][sx] + smem[sy + 1][sx + 1];

    const uint8_t alive = smem[sy][sx];
    next[gy * width + gx] = (neighbors == 3 || (alive && neighbors == 2)) ? 1 : 0;
}

}  // namespace

KernelKind parse_kernel_kind(const std::string& name) {
    if (name == "naive") {
        return KernelKind::Naive;
    }
    if (name == "shared") {
        return KernelKind::Shared;
    }
    throw std::runtime_error("Unknown kernel kind: " + name);
}

std::string kernel_kind_name(KernelKind kind) {
    return (kind == KernelKind::Naive) ? "naive" : "shared";
}

GpuWorkspace::GpuWorkspace(int w, int h) : width(w), height(h) {
    const std::size_t bytes = static_cast<std::size_t>(w) * h * sizeof(uint8_t);
    CUDA_CHECK(cudaMalloc(&d_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_next, bytes));
}

GpuWorkspace::~GpuWorkspace() {
    if (d_curr) {
        cudaFree(d_curr);
        d_curr = nullptr;
    }
    if (d_next) {
        cudaFree(d_next);
        d_next = nullptr;
    }
}

GpuRunTimings run_gpu_with_workspace(const Grid& initial,
                                     Grid& output,
                                     int steps,
                                     KernelKind kind,
                                     GpuWorkspace& ws) {
    if (initial.width != ws.width || initial.height != ws.height) {
        throw std::runtime_error("Grid dimensions do not match GpuWorkspace");
    }
    if (output.width != initial.width || output.height != initial.height) {
        output = Grid(initial.width, initial.height, 0);
    }

    const std::size_t bytes = initial.cells.size() * sizeof(uint8_t);
    const dim3 block(TILE_DIM, TILE_DIM);
    const dim3 grid((initial.width + TILE_DIM - 1) / TILE_DIM,
                    (initial.height + TILE_DIM - 1) / TILE_DIM);

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    uint8_t* d_curr = ws.d_curr;
    uint8_t* d_next = ws.d_next;

    const auto total_t0 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(d_curr, initial.cells.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int s = 0; s < steps; ++s) {
        if (kind == KernelKind::Naive) {
            life_naive_kernel<<<grid, block>>>(d_curr, d_next, initial.width, initial.height);
        } else {
            life_shared_kernel<<<grid, block>>>(d_curr, d_next, initial.width, initial.height);
        }
        CUDA_CHECK(cudaGetLastError());
        std::swap(d_curr, d_next);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    CUDA_CHECK(cudaMemcpy(output.cells.data(), d_curr, bytes, cudaMemcpyDeviceToHost));

    const auto total_t1 = std::chrono::steady_clock::now();

    float kernel_ms_f = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_f, ev_start, ev_stop));

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    GpuRunTimings timings;
    timings.kernel_ms = static_cast<double>(kernel_ms_f);
    timings.total_ms =
        std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();
    return timings;
}

Grid run_gpu(const Grid& initial, int steps, KernelKind kind, GpuRunTimings* timings) {
    GpuWorkspace ws(initial.width, initial.height);
    Grid output(initial.width, initial.height, 0);
    const GpuRunTimings t = run_gpu_with_workspace(initial, output, steps, kind, ws);
    if (timings) {
        *timings = t;
    }
    return output;
}

}  // namespace life
