// Compiled Multi-Threaded C++17 Fused Elementwise & Reduction Kernels.
// Uses std::thread row-parallelism (portable across macOS/Linux without OpenMP)
// to eliminate intermediate tensor allocations and extra DRAM round-trips.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

static inline unsigned int worker_threads(int64_t work_items, int64_t min_per_thread) {
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    int64_t max_t = std::max<int64_t>(1, work_items / std::max<int64_t>(1, min_per_thread));
    return static_cast<unsigned int>(std::min<int64_t>(hw, max_t));
}

extern "C" {

// Single-pass multi-threaded fused RMSNorm over rows of shape [rows, dim]:
//   y[r, j] = x[r, j] * rsqrt(mean(x[r, :]^2) + eps) * weight[j]
void fused_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int64_t rows,
    int64_t dim,
    float eps
) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    auto run_range = [=](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = x + r * dim;
            float* yr = out + r * dim;

            float sum_sq = 0.0f;
            for (int64_t j = 0; j < dim; ++j) {
                float v = xr[j];
                sum_sq += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_dim + eps);

            for (int64_t j = 0; j < dim; ++j) {
                yr[j] = xr[j] * inv_rms * weight[j];
            }
        }
    };

    const unsigned int n_threads = worker_threads(rows, 64);
    if (n_threads <= 1) {
        run_range(0, rows);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    const int64_t chunk = (rows + n_threads - 1) / n_threads;
    for (unsigned int t = 1; t < n_threads; ++t) {
        int64_t r0 = static_cast<int64_t>(t) * chunk;
        int64_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) {
            pool.emplace_back(run_range, r0, r1);
        }
    }
    run_range(0, std::min(rows, chunk));
    for (auto& th : pool) th.join();
}

// Single-pass multi-threaded fused SwiGLU activation:
//   out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
void fused_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t n
) {
    auto run_range = [=](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            float g = gate[i];
            float silu = g / (1.0f + std::exp(-g));
            out[i] = silu * up[i];
        }
    };

    const unsigned int n_threads = worker_threads(n, 65536);
    if (n_threads <= 1) {
        run_range(0, n);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    const int64_t chunk = (n + n_threads - 1) / n_threads;
    for (unsigned int t = 1; t < n_threads; ++t) {
        int64_t i0 = static_cast<int64_t>(t) * chunk;
        int64_t i1 = std::min(n, i0 + chunk);
        if (i0 < i1) {
            pool.emplace_back(run_range, i0, i1);
        }
    }
    run_range(0, std::min(n, chunk));
    for (auto& th : pool) th.join();
}

}  // extern "C"
