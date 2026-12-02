// Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:40
#include "gpu_module.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <new>
#include <vector>

namespace freetrace {
namespace gpu {

// Memory of the card taken by one function. It is given back when the function ends, also when it ends with an
// error. When the card cannot give the memory, std::bad_alloc is thrown: the caller then works on fewer frames at
// once, or on the CPU.
namespace {
struct DeviceMemory {
    std::vector<void*> blocks;
    template <typename T>
    void take(T** pointer, size_t bytes) {
        void* p = nullptr;
        *pointer = nullptr;
        if (cudaMalloc(&p, bytes > 0 ? bytes : 1) != cudaSuccess) {
            cudaGetLastError();          // the error is handled here: do not leave it for the next call
            throw std::bad_alloc();
        }
        blocks.push_back(p);
        *pointer = static_cast<T*>(p);
    }
    ~DeviceMemory() {
        for (void* p : blocks) cudaFree(p);
    }
};

// A call of the CUDA library that fails must not go unnoticed: the buffers of the computer would keep their zeros,
// and the step would be accepted with no localization in it.
void check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    cudaGetLastError();              // the error is handled here: do not leave it for the next call
    if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
    throw CardError(std::string(what) + ": " + cudaGetErrorString(status));
}
const char* const TO_CARD = "copy to the graphics card";
const char* const FROM_CARD = "copy from the graphics card";
const char* const LAUNCH = "start of a computation on the graphics card";
} // namespace

__global__ void warm_up_kernel(float* value) {
    value[0] = 1.0f;
}

void warm_up() {
    // One small block and one small computation: the CUDA context is created and the code of this module is sent
    // to the card. Nothing is reported from here; a card that does not work shows in the first real call.
    float* d_value = nullptr;
    if (cudaMalloc(&d_value, sizeof(float)) == cudaSuccess) {
        warm_up_kernel<<<1, 1>>>(d_value);
        cudaDeviceSynchronize();
        cudaFree(d_value);
    }
    cudaGetLastError();
}

// ============================================================
// GPU availability check
// ============================================================

bool is_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    return (err == cudaSuccess && device_count > 0);
}

int get_gpu_mem_size() {
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    return static_cast<int>(free_mem / (1000ULL * 1000ULL * 1000ULL));
}

size_t get_gpu_free_mem_bytes() { // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    return free_mem;
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

// ============================================================
// Likelihood CUDA kernel
// ============================================================
// Each thread handles one (img, crop) pair.
// Computes: min over window, dot product with g_bar, then log-likelihood.

__global__ void likelihood_kernel( // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    const float* __restrict__ crop_imgs,   // [nb_imgs * nb_crops * sw]
    const float* __restrict__ g_bar,       // [sw]
    float g_squared_sum,
    const float* __restrict__ bg_squared_sums, // [nb_imgs]
    const float* __restrict__ bg_means,        // [nb_imgs]
    float* __restrict__ L,                     // [nb_imgs * nb_crops]
    int nb_imgs, int nb_crops, int surface_window
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nb_imgs * nb_crops;
    if (idx >= total) return;

    int n = idx / nb_crops;
    int c = idx % nb_crops;

    // Use double precision internally to match CPU arithmetic
    double bg_mean = (double)bg_means[n];
    double g_sq = (double)g_squared_sum;
    double denom = (double)bg_squared_sums[n] - surface_window * bg_mean;
    if (fabs(denom) < 1e-12) denom = 1e-12;

    int base = (n * nb_crops + c) * surface_window;

    // Compute min(crop - bg_mean)
    double i_local_min = 1e30;
    for (int p = 0; p < surface_window; ++p) {
        double v = (double)crop_imgs[base + p] - bg_mean;
        i_local_min = fmin(i_local_min, v);
    }
    double shift_val = fmax(0.0, i_local_min);

    // Dot product: sum((crop - bg_mean - shift) * g_bar)
    double dot_val = 0.0;
    for (int p = 0; p < surface_window; ++p) {
        double v = (double)crop_imgs[base + p] - bg_mean - shift_val;
        dot_val += v * (double)g_bar[p];
    }

    double i_hat_proj = dot_val / g_sq;
    i_hat_proj = fmax(0.0, i_hat_proj);

    // L = (N/2) * log(1 - i_hat^2 * g_sq / denom)
    double ratio = i_hat_proj * i_hat_proj * g_sq / denom;
    if (ratio >= 1.0) ratio = 1.0 - 1e-7;
    L[n * nb_crops + c] = (float)((surface_window / 2.0) * log(1.0 - ratio));
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

std::vector<float> likelihood_gpu(
    const std::vector<float>& crop_imgs,
    const std::vector<float>& gauss_grid_data,
    float g_mean,
    const std::vector<float>& bg_squared_sums,
    const std::vector<float>& bg_means,
    int nb_imgs, int nb_crops,
    int surface_window
) {
    // Compute g_bar on CPU
    std::vector<float> g_bar(surface_window);
    for (int i = 0; i < surface_window; ++i)
        g_bar[i] = gauss_grid_data[i] - g_mean;
    float g_squared_sum = 0.0f;
    for (int i = 0; i < surface_window; ++i)
        g_squared_sum += g_bar[i] * g_bar[i];

    int total = nb_imgs * nb_crops;

    // Allocate device memory
    float *d_crop, *d_gbar, *d_bgsq, *d_bgm, *d_L;
    size_t crop_size = (size_t)nb_imgs * nb_crops * surface_window * sizeof(float);
    size_t gbar_size = surface_window * sizeof(float);
    size_t img_size = nb_imgs * sizeof(float);
    size_t out_size = total * sizeof(float);

    DeviceMemory card;
    card.take(&d_crop, crop_size);
    card.take(&d_gbar, gbar_size);
    card.take(&d_bgsq, img_size);
    card.take(&d_bgm, img_size);
    card.take(&d_L, out_size);

    // Copy to device
    check(cudaMemcpy(d_crop, crop_imgs.data(), crop_size, cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_gbar, g_bar.data(), gbar_size, cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_bgsq, bg_squared_sums.data(), img_size, cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_bgm, bg_means.data(), img_size, cudaMemcpyHostToDevice), TO_CARD);

    // Launch kernel
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    likelihood_kernel<<<grid_size, block_size>>>(
        d_crop, d_gbar, g_squared_sum, d_bgsq, d_bgm, d_L,
        nb_imgs, nb_crops, surface_window
    );

    check(cudaGetLastError(), LAUNCH);

    // Copy result back
    std::vector<float> L(total);
    check(cudaMemcpy(L.data(), d_L, out_size, cudaMemcpyDeviceToHost), FROM_CARD);

    return L;                                // the memory of the card is given back by `card`
}

// ============================================================
// Values of the sliding windows for the likelihood with the noise of the image (see noise_map.h)
// ============================================================
// Each thread handles one (img, crop) pair: the window minus its mean, its dot product with g_bar divided by
// g_squared_sum, and its centre pixel minus the mean.

__global__ void window_values_kernel(
    const float* __restrict__ crop_imgs,   // [nb_imgs * nb_crops * sw]
    const float* __restrict__ g_bar,       // [sw]
    double g_squared_sum,
    float* __restrict__ i_raw,             // [nb_imgs * nb_crops]
    float* __restrict__ centre,            // [nb_imgs * nb_crops]
    int total, int surface_window
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    size_t base = (size_t)idx * surface_window;
    double mean = 0.0;
    for (int p = 0; p < surface_window; ++p)
        mean += (double)crop_imgs[base + p];
    mean /= surface_window;

    double dot_val = 0.0;
    for (int p = 0; p < surface_window; ++p)
        dot_val += ((double)crop_imgs[base + p] - mean) * (double)g_bar[p];

    i_raw[idx] = (float)(dot_val / g_squared_sum);
    centre[idx] = (float)((double)crop_imgs[base + surface_window / 2] - mean);
}

void window_values_gpu(
    const std::vector<float>& crop_imgs,
    const std::vector<float>& gauss_grid_data,
    float g_mean,
    int nb_imgs, int nb_crops,
    int surface_window,
    std::vector<float>& i_raw,
    std::vector<float>& centre
) {
    // g_bar and its sum of squares on the CPU (in double, as the CPU path)
    std::vector<float> g_bar(surface_window);
    for (int i = 0; i < surface_window; ++i)
        g_bar[i] = gauss_grid_data[i] - g_mean;
    double g_squared_sum = 0.0;
    for (int i = 0; i < surface_window; ++i)
        g_squared_sum += (double)g_bar[i] * (double)g_bar[i];

    int total = nb_imgs * nb_crops;

    float *d_crop, *d_gbar, *d_raw, *d_centre;
    size_t crop_size = (size_t)nb_imgs * nb_crops * surface_window * sizeof(float);
    size_t gbar_size = surface_window * sizeof(float);
    size_t out_size = (size_t)total * sizeof(float);

    DeviceMemory card;
    card.take(&d_crop, crop_size);
    card.take(&d_gbar, gbar_size);
    card.take(&d_raw, out_size);
    card.take(&d_centre, out_size);

    check(cudaMemcpy(d_crop, crop_imgs.data(), crop_size, cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_gbar, g_bar.data(), gbar_size, cudaMemcpyHostToDevice), TO_CARD);

    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    window_values_kernel<<<grid_size, block_size>>>(
        d_crop, d_gbar, g_squared_sum, d_raw, d_centre, total, surface_window
    );
    check(cudaGetLastError(), LAUNCH);

    i_raw.resize(total);
    centre.resize(total);
    check(cudaMemcpy(i_raw.data(), d_raw, out_size, cudaMemcpyDeviceToHost), FROM_CARD);
    check(cudaMemcpy(centre.data(), d_centre, out_size, cudaMemcpyDeviceToHost), FROM_CARD);
}

// ============================================================
// Image cropping CUDA kernel
// ============================================================
// Each thread handles one (img, crop_index, pixel) triplet.

__global__ void image_cropping_kernel(
    const float* __restrict__ extended_imgs, // [nb_imgs * row_size * col_size]
    float* __restrict__ cropped,             // [nb_imgs * nb_crops * patch_size]
    const int* __restrict__ row_indices,     // [n_rows]
    const int* __restrict__ col_indices,     // [n_cols]
    int nb_imgs, int row_size, int col_size,
    int n_rows, int n_cols,
    int window_size0, int window_size1,
    int patch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nb_crops = n_rows * n_cols;
    int total = nb_imgs * nb_crops * patch_size;
    if (idx >= total) return;

    int n = idx / (nb_crops * patch_size);
    int remainder = idx % (nb_crops * patch_size);
    int crop_idx = remainder / patch_size;
    int pixel_idx = remainder % patch_size;

    int ri_idx = crop_idx / n_cols;
    int ci_idx = crop_idx % n_cols;
    int r = row_indices[ri_idx];
    int c = col_indices[ci_idx];

    int pi = pixel_idx / window_size0;  // row within patch
    int pj = pixel_idx % window_size0;  // col within patch

    int src = n * row_size * col_size + (r + pi) * col_size + (c + pj);
    cropped[idx] = extended_imgs[src];
}

std::vector<float> image_cropping_gpu(
    const std::vector<float>& extended_imgs,
    int nb_imgs, int row_size, int col_size,
    int extend, int window_size0, int window_size1, int shift,
    int& out_nb_crops
) {
    int start_row = extend / 2 - (window_size1 - 1) / 2;
    int end_row = row_size - window_size1 - start_row + 1;
    int start_col = extend / 2 - (window_size0 - 1) / 2;
    int end_col = col_size - window_size0 - start_col + 1;

    std::vector<int> row_indices, col_indices;
    for (int r = start_row; r < end_row; r += shift) row_indices.push_back(r);
    for (int c = start_col; c < end_col; c += shift) col_indices.push_back(c);

    int n_rows = row_indices.size();
    int n_cols = col_indices.size();
    int nb_crops = n_rows * n_cols;
    out_nb_crops = nb_crops;
    int patch_size = window_size0 * window_size1;
    int total = nb_imgs * nb_crops * patch_size;

    // Allocate device memory
    float *d_ext, *d_cropped;
    int *d_rows, *d_cols;
    size_t ext_size = (size_t)nb_imgs * row_size * col_size * sizeof(float);
    size_t crop_size = (size_t)total * sizeof(float);

    DeviceMemory card;
    card.take(&d_ext, ext_size);
    card.take(&d_cropped, crop_size);
    card.take(&d_rows, n_rows * sizeof(int));
    card.take(&d_cols, n_cols * sizeof(int));

    check(cudaMemcpy(d_ext, extended_imgs.data(), ext_size, cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_rows, row_indices.data(), n_rows * sizeof(int), cudaMemcpyHostToDevice), TO_CARD);
    check(cudaMemcpy(d_cols, col_indices.data(), n_cols * sizeof(int), cudaMemcpyHostToDevice), TO_CARD);

    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    image_cropping_kernel<<<grid_size, block_size>>>(
        d_ext, d_cropped, d_rows, d_cols,
        nb_imgs, row_size, col_size,
        n_rows, n_cols,
        window_size0, window_size1, patch_size
    );

    check(cudaGetLastError(), LAUNCH);

    std::vector<float> cropped(total);
    check(cudaMemcpy(cropped.data(), d_cropped, crop_size, cudaMemcpyDeviceToHost), FROM_CARD);

    return cropped;
}

// ============================================================ // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
// Background estimation CUDA kernel
// ============================================================
// One block per frame. Each block:
//   1. Finds per-frame max, normalizes, quantizes to int bins 0-100
//   2. Iterates 3x: histogram → mode → std → update mask
//   3. Outputs final bg_mean and bg_std
// Shared memory: float reduce[BLOCK_SIZE] + int hist[101]

__global__ void background_kernel( // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
    const float* __restrict__ imgs,     // [nb_imgs * pixel_count]
    float* __restrict__ out_means,      // [nb_imgs]
    float* __restrict__ out_stds,       // [nb_imgs]
    int nb_imgs, int pixel_count
) {
    int frame = blockIdx.x;
    if (frame >= nb_imgs) return;

    extern __shared__ char smem[];
    // Use double for reductions to match CPU float64 precision
    double* s_reduce = (double*)smem;
    int* s_hist = (int*)(s_reduce + blockDim.x);

    const float* fdata = imgs + frame * pixel_count;
    int tid = threadIdx.x;
    int BS = blockDim.x;

    // --- Step 1: per-frame max (parallel reduction) ---
    double tmax = 0.0;
    for (int i = tid; i < pixel_count; i += BS)
        tmax = fmax(tmax, (double)fdata[i]);
    s_reduce[tid] = tmax;
    __syncthreads();
    for (int s = BS / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmax(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    double fmax_val = s_reduce[0];
    if (fmax_val <= 0.0) fmax_val = 1.0;
    __syncthreads();

    // --- 3 iterations: histogram → mode → std → mask ---
    double lo = -1e30, hi = 1e30;
    double mode_val = 0.0;

    for (int iter = 0; iter < 3; iter++) {
        // Clear histogram
        for (int i = tid; i < 101; i += BS) s_hist[i] = 0;
        __syncthreads();

        // Build histogram + find max_ival among masked pixels // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
        // Match Python: quantize in float32 to replicate (imgs * 100).astype(np.uint8)
        int t_max_ival = 0;
        for (int i = tid; i < pixel_count; i += BS) {
            float normed_f = fdata[i] / (float)fmax_val;
            int ival = (int)((unsigned char)(normed_f * 100.0f));
            double val = ival / 100.0;
            if (val > lo && val < hi) {
                // np.histogram bin assignment: correct for np.arange float64 edge
                int b = ival;
                if (b > 0 && val < b * 0.01)
                    b--;
                atomicAdd(&s_hist[b], 1);
                t_max_ival = max(t_max_ival, b);
            }
        }

        // Reduce max_ival (now max_bin after edge correction)
        s_reduce[tid] = (double)t_max_ival;
        __syncthreads();
        for (int s = BS / 2; s > 0; s >>= 1) {
            if (tid < s) s_reduce[tid] = fmax(s_reduce[tid], s_reduce[tid + s]);
            __syncthreads();
        }
        int max_bin = (int)(s_reduce[0] + 0.5);
        __syncthreads();

        // np.histogram: nb_bins = max_ival (not max_ival+1), last bin closed
        // Any values in bins >= nb_bins get clamped into nb_bins-1
        // Since we already applied edge correction, just use max_bin as nb_bins
        int nb_bins = max(1, max_bin);

        // Clamp overflow bins into last bin (np.histogram last-bin-closed rule)
        if (tid == 0) {
            for (int b = nb_bins; b <= 100; b++) {
                if (s_hist[b] > 0) {
                    s_hist[nb_bins - 1] += s_hist[b];
                    s_hist[b] = 0;
                }
            }
        }
        __syncthreads();

        // Find mode (thread 0)
        if (tid == 0) {
            int mode_bin = 0, mode_count = 0;
            for (int b = 0; b < nb_bins; b++) {
                if (s_hist[b] > mode_count) {
                    mode_count = s_hist[b];
                    mode_bin = b;
                }
            }
            s_reduce[0] = mode_bin * 0.01 + 0.005;
        }
        __syncthreads();
        mode_val = s_reduce[0];
        __syncthreads();

        // Compute std: per-frame std from masked values (every iteration) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
        double mask_std = 0.0;
        {
            double tsum = 0.0, tsum2 = 0.0, tcount = 0.0;
            for (int i = tid; i < pixel_count; i += BS) {
                float normed_f = fdata[i] / (float)fmax_val;
                int ival = (int)((unsigned char)(normed_f * 100.0f));
                double val = ival / 100.0;
                if (val > lo && val < hi) {
                    tsum += val;
                    tsum2 += val * val;
                    tcount += 1.0;
                }
            }
            s_reduce[tid] = tsum;
            __syncthreads();
            for (int s = BS / 2; s > 0; s >>= 1) {
                if (tid < s) s_reduce[tid] += s_reduce[tid + s];
                __syncthreads();
            }
            double total_sum = s_reduce[0];
            __syncthreads();
            s_reduce[tid] = tsum2;
            __syncthreads();
            for (int s = BS / 2; s > 0; s >>= 1) {
                if (tid < s) s_reduce[tid] += s_reduce[tid + s];
                __syncthreads();
            }
            double total_sum2 = s_reduce[0];
            __syncthreads();
            s_reduce[tid] = tcount;
            __syncthreads();
            for (int s = BS / 2; s > 0; s >>= 1) {
                if (tid < s) s_reduce[tid] += s_reduce[tid + s];
                __syncthreads();
            }
            double total_count = s_reduce[0];
            __syncthreads();
            if (total_count > 0.5) {
                double mean_tmp = total_sum / total_count;
                mask_std = sqrt(fmax(0.0, total_sum2 / total_count - mean_tmp * mean_tmp));
            }
        } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

        lo = mode_val - 3.0 * mask_std;
        hi = mode_val + 3.0 * mask_std; // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    }

    // --- Final: compute mean/std from final mask --- // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    double tsum = 0.0, tsum2 = 0.0, tcount = 0.0;
    for (int i = tid; i < pixel_count; i += BS) {
        float normed_f = fdata[i] / (float)fmax_val;
        int ival = (int)((unsigned char)(normed_f * 100.0f));
        double val = ival / 100.0;
        if (val > lo && val < hi) {
            tsum += val;
            tsum2 += val * val;
            tcount += 1.0;
        }
    }

    s_reduce[tid] = tsum;
    __syncthreads();
    for (int s = BS / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    double final_sum = s_reduce[0];
    __syncthreads();

    s_reduce[tid] = tsum2;
    __syncthreads();
    for (int s = BS / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    double final_sum2 = s_reduce[0];
    __syncthreads();

    s_reduce[tid] = tcount;
    __syncthreads();
    for (int s = BS / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    double final_count = s_reduce[0];

    if (tid == 0) {
        if (final_count > 0.5) {
            double mean_d = final_sum / final_count;
            out_means[frame] = (float)mean_d;
            out_stds[frame] = (float)sqrt(fmax(0.0, final_sum2 / final_count - mean_d * mean_d));
        } else {
            out_means[frame] = 0.0f;
            out_stds[frame] = 0.0f;
        }
    }
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

void compute_background_gpu(
    const std::vector<float>& imgs,
    int nb_imgs, int rows, int cols,
    float* out_means, float* out_stds
) {
    int pixel_count = rows * cols;

    // Allocate device memory
    float *d_imgs, *d_means, *d_stds;
    size_t imgs_size = (size_t)nb_imgs * pixel_count * sizeof(float);
    DeviceMemory card;
    card.take(&d_imgs, imgs_size);
    card.take(&d_means, nb_imgs * sizeof(float));
    card.take(&d_stds, nb_imgs * sizeof(float));

    check(cudaMemcpy(d_imgs, imgs.data(), imgs_size, cudaMemcpyHostToDevice), TO_CARD);

    int block_size = 256; // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
    size_t smem_size = block_size * sizeof(double) + 101 * sizeof(int);
    background_kernel<<<nb_imgs, block_size, smem_size>>>(
        d_imgs, d_means, d_stds, nb_imgs, pixel_count
    ); // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

    check(cudaGetLastError(), LAUNCH);

    check(cudaMemcpy(out_means, d_means, nb_imgs * sizeof(float), cudaMemcpyDeviceToHost), FROM_CARD);
    check(cudaMemcpy(out_stds, d_stds, nb_imgs * sizeof(float), cudaMemcpyDeviceToHost), FROM_CARD);
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

} // namespace gpu
} // namespace freetrace // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:40
