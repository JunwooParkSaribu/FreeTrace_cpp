#pragma once // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:40

#include <vector>
#include <string>
#include <stdexcept>

namespace freetrace {
namespace gpu {

// Thrown by the functions below when the graphics card or its driver reports an error other than a lack of memory
// (a lack of memory on the card is thrown as std::bad_alloc). The caller can then do the same work on the CPU.
struct CardError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Returns true if a CUDA-capable GPU is available
bool is_available();

// Starts the runtime of the card (it is otherwise started by the first function that uses the card). The runtime
// takes memory of the computer too; started early, it has it before the video is read.
void warm_up();

// Returns free GPU memory in GB
int get_gpu_mem_size();

// Returns free GPU memory in bytes // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
size_t get_gpu_free_mem_bytes();

// GPU-accelerated likelihood computation
// crop_imgs: [nb_imgs * nb_crops * surface_window]
// gauss_grid_data: [surface_window] (flattened)
// bg_squared_sums: [nb_imgs]
// bg_means: [nb_imgs]
// Returns: [nb_imgs * nb_crops]
std::vector<float> likelihood_gpu(
    const std::vector<float>& crop_imgs,
    const std::vector<float>& gauss_grid_data,
    float g_mean,
    const std::vector<float>& bg_squared_sums,
    const std::vector<float>& bg_means,
    int nb_imgs, int nb_crops,
    int surface_window
);

// For every sliding window: i_raw (the height of the Gaussian PSF that best matches the window; it may be negative)
// and centre (the centre pixel minus the mean of the window), both [nb_imgs * nb_crops]. See window_values() in
// image_pad.h.
void window_values_gpu(
    const std::vector<float>& crop_imgs,
    const std::vector<float>& gauss_grid_data,
    float g_mean,
    int nb_imgs, int nb_crops,
    int surface_window,
    std::vector<float>& i_raw,
    std::vector<float>& centre
);

// GPU-accelerated image cropping
// extended_imgs: [nb_imgs * row_size * col_size]
// Returns: [nb_imgs * nb_crops * patch_size]
std::vector<float> image_cropping_gpu(
    const std::vector<float>& extended_imgs,
    int nb_imgs, int row_size, int col_size,
    int extend, int window_size0, int window_size1, int shift,
    int& out_nb_crops
);

// GPU-accelerated background estimation // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
// imgs: [nb_imgs * rows * cols] (already globally normalized)
// out_means, out_stds: [nb_imgs] output arrays (pre-allocated by caller)
void compute_background_gpu(
    const std::vector<float>& imgs,
    int nb_imgs, int rows, int cols,
    float* out_means, float* out_stds
); // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

} // namespace gpu
} // namespace freetrace // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:40
