#pragma once // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
#include <vector>
#include <string>
#include <tuple>
#include <map>
#include <array>
#include "image_pad.h"
#include "regression.h"

namespace freetrace {

// Localized particle data per frame
struct LocalizationResult {
    // coords[frame] = vector of {x, y, z}
    std::vector<std::vector<std::array<float, 3>>> coords;
    // pdfs[frame] = vector of flattened pdf arrays
    std::vector<std::vector<std::vector<float>>> pdfs;
    // infos[frame] = vector of {x_var, y_var, rho, amp, bg, noise_sd} from the sub-pixel fit: variances,
    // correlation and amplitude A of the fitted Gaussian, background B under the spot and standard deviation of
    // the noise (A, B and the noise in the units of the normalised frame)
    std::vector<std::vector<std::array<float, 6>>> infos;
    // bg_stats[frame] = vector of {bg_median, bg_var, integrated_flux}
    // (raw ADU; bg_median = annulus median; bg_var = annulus variance ddof=0 mean-centred;
    //  integrated_flux = sum(raw window) - n_pixels * bg_median.
    //  Empty when not computed — CSV writer then outputs nan for these columns.)
    std::vector<std::vector<std::array<float, 3>>> bg_stats; // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
};

// Window size parameters
struct WinParams {
    int w, h; // width, height (always square in practice)
};

// Detection index: frame, row, col
struct DetIndex {
    int frame, row, col;
};

struct DetIndexWin : DetIndex {
    int win_size;
};

// Normalisation parameters captured by the image readers so that downstream code // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
// (e.g. compute_background_stats) can map back from normalised pixel space to raw ADU.
// After read_image, each pixel is normalised as norm = ((raw - s_min)/range) / fmax_post_global.
// Inverse for any spot in frame f: raw = norm * (frame_max_raw[f] - s_min) + s_min.
// median, mean, sum: raw = scale * norm + n*s_min     (where scale = frame_max_raw[f] - s_min)
// variance:           raw = scale^2 * norm
// integrated_flux:    raw = scale * norm
struct NormalizationParams {
    float s_min = 0.0f;                       // global pixel min in raw units
    // A raw value below 0 was met in the file, looked at in its own kind of number (a 64-bit value so small that it
    // becomes -0 in single precision still counts, as it does in the Python version).
    bool has_negative = false;
    std::vector<float> frame_max_raw;         // per-frame max in raw units, size nb_frames
};

// --- Image I/O --- // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
std::vector<float> read_tiff(const std::string& path, int& nb_frames, int& height, int& width,
                              NormalizationParams* params = nullptr);
std::vector<float> read_nd2(const std::string& path, int& nb_frames, int& height, int& width,
                             NormalizationParams* params = nullptr);
std::vector<float> read_image(const std::string& path, int& nb_frames, int& height, int& width,
                               NormalizationParams* params = nullptr);

// The number of frames and the frame size of a .tif/.tiff or .nd2 video, read from its header: no pixel is read
// into the memory (except in a build with the OpenCV reader, which decodes the pages to count them).
// False (and zeros) when the file cannot be read.
bool read_image_shape(const std::string& path, int& nb_frames, int& height, int& width);

// Does the video hold negative values (the mark of an interferometric video)? 1 = yes, 0 = no, -1 = not found out
// (not a TIFF file, or a file that cannot be read this way). The pixels are looked at frame by frame, without
// holding the video in the memory, and only up to the first negative value.
int video_negative_values(const std::string& path);
// frame_offset is added to the frame numbers written (used when only a frame range was localized).
// params: with it, intensity, amp, bg_fit and noise_sd are written in camera units (as bg_median is);
// without it they stay in the units of the normalised frame.
bool write_localization_csv(const std::string& output_path, const LocalizationResult& result,
                            int frame_offset = 0, const NormalizationParams* params = nullptr);

// --- Background estimation ---
struct BackgroundResult {
    std::map<int, std::vector<float>> bgs;  // key=win_size, value=flat bg array (nb_imgs * win_area)
    std::vector<float> thresholds;           // per-frame thresholds
};
BackgroundResult compute_background(
    const std::vector<float>& imgs, int nb_imgs, int rows, int cols,
    const std::vector<WinParams>& window_sizes, float alpha
);

// --- Gaussian PSF generation ---
Image2D gauss_psf(int win_w, int win_h, float radius);
// Same template for a PSF width given by the user: computed in double precision and then stored
// as float, as the Python version does, so that both give the same template for any width.
Image2D gauss_psf_from_sigma(int win_w, int win_h, double psf_sigma);

// --- Region max filter (single-window, forward pass) ---
std::vector<DetIndex> region_max_filter2(
    std::vector<float>& maps, int nb_imgs, int rows, int cols,
    const WinParams& window_size, const std::vector<float>& thresholds,
    int detect_range = 0
);

// --- Region max filter (multi-window, backward pass) --- // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// Returns per-frame list of [win_idx, row, col, hmap_val]
std::vector<DetIndexWin> region_max_filter_multi(
    std::vector<float>& maps,  // [nb_wins * nb_imgs * rows * cols]
    int nb_wins, int nb_imgs, int rows, int cols,
    const std::vector<WinParams>& window_sizes,
    const std::vector<float>& thresholds,  // [nb_imgs * nb_wins]
    int detect_range = 0
);

// --- Bivariate normal PDF evaluation ---
// Evaluates unnormalized 2D Gaussian PDF for each image
// Returns [nb_imgs * win_area]
std::vector<float> bi_variate_normal_pdf(
    int nb_imgs, int win_w, int win_h,
    const std::vector<float>& x_var, const std::vector<float>& y_var,
    const std::vector<float>& rho, const std::vector<float>& amp
);

// --- Image regression (sub-pixel fit of the detected spots) ---
struct RegressionResult {
    std::vector<std::vector<float>> pdfs;  // [nb_imgs][win_area]: the fitted model at every pixel of the window
    std::vector<float> xs, ys;             // sub-pixel shifts
    std::vector<float> x_vars, y_vars;     // -100 for a spot without a credible fit
    std::vector<float> amps, rhos;
    std::vector<float> bgs_fit, noise_sds; // background B under the spot, standard deviation of the noise
};
// Sub-pixel fit of the detected spots (psf_fit.h): an elliptical Gaussian on a flat background, fitted by least
// squares to the pixel values of the window of each spot.
// psf_sigma: PSF width given by the user; 0 = the width that goes with the window, (win_w / 2) / 2.
// bgs, p0 and repeat belonged to the fit used up to version 1.6.3; they are ignored.
RegressionResult image_regression(
    std::vector<float>& imgs,   // [nb_imgs * win_area]
    const std::vector<float>& bgs, // [nb_imgs * win_area]
    int nb_imgs, int win_w, int win_h,
    const float* p0, int repeat = 5,
    double psf_sigma = 0.0
);

// --- Local background statistics per spot --- // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
// Compute per-spot {bg_median, bg_var, integrated_flux} (in raw ADU) and store in result.bg_stats.
//   bg_median = median of annulus pixels in the residual frame (raw - sum_of_PSFs)
//   bg_var    = population variance (ddof=0, centred at mean) of the same annulus pixels
//   integrated_flux = sum(raw window) - n_pixels * bg_median (no capture-fraction correction)
// Annulus: 13x13 patch around (round(x),round(y)) excluding central disk r<=R_SIGNAL=3.
// Sets {nan,nan,nan} when annulus has <10 valid pixels or fit is invalid (x_var<=0).
//
// imgs is the *normalised* buffer returned by read_image (norm = (raw-s_min)/range/fmax_post).
// PSF subtraction is done in normalised space (amp from infos is also in normalised space),
// then per-spot stats are de-normalised to raw ADU via params (s_min, frame_max_raw[f]).
// Pure additive: existing fields (coords, pdfs, infos) are untouched.
void compute_background_stats(
    LocalizationResult& result,
    const std::vector<float>& imgs,  // [nb_imgs * rows * cols] in NORMALISED space
    int nb_imgs, int rows, int cols,
    const NormalizationParams& params
);

// --- Subtract PDF (deflation) ---
// DEPRECATED: deflation.
// Deflation (subtracting the fitted spots from the images, then detecting again) is deprecated. Keep
// deflation_loop_backward = 0 (the default). Its code is kept as it is and is neither maintained nor tested:
// subtract_pdf(), the backward pass of localize() and the deflation_loop_backward argument. Do not modify, extend,
// optimise or test this code, and do not take it into account when the localization is changed.
void subtract_pdf(
    std::vector<float>& ext_imgs,
    int nb_imgs, int ext_rows, int ext_cols,
    const std::vector<std::vector<float>>& pdfs,
    const std::vector<std::array<int, 3>>& indices, // [n, r, c]
    int win_w, int win_h,
    const std::vector<float>& bg_means,
    int extend
);

// --- PSF width -> sliding window ---
// The user gives the PSF width (1 standard deviation, in pixels); the sliding window is set from it
// so that it contains the PSF: 2 * ceil(PSF_WINDOW_SIGMAS * psf_sigma) + 1 pixels (at least 5).
constexpr int PSF_WINDOW_SIGMAS = 3;
constexpr double DEFAULT_PSF_SIGMA = 1.0;
constexpr double MAX_PSF_SIGMA = 1000.0;   // largest PSF width accepted, in pixels
int window_from_psf_sigma(double psf_sigma);

// --- Core localization function (forward + backward) ---
// psf_sigma > 0: the template has this width; psf_sigma = 0: its width follows window_size as before.
LocalizationResult localize(
    const std::vector<float>& imgs, int nb_imgs, int rows, int cols,
    int window_size, float threshold_alpha, int shift = 1,
    int deflation_loop_backward = 0,  // DEPRECATED (deflation): keep 0. See the note above subtract_pdf().
    NumpyRNG* external_rng = nullptr,
    double psf_sigma = 0.0
);

// --- Top-level run function ---
// The user gives the PSF width psf_sigma (1 standard deviation, in pixels) and the sliding window is
// derived from it (window_from_psf_sigma). If only window_size is given (psf_sigma = 0), the PSF width
// follows the window, (window_size / 2) / 2, as in earlier versions. If neither is given
// (window_size = 0, psf_sigma = 0), psf_sigma = DEFAULT_PSF_SIGMA.
bool run(const std::string& input_video_path,
         const std::string& output_path,
         int window_size = 0,
         float threshold = 1.0f,
         int shift = 1,
         bool verbose = false,
         int batch_size = 0, // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
         // Optional frame range (GUI preview): the whole video is read and normalised as in a full run,
         // then only num_frames frames starting at first_frame (counted from 1) are localized.
         // num_frames = 0 means all frames. Output frame numbers are those of the full video.
         int first_frame = 1,
         int num_frames = 0,
         double psf_sigma = 0.0,
         // Set (when given) to true when the video was taken as an interferometric video: a video that holds
         // negative values. Its bright AND dark spots are localized (the detection and the fit run on the frames as
         // they are and on the frames with their sign flipped); a dark spot is written with a negative amplitude.
         bool* interferometric = nullptr);

// --- 2D density image generation ---
// Returns true when the picture was written (it is not when there is no localization, when its 99.5 % quantile is 0,
// or when the free RAM cannot hold it).
bool make_loc_depth_image(const std::string& output_path,
                          const LocalizationResult& result,
                          int multiplier = 4, int winsize = 7, int resolution = 2);

} // namespace freetrace
