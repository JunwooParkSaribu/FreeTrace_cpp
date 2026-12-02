#pragma once
// Noise of the image for the detection.
//
// The detection compares the fitted height of a spot with the noise of the image around it:
//
//     z = i_hat / (its standard error) = i_hat * sqrt(g_squared_sum) / noise_sd
//     L = (n / 2) * log(1 + z^2 / (n * DETECTION_SCALE))
//
// n is the number of pixels of the sliding window, i_hat the height of the Gaussian PSF that best matches the
// window, noise_sd the standard deviation of the noise of one pixel. A pixel is a candidate when L is above the
// detection threshold: with DETECTION_SCALE = 20, a threshold of 1.0 asks for z = 6.4, 0.5 for 4.5, 2.0 for 9.1.
//
// The noise is measured from the image itself (likelihood_noise, noise_map.cpp):
// 1. in blocks, from the differences between neighbouring pixels (a background that changes slowly drops out);
//    the pixels under the windows that the detection itself finds very bright are left out, unless such a window
//    is a single bright pixel (a jump of the noise);
// 2. one number c per frame says how much i_hat really scatters in the frame, compared with what the pixel noise
//    predicts; it is read from the quiet windows (those inside the frame, with noise, away from anything notable),
//    and every z is divided by it when it stands clearly above 1 (this protects against videos whose neighbouring
//    pixels are linked: smoothed, enlarged, compressed, drift-corrected). c is one number for the frame: a part of
//    a frame that scatters more than the rest is not protected;
// 3. a window that reaches into the padding around the frame takes the larger of the noise of the image and the
//    noise of the padding. Nothing else is special at the border: such a window goes through the same i_hat and
//    the same L as any other (where the background is not flat at the border, the padding makes a step there, and
//    false candidates can appear in the outermost pixels: a known limit).
// Same arithmetic, in the same order, as FreeTrace/module/noise_map.py of the Python version.
#include <vector>

namespace freetrace {

constexpr double DETECTION_SCALE = 20.0;      // detection threshold 1.0 <-> z = 6.4
constexpr int NOISE_BLOCK_MIN = 16;           // px: smallest side of a block
constexpr double NOISE_ROUNDING = 12.0;       // rounding to steps of size q adds a variance of q^2 / 12 to a pixel
constexpr double BRIGHT = 5.0;                // a window is "very bright" when its z is above BRIGHT x c
constexpr double SINGLE = 1.3;                // a single bright pixel: centre pixel - window mean > SINGLE x z x noise sd
constexpr double KEEP_SHARE = 0.25;           // a block that keeps less than this share of its differences takes its neighbour's noise
constexpr int ROUNDS = 2;                     // how many times "very bright" is looked for and the noise read again
constexpr bool REMOVE_SINGLE = true;          // a very bright window that is a single bright pixel is taken out before L is computed
constexpr double QUIET_SHARE = 0.158655253931457;   // share of a Gaussian that lies below -1 standard deviation
constexpr double QUIET_MIN = 4.0;             // c is read only when the quiet windows cover at least this many window areas
constexpr double QUIET_SD = 0.28;             // standard deviation of a reading of c: QUIET_SD / sqrt(window areas read) (independent noise, shift 1)
constexpr double QUIET_SD_ONE = 1.51;         // ... and never less than QUIET_SD_ONE / sqrt(windows read) (the 15.87 % point of independent values)
constexpr double AGREE = 4.0;                 // c is used when it stands above 1 by AGREE of its standard deviations
constexpr double NOTABLE = 4.0;               // the quiet windows are far from every window with z above NOTABLE x c

// Side of a block in pixels: larger than the sliding window (so that one spot cannot fill it), at least 16.
int noise_block_size(int window_size);

// L of every sliding window of every frame, in the order of the windows (rows 0, shift, 2 * shift, ...; inside a
// row, columns 0, shift, ...). Returns [nb_imgs * nb_crops].
//   i_raw, centre: [nb_imgs * nb_crops], from window_values (image_pad.h): the fitted height before negative values
//                  are set to 0, and the centre pixel minus the mean of the window;
//   g_bar:         [window_size * window_size], the Gaussian PSF minus its mean;
//   imgs:          [nb_imgs * rows * cols], the frames;
//   extended:      [nb_imgs * (rows + extend) * (cols + extend)], the padded frames the windows were cut from;
//   remove_single: a very bright window that is a single bright pixel is taken out before L is computed (the height
//                  of that pixel above the rest of its window is subtracted from every window that contains it).
std::vector<float> likelihood_noise(const std::vector<float>& i_raw, const std::vector<float>& centre,
                                    const std::vector<float>& g_bar, const std::vector<float>& imgs,
                                    const std::vector<float>& extended, int nb_imgs, int rows, int cols, int extend,
                                    int window_size, int shift, int nb_crops, bool remove_single);

}  // namespace freetrace
