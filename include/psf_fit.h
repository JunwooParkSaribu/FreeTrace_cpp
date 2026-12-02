#pragma once
// Sub-pixel fit of the detected spots.
//
// Each spot is fitted with an elliptical Gaussian on a flat background, by least squares on the raw pixel values
// of its window (with Gaussian noise of the same standard deviation in every pixel, this is the maximum-likelihood
// estimate):
//
//     model      I(x, y) = B + exp(a x^2 + b x + c y^2 + d y + e x y + f)
//                x = column, y = row, both 0 at the centre pixel of the window
//     minimise   S = sum over the pixels of the window of (I - model)^2
//     with       Levenberg-Marquardt, in double precision, one spot at a time
//
// Steps, per spot (window of m x m pixels, PSF width s given by the user):
//   0. The pixel values are rescaled to 0 .. 1 (darkest pixel 0, brightest 1), so that the iteration does not
//      depend on the units of the image. A, B and the noise are converted back at the end.
//   1. Start: a round Gaussian of width s at the centre pixel, standing on the darkest pixel and reaching the
//      brightest one.
//   2. Free fit of the 7 unknowns (a, b, c, d, e, f, B), at most MAX_PASSES passes.
//   3. The free fit is a credible spot unless
//        - a value is not a number, or all the pixels are equal
//        - it is not a peak (a >= 0, c >= 0 or e^2 >= 4 a c)
//        - it is too wide (x_var or y_var > 3 * m)
//        - its centre lies beyond the outermost pixel centres of the window
//        - it is a needle: narrower than a pixel along the short axis of the ellipse.
//      A credible fit that has merely used all its passes is kept.
//   4. A free fit that is not credible is replaced by a fit with the shape the user gave: a round Gaussian of
//      width s, of which only the centre, A and B are fitted. The spot is rejected only if that centre also lies
//      beyond the outermost pixel centres.
//   5. A fit whose amplitude A is below MIN_AMP times the pixel range of the window is rejected: the Gaussian
//      has vanished and its centre is not determined by the data.
//
// The Python version is FreeTrace/module/psf_fit.py; the two follow the same steps in the same order.

namespace freetrace {

// Result of the fit of one spot. For a rejected spot only `rejected`, and x = y = 0, mean something: its other
// values are what the failed fit left.
struct PsfFit {
    double x = 0.0, y = 0.0;            // centre, offset from the centre pixel (x = column, y = row); 0 when rejected
    double x_var = 0.0, y_var = 0.0;    // variances of the fitted Gaussian (pixels^2)
    double rho = 0.0;                   // its correlation coefficient
    double amp = 0.0;                   // amplitude A, in the units of the pixel values
    double bg = 0.0;                    // background B, in the units of the pixel values
    double noise_sd = 0.0;              // standard deviation of the noise: sqrt(S / (pixels - fitted unknowns))
    bool rejected = false;              // no credible spot was fitted
    bool given_shape = false;           // fitted with the round Gaussian of the given PSF width (step 4)
    int passes = 0;                     // passes of the iteration used
};

// windows:   n * m * m pixel values, row after row, the detection pixel at the centre of each window.
// m:         size of the window (odd, at least 3).
// psf_sigma: PSF width given by the user (1 standard deviation, in pixels).
// fits:      room for n results.
// model:     null, or room for n * m * m values: the fitted model B + exp(...) at every pixel of each window.
// Returns false, and fits nothing, if m is even, below 3 or above 1001, or if psf_sigma is not a number above 0.
bool fit_spots(const float* windows, int n, int m, double psf_sigma, PsfFit* fits, double* model);

}  // namespace freetrace
