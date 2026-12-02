// Sub-pixel fit of the detected spots: see psf_fit.h for the model and the steps.
#include "psf_fit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace freetrace {

namespace {

constexpr int MAX_PASSES = 50;              // passes of the iteration at most; a spot stops earlier once it has converged
constexpr double TOLERANCE = 1e-6;          // converged: a kept step lowers S by no more than TOLERANCE * S
constexpr double MIN_VAR = 1.0 / 12.0;      // variance of one pixel (a uniform square of side 1): no image of a spot is narrower
constexpr double MIN_AMP = 1e-6;            // smallest amplitude accepted, as a fraction of the pixel range of the window
constexpr int NU = 7;                       // unknowns: a, b, c, d, e, f and B
constexpr int NMONO = 15;                   // monomials x^i y^j with i + j <= 4
// Levenberg-Marquardt damping: divided by 10 after a kept step (not below DAMPING_MIN), multiplied by 10 after a
// refused one; a spot stops when it exceeds DAMPING_MAX.
constexpr double DAMPING_START = 1e-2, DAMPING_DOWN = 0.1, DAMPING_UP = 10.0, DAMPING_MIN = 1e-7, DAMPING_MAX = 1e10;
const double NaN = std::numeric_limits<double>::quiet_NaN();

// The exponent of the model is limited to -40 .. +40, as in the Python version. The limit is part of the
// iteration: when the amplitude of a fit goes to zero, the model becomes exactly flat at exp(-40) instead of
// following ever smaller values. Both ways of computing the model below keep to it (the row-wise one by limiting
// the values to exp(-40) .. exp(40), which is the same thing).
constexpr double EXPONENT_LIMIT = 40.0;
constexpr double EXP_FLOOR = 0x1.39792499b1a24p-58;       // exp(-40)
constexpr double EXP_CEIL = 0x1.a220d397972ebp+57;        // exp(+40)
constexpr double SAFE_EXPONENT = 650.0;     // exp(+-650) is far inside the range of a double

// x^i y^j of the six terms of the exponent: x^2, x, y^2, y, x y, 1
constexpr int TERM_POW[6][2] = {{2, 0}, {1, 0}, {0, 2}, {0, 1}, {1, 1}, {0, 0}};

// What depends on the size of the window only.
// The 7 x 7 system of a pass is built from sums over the pixels. The first six derivatives of the model are
// E * (x^2, x, y^2, y, x y, 1) with E = exp(...), so every product of two of them is E^2 times a monomial
// x^i y^j with i + j <= 4: 15 different sums instead of 36.
struct Grid {
    int m = 0, npix = 0;
    std::vector<double> phi;                // npix * 6: x^2, x, y^2, y, x y, 1
    std::vector<double> mono;               // npix * 15: the monomials
    int pick[6][6];                         // which monomial is the product of term k and term l

    explicit Grid(int size) : m(size), npix(size * size), phi(static_cast<std::size_t>(npix) * 6),
                              mono(static_cast<std::size_t>(npix) * NMONO) {
        int index[5][5];
        int count = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5 - i; ++j) index[i][j] = count++;
        for (int k = 0; k < 6; ++k)
            for (int l = 0; l < 6; ++l)
                pick[k][l] = index[TERM_POW[k][0] + TERM_POW[l][0]][TERM_POW[k][1] + TERM_POW[l][1]];
        const int h = m / 2;
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < m; ++col) {
                const double x = col - h, y = row - h;
                const int p = row * m + col;
                double* f = &phi[static_cast<std::size_t>(p) * 6];
                f[0] = x * x; f[1] = x; f[2] = y * y; f[3] = y; f[4] = x * y; f[5] = 1.0;
                const double xp[5] = {1.0, x, x * x, x * x * x, x * x * x * x};
                const double yp[5] = {1.0, y, y * y, y * y * y, y * y * y * y};
                for (int i = 0; i < 5; ++i)
                    for (int j = 0; j < 5 - i; ++j)
                        mono[static_cast<std::size_t>(p) * NMONO + index[i][j]] = xp[i] * yp[j];
            }
        }
    }
};

// Working arrays of one spot (allocated once per call of fit_spots).
struct Work {
    std::vector<double> y, e, r, e_trial, r_trial;
    explicit Work(int npix) : y(npix), e(npix), r(npix), e_trial(npix), r_trial(npix) {}
};

// Model exp(...) and residual y - B - exp(...) at theta; returns S = sum of the squared residuals.
//
// The exponent is a quadratic in x along a row, so the ratio of two neighbouring pixels of a row is
// exp(a (2 x + 1) + b + e y), and the ratio of two neighbouring ratios is the constant exp(2 a). A row therefore
// costs two exponentials (its first pixel and its first ratio) and two products per pixel, instead of one
// exponential per pixel. This is used only when no exponent involved can exceed SAFE_EXPONENT in size, so that
// no factor overflows or underflows; otherwise (wild trial values, or a NaN) every pixel gets its own
// exponential. Either way a value is limited to exp(-40) .. exp(40).
inline double model_cost(const Grid& g, const double* theta, const double* y, double* e, double* r) {
    const double a = theta[0], b = theta[1], c = theta[2], d = theta[3], ee = theta[4], f = theta[5], bg = theta[6];
    double cost = 0.0;
    const int m = g.m, h = m / 2;
    const double fa = std::fabs(a), fb = std::fabs(b), fe = std::fabs(ee);
    const double largest_exponent = (fa + std::fabs(c) + fe) * (h * h) + (fb + std::fabs(d)) * h + std::fabs(f);
    const double largest_ratio = fa * (2 * h + 1) + fb + fe * h;
    if (largest_exponent <= SAFE_EXPONENT && largest_ratio <= SAFE_EXPONENT) {
        const double step = std::exp(2.0 * a);
        const double x0 = -h;
        int p = 0;
        for (int row = 0; row < m; ++row) {
            const double yy = row - h;
            double v = std::exp(a * (x0 * x0) + b * x0 + c * (yy * yy) + d * yy + ee * (x0 * yy) + f);
            double ratio = std::exp(a * (2.0 * x0 + 1.0) + b + ee * yy);
            for (int col = 0; col < m; ++col, ++p) {
                const double limited = v < EXP_FLOOR ? EXP_FLOOR : (v > EXP_CEIL ? EXP_CEIL : v);
                const double res = (y[p] - bg) - limited;
                e[p] = limited;
                r[p] = res;
                cost += res * res;
                v *= ratio;
                ratio *= step;
            }
        }
        return cost;
    }
    const double* phi = g.phi.data();
    for (int p = 0; p < g.npix; ++p) {
        const double* ph = phi + static_cast<std::size_t>(p) * 6;
        double t = a * ph[0] + b * ph[1] + c * ph[2] + d * ph[3] + ee * ph[4] + f;
        t = t < -EXPONENT_LIMIT ? -EXPONENT_LIMIT : (t > EXPONENT_LIMIT ? EXPONENT_LIMIT : t);      // a NaN stays a NaN
        const double v = std::exp(t);
        const double res = (y[p] - bg) - v;
        e[p] = v;
        r[p] = res;
        cost += res * res;
    }
    return cost;
}

// The sums over the pixels that a pass needs: E^2 times the 15 monomials (m2), E times the six terms (edge),
// E r times the six terms (rhs[0..5]) and r (rhs[6]).
inline void pixel_sums(const Grid& g, const double* e, const double* r, double* m2, double* edge, double* rhs) {
    for (int k = 0; k < NMONO; ++k) m2[k] = 0.0;
    for (int k = 0; k < 6; ++k) edge[k] = rhs[k] = 0.0;
    double sum_r = 0.0;
    const double* phi = g.phi.data();
    const double* mono = g.mono.data();
    for (int p = 0; p < g.npix; ++p) {
        const double ev = e[p], rv = r[p];
        const double e2 = ev * ev, er = ev * rv;
        const double* mo = mono + static_cast<std::size_t>(p) * NMONO;
        const double* ph = phi + static_cast<std::size_t>(p) * 6;
        for (int k = 0; k < NMONO; ++k) m2[k] += e2 * mo[k];
        for (int k = 0; k < 6; ++k) { edge[k] += ev * ph[k]; rhs[k] += er * ph[k]; }
        sum_r += rv;
    }
    rhs[6] = sum_r;
}

// Solve A x = b (7 x 7) by Gaussian elimination with partial pivoting. A and b are overwritten.
// Returns false if a pivot is zero or not a number (the step is then not a number, and refused).
inline bool solve7(double A[NU][NU], double* b, double* x) {
    for (int k = 0; k < NU; ++k) {
        int piv = k;
        double best = std::fabs(A[k][k]);
        for (int i = k + 1; i < NU; ++i) {
            const double v = std::fabs(A[i][k]);
            if (v > best) { best = v; piv = i; }
        }
        if (!(best > 0.0) || !std::isfinite(best)) return false;
        if (piv != k) {
            for (int j = k; j < NU; ++j) std::swap(A[k][j], A[piv][j]);
            std::swap(b[k], b[piv]);
        }
        const double inv = 1.0 / A[k][k];
        for (int i = k + 1; i < NU; ++i) {
            const double factor = A[i][k] * inv;
            if (factor == 0.0) continue;
            for (int j = k + 1; j < NU; ++j) A[i][j] -= factor * A[k][j];
            b[i] -= factor * b[k];
        }
    }
    for (int i = NU - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < NU; ++j) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
    return true;
}

// The iteration. theta: start values in, result out. free[k] = 1 for an unknown that is fitted, 0 for one that
// stays at its start value. One pass = one 7 x 7 linear system and the value of S at the proposed step; the step
// is kept if S decreases. Returns S; the passes used and whether the spot stopped before the limit come back
// through the references.
double iterate(const Grid& g, Work& w, double* theta, const double* free, int& used, bool& stopped) {
    const int npix = g.npix;
    const double* y = w.y.data();
    double* e = w.e.data();
    double* r = w.r.data();
    double* e_trial = w.e_trial.data();
    double* r_trial = w.r_trial.data();
    double cost = model_cost(g, theta, y, e, r);
    used = 0;
    stopped = !std::isfinite(cost);
    if (stopped) return cost;
    double lam = DAMPING_START;
    double A0[NU][NU], rhs0[NU];
    bool have_sums = false;
    for (int pass = 0; pass < MAX_PASSES; ++pass) {
        // the matrix and the right-hand side at the current values (they do not change while steps are refused)
        if (!have_sums) {
            double m2[NMONO], edge[6];
            pixel_sums(g, e, r, m2, edge, rhs0);
            for (int k = 0; k < 6; ++k) {
                for (int l = 0; l < 6; ++l) A0[k][l] = m2[g.pick[k][l]] * (free[k] * free[l]);
                A0[k][6] = A0[6][k] = edge[k] * (free[k] * free[6]);
                rhs0[k] *= free[k];
            }
            A0[6][6] = npix * (free[6] * free[6]);
            rhs0[6] *= free[6];
            have_sums = true;
        }
        double A[NU][NU], rhs[NU];
        for (int k = 0; k < NU; ++k) {
            for (int l = 0; l < NU; ++l) A[k][l] = A0[k][l];
            rhs[k] = rhs0[k];
        }
        // damping: lam times the diagonal (not below 1e-12 of its largest entry; 1 for an unknown that is not fitted)
        double largest = A[0][0];
        for (int k = 1; k < NU; ++k) largest = std::max(largest, A[k][k]);
        for (int k = 0; k < NU; ++k) {
            double s = std::max(A[k][k], 1e-12 * largest);
            if (!(free[k] > 0.0)) s = 1.0;
            A[k][k] += lam * s;
        }
        double step[NU], trial[NU];
        if (!solve7(A, rhs, step))
            for (int k = 0; k < NU; ++k) step[k] = NaN;
        for (int k = 0; k < NU; ++k) trial[k] = theta[k] + step[k];
        const double cost_trial = model_cost(g, trial, y, e_trial, r_trial);
        const bool better = std::isfinite(cost_trial) && cost_trial < cost;
        const bool converged = better && (cost - cost_trial <= TOLERANCE * cost);
        if (better) {
            for (int k = 0; k < NU; ++k) theta[k] = trial[k];
            std::swap(e, e_trial);
            std::swap(r, r_trial);
            cost = cost_trial;
            lam = std::max(lam * DAMPING_DOWN, DAMPING_MIN);
            have_sums = false;
        } else {
            lam = lam * DAMPING_UP;
        }
        ++used;
        if (converged || lam > DAMPING_MAX) { stopped = true; break; }
    }
    return cost;
}

struct Unpacked {
    double x_mu, y_mu, x_var, y_var, rho, amp, noise_sd;
    bool peak, numbers;
};

// theta -> centre, variances, rho, amplitude, noise, whether it is a peak, whether all are numbers.
Unpacked unpack(const double* t, double cost, int npix, int unknowns) {
    const double a = t[0], b = t[1], c = t[2], d = t[3], e = t[4], f = t[5];
    Unpacked u;
    const double det = 4.0 * a * c - e * e;                 // > 0 with a < 0 and c < 0: a peak, |rho| < 1
    u.x_mu = (e * d - 2.0 * c * b) / det;                   // where the gradient of the exponent is zero
    u.y_mu = (e * b - 2.0 * a * d) / det;
    u.x_var = -2.0 * c / det;
    u.y_var = -2.0 * a / det;
    u.rho = e / (2.0 * std::sqrt(a * c));
    u.amp = std::exp(f + 0.5 * (b * u.x_mu + d * u.y_mu));  // value of the Gaussian at its centre
    u.noise_sd = std::sqrt(cost / (npix - unknowns));
    u.peak = (a < 0) && (c < 0) && (det > 0);
    bool finite_theta = true;
    for (int k = 0; k < NU; ++k) finite_theta = finite_theta && std::isfinite(t[k]);
    u.numbers = finite_theta && std::isfinite(cost) && std::isfinite(u.x_mu) && std::isfinite(u.y_mu) &&
                std::isfinite(u.x_var) && std::isfinite(u.y_var) && std::isfinite(u.amp);
    return u;
}

inline double clean(double v) { return std::isfinite(v) ? v : 0.0; }

const double FREE_ALL[NU] = {1, 1, 1, 1, 1, 1, 1};
const double FREE_GIVEN_SHAPE[NU] = {0, 1, 0, 1, 0, 1, 1};     // a, c and e stay at the given PSF width

void fit_one(const Grid& g, Work& w, const float* window, double psf_sigma, PsfFit& out, double* model) {
    const int npix = g.npix, m = g.m;
    // 0. rescale the window to 0 .. 1 (darkest pixel 0, brightest 1). A NaN pixel makes the window "not a number".
    double lo = window[0], hi = window[0];
    bool has_nan = false;
    for (int p = 0; p < npix; ++p) {
        const double v = window[p];
        if (std::isnan(v)) has_nan = true;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    if (has_nan) lo = hi = NaN;
    const double scale = (hi > lo) ? (hi - lo) : 1.0;
    double* y = w.y.data();
    double ylo = 0.0, yhi = 0.0;
    for (int p = 0; p < npix; ++p) {
        y[p] = (static_cast<double>(window[p]) - lo) / scale;
        if (std::isnan(y[p])) has_nan = true;               // an infinite pixel becomes NaN here (inf / inf)
        if (p == 0) { ylo = yhi = y[0]; }
        if (y[p] < ylo) ylo = y[p];
        if (y[p] > yhi) yhi = y[p];
    }
    if (has_nan) ylo = yhi = NaN;
    const bool flat = !(yhi > ylo);
    // 1. start: a round Gaussian of the given width at the centre, on the darkest pixel, reaching the brightest
    double a0 = yhi - ylo;
    a0 = std::isnan(a0) ? a0 : std::max(a0, 1e-6 * (yhi - ylo));
    if (!(a0 > 0.0)) a0 = 1.0;
    const double s2 = psf_sigma * psf_sigma;
    const double theta0[NU] = {-0.5 / s2, 0.0, -0.5 / s2, 0.0, 0.0, std::log(a0), ylo};

    // 2. the free fit
    double theta[NU];
    std::copy(theta0, theta0 + NU, theta);
    int used = 0;
    bool stopped = false;
    double cost = iterate(g, w, theta, FREE_ALL, used, stopped);
    Unpacked u = unpack(theta, cost, npix, NU);
    // 3. is it a credible spot? (the last test that applies decides, as numbered here; 6 = not converged: kept)
    const double a = theta[0], c = theta[2], e = theta[4];
    const double root = std::sqrt((a - c) * (a - c) + e * e);
    const double var_short = 1.0 / (-(a + c) + root);         // variance along the short axis of the ellipse
    const bool too_wide = (u.x_var > 3.0 * m) || (u.y_var > 3.0 * m);
    const int h = m / 2;
    int reason = 0;
    if (!stopped) reason = 6;
    if (var_short < MIN_VAR) reason = 5;                       // a needle
    if (std::fabs(u.x_mu) > h || std::fabs(u.y_mu) > h) reason = 4;   // centre beyond the outermost pixel centres
    if (too_wide) reason = 3;
    if (!u.peak) reason = 2;
    if (!u.numbers || flat) reason = 1;

    // 4. not credible (reasons 1 to 5): fitted again with the shape the user gave
    bool rejected = (reason >= 1) && (reason <= 5);
    bool given_shape = false;
    if (rejected && !flat) {
        double t2[NU];
        std::copy(theta0, theta0 + NU, t2);
        int used2 = 0;
        bool stopped2 = false;
        const double cost2 = iterate(g, w, t2, FREE_GIVEN_SHAPE, used2, stopped2);
        const Unpacked f = unpack(t2, cost2, npix, 4);
        const bool good = f.numbers && std::fabs(f.x_mu) <= h && std::fabs(f.y_mu) <= h;
        if (good) {
            u = f;
            std::copy(t2, t2 + NU, theta);
            cost = cost2;
            given_shape = true;
            rejected = false;
        }
        used += used2;
    }
    // 5. the Gaussian has vanished (u.amp is still in the rescaled units, where the pixel range is 1)
    if (!rejected && (u.amp < MIN_AMP)) rejected = true;

    out.x = rejected ? 0.0 : clean(u.x_mu);
    out.y = rejected ? 0.0 : clean(u.y_mu);
    out.x_var = clean(u.x_var);
    out.y_var = clean(u.y_var);
    out.rho = clean(u.rho);
    out.amp = clean(u.amp * scale);
    out.bg = clean(lo + theta[6] * scale);
    out.noise_sd = clean(u.noise_sd * scale);
    out.rejected = rejected;
    out.given_shape = given_shape;
    out.passes = used;
    if (model) {
        // the fitted model at every pixel, in the units of the pixel values
        model_cost(g, theta, y, w.e.data(), w.r.data());
        const double* e_final = w.e.data();
        for (int p = 0; p < npix; ++p) model[p] = lo + (theta[6] + e_final[p]) * scale;
    }
}

}  // namespace

bool fit_spots(const float* windows, int n, int m, double psf_sigma, PsfFit* fits, double* model) {
    if (m < 3 || m % 2 == 0 || m > 1001) return false;
    if (!(psf_sigma > 0.0) || !std::isfinite(psf_sigma)) return false;
    const Grid g(m);
    Work w(g.npix);
    for (int i = 0; i < n; ++i) {
        const std::ptrdiff_t at = static_cast<std::ptrdiff_t>(i) * g.npix;
        fit_one(g, w, windows + at, psf_sigma, fits[i], model ? model + at : nullptr);
    }
    return true;
}

}  // namespace freetrace
