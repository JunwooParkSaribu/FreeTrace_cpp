#include "noise_map.h"

#include <new>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace freetrace {

int noise_block_size(int window_size) {
    return std::max(NOISE_BLOCK_MIN, 2 * window_size + 2);
}

namespace {

// Starts of the blocks along one side of n pixels, and n. The last block takes what is left when that is less
// than half a block.
std::vector<int> block_edges(int n, int block) {
    std::vector<int> e;
    for (int s = 0; s < n; s += block) e.push_back(s);
    if (n - e.back() < block / 2 && e.size() > 1) e.pop_back();
    e.push_back(n);
    return e;
}

// Linear interpolation from the block centres to the positions 0 .. n - 1 (constant beyond the outer centres):
// for every position, the lower centre and the weight of the upper one.
void spread_weights(const std::vector<double>& centres, int n, std::vector<int>& lo, std::vector<double>& frac) {
    lo.assign(n, 0);
    frac.assign(n, 0.0);
    const int k = static_cast<int>(centres.size());
    if (k == 1) return;                                    // one block: its value everywhere
    for (int p = 0; p < n; ++p) {
        int hi = static_cast<int>(std::upper_bound(centres.begin(), centres.end(), static_cast<double>(p)) - centres.begin());
        hi = std::min(std::max(hi, 1), k - 1);
        const int l = hi - 1;
        double f = (static_cast<double>(p) - centres[l]) / (centres[hi] - centres[l]);
        f = std::min(std::max(f, 0.0), 1.0);
        lo[p] = l;
        frac[p] = f;
    }
}

std::vector<double> block_centres(const std::vector<int>& e) {
    std::vector<double> c(e.size() - 1);
    for (size_t i = 0; i + 1 < e.size(); ++i) c[i] = (e[i] + e[i + 1] - 1) / 2.0;
    return c;
}

// The larger of two numbers; not a number when either is not a number (as numpy's maximum does).
inline double larger(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return std::max(a, b);
}

// True where `mask` is true anywhere in the box of (2 radius + 1) rows and columns around the position.
std::vector<unsigned char> box_any(const std::vector<unsigned char>& mask, int rows, int cols, int radius_rows, int radius_cols) {
    std::vector<unsigned char> out = mask;
    if (radius_rows > 0) {
        std::vector<unsigned char> next(out.size(), 0);
        std::vector<int> prefix(static_cast<size_t>(rows) + 1);
        for (int c = 0; c < cols; ++c) {
            prefix[0] = 0;
            for (int r = 0; r < rows; ++r) prefix[r + 1] = prefix[r] + (out[static_cast<size_t>(r) * cols + c] ? 1 : 0);
            for (int r = 0; r < rows; ++r) {
                const int a = std::max(r - radius_rows, 0), b = std::min(r + radius_rows, rows - 1);
                next[static_cast<size_t>(r) * cols + c] = (prefix[b + 1] - prefix[a]) > 0;
            }
        }
        out.swap(next);
    }
    if (radius_cols > 0) {
        std::vector<unsigned char> next(out.size(), 0);
        std::vector<int> prefix(static_cast<size_t>(cols) + 1);
        for (int r = 0; r < rows; ++r) {
            prefix[0] = 0;
            for (int c = 0; c < cols; ++c) prefix[c + 1] = prefix[c] + (out[static_cast<size_t>(r) * cols + c] ? 1 : 0);
            for (int c = 0; c < cols; ++c) {
                const int a = std::max(c - radius_cols, 0), b = std::min(c + radius_cols, cols - 1);
                next[static_cast<size_t>(r) * cols + c] = (prefix[b + 1] - prefix[a]) > 0;
            }
        }
        out.swap(next);
    }
    return out;
}

// The differences between neighbouring pixels of one frame, sorted into blocks once; the noise of the blocks can
// then be read several times, each time leaving out other pixels.
class BlockNoise {
public:
    BlockNoise(const float* img, int rows, int cols, int window_size) : rows_(rows), cols_(cols) {
        const int block = noise_block_size(window_size);
        re_ = block_edges(rows, block);
        ce_ = block_edges(cols, block);
        nbr_ = static_cast<int>(re_.size()) - 1;
        nbc_ = static_cast<int>(ce_.size()) - 1;
        row_block_.resize(rows);
        col_block_.resize(cols);
        for (int i = 0; i < nbr_; ++i) for (int r = re_[i]; r < re_[i + 1]; ++r) row_block_[r] = i;
        for (int j = 0; j < nbc_; ++j) for (int c = ce_[j]; c < ce_[j + 1]; ++c) col_block_[c] = j;
        // squared differences to the right (pixel (r, c) and (r, c + 1)) and downwards
        dx_.assign(static_cast<size_t>(rows) * std::max(cols - 1, 0), 0.0);
        dy_.assign(static_cast<size_t>(std::max(rows - 1, 0)) * cols, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c + 1 < cols; ++c) {
                const double v = static_cast<double>(img[static_cast<size_t>(r) * cols + c + 1]) - static_cast<double>(img[static_cast<size_t>(r) * cols + c]);
                dx_[static_cast<size_t>(r) * (cols - 1) + c] = v * v;
            }
        for (int r = 0; r + 1 < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const double v = static_cast<double>(img[static_cast<size_t>(r + 1) * cols + c]) - static_cast<double>(img[static_cast<size_t>(r) * cols + c]);
                dy_[static_cast<size_t>(r) * cols + c] = v * v;
            }
        const int nb = nbr_ * nbc_;
        count_all_.assign(nb, 0.0);
        std::vector<double> total(nb, 0.0);
        double smallest = std::numeric_limits<double>::infinity();
        accumulate(nullptr, count_all_, total, &smallest);
        equal_.assign(nb, 0);
        for (int b = 0; b < nb; ++b) equal_[b] = (total[b] == 0.0);          // every pixel of the block has the same value
        // a block of equal pixels whose neighbours are all blocks of equal pixels: its value is never used
        needed_.assign(nb, 0);
        for (int i = 0; i < nbr_; ++i)
            for (int j = 0; j < nbc_; ++j)
                for (int a = std::max(i - 1, 0); a <= std::min(i + 1, nbr_ - 1); ++a)
                    for (int c = std::max(j - 1, 0); c <= std::min(j + 1, nbc_ - 1); ++c)
                        if (!equal_[static_cast<size_t>(a) * nbc_ + c]) needed_[static_cast<size_t>(i) * nbc_ + j] = 1;
        // rounding of the frame: (step^2 / 12) for one pixel, twice that for a difference of two pixels
        floor_ = std::isfinite(smallest) ? smallest * 2.0 / NOISE_ROUNDING : 0.0;
        rc_ = block_centres(re_);
        cc_ = block_centres(ce_);
    }

    // Noise standard deviation at every pixel (out: rows x cols). exclude: rows x cols (or nullptr): the differences
    // that touch one of these pixels are left out. Returns false, without touching out, when no block keeps enough
    // differences.
    bool sd_map(const unsigned char* exclude, std::vector<double>& out) const {
        const int nb = nbr_ * nbc_;
        std::vector<double> count(nb, 0.0), total(nb, 0.0);
        if (exclude == nullptr) {
            count = count_all_;
            std::vector<double> ignored(nb, 0.0);
            accumulate(nullptr, ignored, total, nullptr);
        } else {
            accumulate(exclude, count, total, nullptr);
        }
        std::vector<unsigned char> valid(nb, 0);
        bool any = false;
        for (int b = 0; b < nb; ++b) {
            valid[b] = (count[b] > 0.0) && (count[b] >= KEEP_SHARE * count_all_[b]) && !equal_[b];
            any = any || valid[b];
        }
        if (!any) return false;
        std::vector<double> sd(nb);
        for (int b = 0; b < nb; ++b) {
            const double var = std::max(total[b] / std::max(count[b], 1.0), floor_);
            sd[b] = std::sqrt(var / 2.0);
        }
        // a block that is not valid takes, for the interpolation, the value of the nearest valid block (distance
        // counted in blocks; when two are as near, the first in reading order); only where that value is used
        std::vector<double> filled = sd;
        for (int i = 0; i < nbr_; ++i)
            for (int j = 0; j < nbc_; ++j) {
                if (valid[static_cast<size_t>(i) * nbc_ + j] || !needed_[static_cast<size_t>(i) * nbc_ + j]) continue;
                long best_distance = std::numeric_limits<long>::max();
                int best = -1;
                for (int a = 0; a < nbr_; ++a)
                    for (int b = 0; b < nbc_; ++b) {
                        if (!valid[static_cast<size_t>(a) * nbc_ + b]) continue;
                        const long distance = static_cast<long>(a - i) * (a - i) + static_cast<long>(b - j) * (b - j);
                        if (distance < best_distance) { best_distance = distance; best = a * nbc_ + b; }
                    }
                filled[static_cast<size_t>(i) * nbc_ + j] = sd[best];
            }
        std::vector<int> lo_c, lo_r;
        std::vector<double> frac_c, frac_r;
        spread_weights(cc_, cols_, lo_c, frac_c);
        spread_weights(rc_, rows_, lo_r, frac_r);
        // first along the columns (one line per row of blocks), then along the rows
        std::vector<double> along(static_cast<size_t>(nbr_) * cols_);
        for (int i = 0; i < nbr_; ++i)
            for (int c = 0; c < cols_; ++c) {
                const int l = lo_c[c], h = std::min(l + 1, nbc_ - 1);
                // one block along the side: its value as it is (an infinite value times 0 would not be a number)
                along[static_cast<size_t>(i) * cols_ + c] = (nbc_ == 1) ? filled[static_cast<size_t>(i) * nbc_]
                    : filled[static_cast<size_t>(i) * nbc_ + l] * (1.0 - frac_c[c]) + filled[static_cast<size_t>(i) * nbc_ + h] * frac_c[c];
            }
        out.resize(static_cast<size_t>(rows_) * cols_);
        for (int r = 0; r < rows_; ++r) {
            const int l = lo_r[r], h = std::min(l + 1, nbr_ - 1);
            for (int c = 0; c < cols_; ++c)
                out[static_cast<size_t>(r) * cols_ + c] = (nbr_ == 1) ? along[c]
                    : along[static_cast<size_t>(l) * cols_ + c] * (1.0 - frac_r[r]) + along[static_cast<size_t>(h) * cols_ + c] * frac_r[r];
        }
        for (int i = 0; i < nbr_; ++i)
            for (int j = 0; j < nbc_; ++j) {
                if (!equal_[static_cast<size_t>(i) * nbc_ + j]) continue;
                for (int r = re_[i]; r < re_[i + 1]; ++r)
                    for (int c = ce_[j]; c < ce_[j + 1]; ++c)
                        out[static_cast<size_t>(r) * cols_ + c] = 0.0;
            }
        return true;
    }

private:
    // Number and sum of the squared differences of every block, in the order: differences to the right row by row
    // over the whole frame, then differences downwards row by row. exclude (or nullptr): pixels to leave out.
    void accumulate(const unsigned char* exclude, std::vector<double>& count, std::vector<double>& total, double* smallest) const {
        for (int r = 0; r < rows_; ++r)
            for (int c = 0; c + 1 < cols_; ++c) {
                if (col_block_[c + 1] != col_block_[c]) continue;
                if (exclude && (exclude[static_cast<size_t>(r) * cols_ + c] || exclude[static_cast<size_t>(r) * cols_ + c + 1])) continue;
                const double v = dx_[static_cast<size_t>(r) * (cols_ - 1) + c];
                const int b = row_block_[r] * nbc_ + col_block_[c];
                count[b] += 1.0;
                total[b] += v;
                if (smallest && v > 0.0 && v < *smallest) *smallest = v;
            }
        for (int r = 0; r + 1 < rows_; ++r) {
            if (row_block_[r + 1] != row_block_[r]) continue;
            for (int c = 0; c < cols_; ++c) {
                if (exclude && (exclude[static_cast<size_t>(r) * cols_ + c] || exclude[static_cast<size_t>(r + 1) * cols_ + c])) continue;
                const double v = dy_[static_cast<size_t>(r) * cols_ + c];
                const int b = row_block_[r] * nbc_ + col_block_[c];
                count[b] += 1.0;
                total[b] += v;
                if (smallest && v > 0.0 && v < *smallest) *smallest = v;
            }
        }
    }

    int rows_, cols_, nbr_ = 0, nbc_ = 0;
    std::vector<int> re_, ce_, row_block_, col_block_;
    std::vector<double> dx_, dy_, count_all_, rc_, cc_;
    std::vector<unsigned char> equal_, needed_;
    double floor_ = 0.0;
};

// Noise standard deviation along a strip of padding: plain mean square of the differences between neighbours in
// blocks of `block` pixels along the strip, interpolated. value(a, b): the pixel at depth a (0 .. depth - 1) and
// position b (0 .. length - 1) of the strip.
template <typename Value>
std::vector<double> strip_noise(int depth, int length, int block, Value value) {
    const std::vector<int> e = block_edges(length, block);
    const int nb = static_cast<int>(e.size()) - 1;
    std::vector<int> which(length);
    for (int i = 0; i < nb; ++i) for (int b = e[i]; b < e[i + 1]; ++b) which[b] = i;
    std::vector<double> total_x(nb, 0.0), count_x(nb, 0.0), total_y(nb, 0.0), count_y(nb, 0.0);
    for (int a = 0; a < depth; ++a)
        for (int b = 0; b + 1 < length; ++b) {
            if (which[b + 1] != which[b]) continue;
            const double v = static_cast<double>(value(a, b + 1)) - static_cast<double>(value(a, b));
            total_x[which[b]] += v * v;
            count_x[which[b]] += 1.0;
        }
    for (int a = 0; a + 1 < depth; ++a)
        for (int b = 0; b < length; ++b) {
            const double v = static_cast<double>(value(a + 1, b)) - static_cast<double>(value(a, b));
            total_y[which[b]] += v * v;
            count_y[which[b]] += 1.0;
        }
    std::vector<double> sd(nb);
    for (int i = 0; i < nb; ++i)
        sd[i] = std::sqrt((total_x[i] + total_y[i]) / std::max(count_x[i] + count_y[i], 1.0) / 2.0);
    std::vector<int> lo;
    std::vector<double> frac;
    spread_weights(block_centres(e), length, lo, frac);
    std::vector<double> out(length);
    for (int b = 0; b < length; ++b) {
        const int l = lo[b], h = std::min(l + 1, nb - 1);
        out[b] = sd[l] * (1.0 - frac[b]) + sd[h] * frac[b];
    }
    return out;
}

// The value below which `share` of the values lie: linear interpolation between the two nearest values in sorted
// order. The vector is reordered.
double quantile(std::vector<double>& values, double share) {
    const size_t n = values.size();
    const double position = share * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(position));
    const size_t hi = std::min(lo + 1, n - 1);
    std::nth_element(values.begin(), values.begin() + lo, values.end());
    const double low = values[lo];
    double high = low;
    if (hi > lo) high = *std::min_element(values.begin() + lo + 1, values.end());
    return low + (position - static_cast<double>(lo)) * (high - low);
}

// L of every sliding window of one frame.
void frame_likelihood(const float* i_raw, const float* centre, const std::vector<double>& g_bar, const float* img,
                      const float* extended, int rows, int cols, int extend, int window_size, int shift,
                      bool remove_single, float* out) {
    const int half = (window_size - 1) / 2, gap = extend / 2;
    const int ext_rows = rows + extend, ext_cols = cols + extend;
    const double n = static_cast<double>(window_size) * window_size;
    const int nr = (rows + shift - 1) / shift, nc = (cols + shift - 1) / shift;
    const size_t windows = static_cast<size_t>(nr) * nc;
    double g_squared_sum = 0.0;
    for (double v : g_bar) g_squared_sum += v * v;
    const double root = std::sqrt(g_squared_sum);

    std::vector<double> signal(windows);                           // z x noise sd
    std::vector<unsigned char> single(windows), interior(windows);
    for (int a = 0; a < nr; ++a)
        for (int b = 0; b < nc; ++b) {
            const size_t k = static_cast<size_t>(a) * nc + b;
            signal[k] = static_cast<double>(i_raw[k]) * root;
            single[k] = (signal[k] > 0.0) && (static_cast<double>(centre[k]) > SINGLE * signal[k]);
            const int r = a * shift, c = b * shift;
            interior[k] = (r >= half) && (r <= rows - 1 - half) && (c >= half) && (c <= cols - 1 - half);
        }

    const BlockNoise blocks(img, rows, cols, window_size);
    // noise of the padding on the four sides, along each side in the coordinates of the padded frame
    std::vector<double> top(ext_cols, 0.0), bottom(ext_cols, 0.0), left(ext_rows, 0.0), right(ext_rows, 0.0);
    if (gap >= 2) {
        const int block = noise_block_size(window_size);
        top = strip_noise(gap, ext_cols, block, [&](int a, int b) { return extended[static_cast<size_t>(a) * ext_cols + b]; });
        bottom = strip_noise(gap, ext_cols, block, [&](int a, int b) { return extended[static_cast<size_t>(ext_rows - gap + a) * ext_cols + b]; });
        left = strip_noise(gap, ext_rows, block, [&](int a, int b) { return extended[static_cast<size_t>(b) * ext_cols + a]; });
        right = strip_noise(gap, ext_rows, block, [&](int a, int b) { return extended[static_cast<size_t>(b) * ext_cols + (ext_cols - gap + a)]; });
    }

    std::vector<double> sd(windows), z(windows);
    // noise at the centre of every window; a window that reaches into the padding takes the larger of the noise of
    // the image and the noise of the padding; z
    auto z_of = [&](const std::vector<double>& sd_map) {
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nc; ++b) {
                const int r = a * shift, c = b * shift;
                const double here = sd_map[static_cast<size_t>(r) * cols + c];
                double v = here;
                if (r < half) v = larger(v, top[c + gap]);
                if (r > rows - 1 - half) v = larger(v, bottom[c + gap]);
                if (c < half) v = larger(v, left[r + gap]);
                if (c > cols - 1 - half) v = larger(v, right[r + gap]);
                if (!(here > 0.0)) v = 0.0;                      // a block of equal pixels stays without noise
                const size_t k = static_cast<size_t>(a) * nc + b;
                sd[k] = v;
                z[k] = (v > 0.0) ? signal[k] / v : 0.0;
            }
    };
    // c = minus the value below which QUIET_SHARE of the z of the quiet windows lie, the number of window areas these
    // windows cover and their number (c = 1, 0 areas and 0 windows when they are too few). Quiet: inside the frame,
    // with noise, and (near given) not near anything notable.
    std::vector<double> values;
    auto read_c = [&](const std::vector<unsigned char>* excluded, double& c, double& areas, double& count) {
        values.clear();
        for (size_t k = 0; k < windows; ++k)
            if (interior[k] && !(excluded && (*excluded)[k]) && sd[k] > 0.0 && std::isfinite(z[k])) values.push_back(z[k]);
        areas = static_cast<double>(values.size()) * static_cast<double>(shift * shift) / static_cast<double>(window_size * window_size);
        if (areas < QUIET_MIN) { c = 1.0; areas = 0.0; count = 0.0; return; }
        count = static_cast<double>(values.size());
        c = -quantile(values, QUIET_SHARE);
    };

    std::vector<double> sd0(static_cast<size_t>(rows) * cols, 0.0), sd_map;
    blocks.sd_map(nullptr, sd0);
    z_of(sd0);
    double c = 1.0, areas = 0.0, count = 0.0;
    read_c(nullptr, c, areas, count);                            // first reading: every window inside the frame that has noise
    const int grid_radius = (half + 2 + shift - 1) / shift;      // half a window + 2 px, in windows
    std::vector<unsigned char> flags(windows), notable(windows), core(static_cast<size_t>(rows) * cols);
    for (int round = 0; round < ROUNDS; ++round) {
        const double level = std::max(1.0, c);
        std::fill(core.begin(), core.end(), 0);
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nc; ++b) {
                const size_t k = static_cast<size_t>(a) * nc + b;
                flags[k] = z[k] > BRIGHT * level;
                notable[k] = z[k] > NOTABLE * level;
                if (flags[k] && !single[k]) core[static_cast<size_t>(a * shift) * cols + b * shift] = 1;
            }
        const std::vector<unsigned char> exclude = box_any(core, rows, cols, half, half);
        if (blocks.sd_map(exclude.data(), sd_map)) z_of(sd_map); else z_of(sd0);
        const std::vector<unsigned char> near_notable = box_any(notable, nr, nc, grid_radius, grid_radius);
        read_c(&near_notable, c, areas, count);
    }
    // c is used when it stands above 1 by AGREE standard deviations of a reading
    double used = 1.0;
    if (areas > 0.0 && c > 1.0 + AGREE * std::max(QUIET_SD / std::sqrt(areas), QUIET_SD_ONE / std::sqrt(count))) used = c;
    if (remove_single) {
        // the height of each such pixel above the rest of its window, taken out of every window that contains it
        const double bar = BRIGHT * std::max(1.0, c);
        std::vector<int> wr, wc;
        std::vector<double> excess;
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nc; ++b) {
                const size_t k = static_cast<size_t>(a) * nc + b;
                if (single[k] && z[k] > bar) {
                    wr.push_back(a * shift);
                    wc.push_back(b * shift);
                    excess.push_back(static_cast<double>(centre[k]) * (n / (n - 1.0)));
                }
            }
        if (!wr.empty()) {
            for (int dr = -half; dr <= half; ++dr)
                for (int dc = -half; dc <= half; ++dc) {
                    const double weight = g_bar[static_cast<size_t>(half - dr) * window_size + (half - dc)] / root;
                    for (size_t s = 0; s < wr.size(); ++s) {
                        const int pr = wr[s] + dr, pc = wc[s] + dc;
                        if (pr < 0 || pr >= rows || pc < 0 || pc >= cols || pr % shift != 0 || pc % shift != 0) continue;
                        signal[static_cast<size_t>(pr / shift) * nc + pc / shift] -= excess[s] * weight;
                    }
                }
            for (size_t k = 0; k < windows; ++k) z[k] = (sd[k] > 0.0) ? signal[k] / sd[k] : 0.0;
        }
    }
    for (size_t k = 0; k < windows; ++k) {
        const double value = std::max(z[k] / used, 0.0);
        out[k] = static_cast<float>((n / 2.0) * std::log1p(value * value / (n * DETECTION_SCALE)));
    }
}

}  // namespace

std::vector<float> likelihood_noise(const std::vector<float>& i_raw, const std::vector<float>& centre,
                                    const std::vector<float>& g_bar, const std::vector<float>& imgs,
                                    const std::vector<float>& extended, int nb_imgs, int rows, int cols, int extend,
                                    int window_size, int shift, int nb_crops, bool remove_single) {
    const int step = std::max(shift, 1);
    const int nr = (rows + step - 1) / step, nc = (cols + step - 1) / step;
    if (nr * nc != nb_crops)
        throw std::runtime_error("noise map: the number of sliding windows does not match the frame size");
    std::vector<double> g(g_bar.begin(), g_bar.end());
    std::vector<float> L(static_cast<size_t>(nb_imgs) * nb_crops, 0.0f);
    const size_t frame = static_cast<size_t>(rows) * cols, ext_frame = static_cast<size_t>(rows + extend) * (cols + extend);
    // The memory may run out inside a frame. An error cannot leave a parallel loop by itself (the program would be
    // ended on the spot), so it is noted and raised again after the loop, where the caller can answer it.
    bool out_of_memory = false;
    #pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < nb_imgs; ++t) {
        try {
            frame_likelihood(i_raw.data() + static_cast<size_t>(t) * nb_crops, centre.data() + static_cast<size_t>(t) * nb_crops, g,
                             imgs.data() + static_cast<size_t>(t) * frame, extended.data() + static_cast<size_t>(t) * ext_frame,
                             rows, cols, extend, window_size, step, remove_single, L.data() + static_cast<size_t>(t) * nb_crops);
        } catch (const std::bad_alloc&) {
            #pragma omp critical(noise_map_out_of_memory)
            out_of_memory = true;
        }
    }
    if (out_of_memory) throw std::bad_alloc();
    return L;
}

}  // namespace freetrace
