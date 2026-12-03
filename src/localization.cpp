#include "localization.h" // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
#include "psf_fit.h"
#include "noise_map.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cassert>
#include <random>
#include <iomanip>
#include <cerrno>
#include <cstdio>   // std::remove
#include <cstdlib>
#include <cstring>
#include <cstddef> // std::ptrdiff_t
#include <limits>
#include <map>
#include <utility>
#include <filesystem>
#include <system_error>
#include <sys/stat.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <sys/sysinfo.h>
#endif
#include <new>
#if defined(__GLIBC__)
#include <malloc.h>     // malloc_trim
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>
#endif

#ifdef USE_LIBTIFF // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
#include <tiffio.h>
#endif // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

#include "gpu_module.h" // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50

// Global GPU flag — set once at startup in run()
static bool USE_GPU = false; // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50

// ============================================================
// Memory checks
// ============================================================
// FreeTrace reads the whole video into the RAM and then works on a few frames at a time (a batch). The sliding
// windows of a batch are the largest thing it builds. The functions below say how much RAM is free and give the
// messages used when it is not enough.

static const double MEMORY_SAFETY = 0.7;        // share of the free memory that FreeTrace lets itself use
static const double MEMORY_READ_SAFETY = 0.9;   // ... and for reading the video, whose size is known exactly
// What the localization costs in the RAM besides the video, measured over long runs with frames of 512 to 2048 px,
// windows of 7 to 19 px and 1 to 43 frames per step (FreeTrace_comparison/update4_robust/model_cpp.py):
//   one frame of a step: its sliding windows once (pixels x window area x 4 bytes) + 94 to 104 bytes per pixel
//   the run itself:      48 to 80 bytes per pixel of one frame
// The numbers below are a little above the measured ones; MEMORY_SAFETY comes on top.
static const double MEMORY_WINDOW_COPIES = 1.0;
static const double MEMORY_FRAME_BYTES_PER_PIXEL = 110.0;
static const double MEMORY_FIXED_BYTES_PER_PIXEL = 90.0;
static const double MEMORY_FIXED_BYTES = 32.0 * 1024.0 * 1024.0;
static const double MEMORY_DENSITY_BYTES_PER_PIXEL = 8.5;   // the density image: its values and the copy used for the quantile

// With the C library of Linux, memory that the program frees is not given back to the system: it stays in one pool
// per thread, and over the steps of a long video these pools add up to several times what one step needs (measured:
// 1.2 GB instead of 0.3 GB for 240 frames of 1024 x 1024 at one frame per step). Two settings keep the memory of the
// program at what a step needs: large blocks are taken from the system one by one and given back as soon as they
// are freed (the library otherwise raises this size limit to 32 MB while the program runs), and what the pools hold
// of smaller blocks is given back after every step.
static void keep_large_blocks_out_of_the_pools() {
#if defined(__GLIBC__)
    mallopt(M_MMAP_THRESHOLD, 8 * 1024 * 1024);
#endif
}

static void release_freed_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// A size given in megabytes in the environment (used to try FreeTrace with less memory than the machine has).
static bool memory_from_environment(const char* name, double& bytes) {
    const char* value = std::getenv(name);
    if (!value || !*value) return false;
    char* end = nullptr;
    const double mb = std::strtod(value, &end);
    if (end == value || !(mb >= 0.0)) return false;
    bytes = mb * 1024.0 * 1024.0;
    return true;
}

// RAM that a program can still take, in bytes; 0 when it cannot be read.
static double available_ram_bytes() {
    double forced = 0.0;
    if (memory_from_environment("FREETRACE_AVAILABLE_RAM_MB", forced)) return forced;
#ifdef _WIN32
    MEMORYSTATUSEX memInfo;
    memInfo.dwLength = sizeof(MEMORYSTATUSEX);
    if (!GlobalMemoryStatusEx(&memInfo)) return 0.0;
    return static_cast<double>(memInfo.ullAvailPhys);
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page_size) != KERN_SUCCESS) return 0.0;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stats), &count) != KERN_SUCCESS) return 0.0;
    return (static_cast<double>(vm_stats.free_count) + static_cast<double>(vm_stats.inactive_count)) * static_cast<double>(page_size);
#else
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {
            const double kb = std::strtod(line.c_str() + 13, nullptr);
            if (kb > 0.0) return kb * 1024.0;
        }
    }
    struct sysinfo si;
    if (sysinfo(&si) != 0) return 0.0;
    return (static_cast<double>(si.freeram) + static_cast<double>(si.bufferram)) * static_cast<double>(si.mem_unit);
#endif
}

// A size in bytes as text: in GB, in MB below 1 GB.
static std::string size_text(double bytes, int decimals = 1) {
    std::ostringstream text;
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    if (gb >= 0.95) text << std::fixed << std::setprecision(decimals) << gb << " GB";
    else text << std::fixed << std::setprecision(decimals - 1) << bytes / (1024.0 * 1024.0) << " MB";
    return text.str();
}

// Two sizes that are compared in one sentence must not print as the same number: more digits are given when they would.
static std::pair<std::string, std::string> two_sizes(double a, double b) {
    int decimals = 1;
    while (decimals < 4 && size_text(a, decimals) == size_text(b, decimals)) ++decimals;
    return {size_text(a, decimals), size_text(b, decimals)};
}

static std::string need_and_free(double need, double free_ram) {
    const auto text = two_sizes(need, free_ram);
    return text.first + " of free memory, and " + text.second + " are free";
}

// A video that holds a value that is not a number (NaN) or an infinite one cannot be scaled: the run would end as a
// success with nothing, or with nan columns, in its file. The Python version refuses such a video with this sentence.
static void say_not_only_numbers() {
    std::cerr << "ERROR: This video holds values that are not numbers (NaN or infinity): FreeTrace cannot localize in it. "
                 "Replace these values in the video first." << std::endl;
}

// The whole video is read into the RAM as 4 bytes per pixel. False, with the reason on the error stream, when it
// cannot fit, or when it holds more pixels than this program can number.
static bool video_fits_in_memory(int nb_frames, int height, int width) {
    const double pixels = static_cast<double>(nb_frames) * static_cast<double>(height) * static_cast<double>(width);
    if (pixels > static_cast<double>(std::numeric_limits<int>::max())) {
        std::cerr << "ERROR: this video is too large to read: " << nb_frames << " frames of " << height << " x " << width
                  << " pixels are more than 2147483647 pixels in all. Use a shorter or cropped video." << std::endl;
        return false;
    }
    const double need = pixels * sizeof(float) / MEMORY_READ_SAFETY;
    const double free_ram = available_ram_bytes();
    if (free_ram > 0.0 && need > free_ram) {
        std::cerr << "ERROR: Not enough memory (RAM) to read this video: " << nb_frames << " frames of " << height << " x " << width
                  << " pixels need about " << need_and_free(need, free_ram)
                  << ". Close other programs, or use a shorter or cropped video." << std::endl;
        return false;
    }
    return true;
}

namespace freetrace {

// ============================================================
// Image I/O
// ============================================================

// The readers below take one more argument than the public ones: with shape_only, they stop once the number of
// frames and the frame size are known, and read no pixel.
#ifdef USE_OPENCV
static std::vector<float> read_tiff_file(const std::string& path, int& nb_frames, int& height, int& width,
                                         NormalizationParams* params, bool shape_only) {
    (void)params;  // OpenCV path uses different normalisation; params not filled
    std::vector<cv::Mat> pages;
    cv::imreadmulti(path, pages, cv::IMREAD_UNCHANGED);
    nb_frames = static_cast<int>(pages.size());
    if (nb_frames == 0) { height = width = 0; return {}; }
    height = pages[0].rows;
    width = pages[0].cols;
    if (shape_only) return {};
    if (!video_fits_in_memory(nb_frames, height, width)) {
        nb_frames = height = width = 0;
        return {};
    }

    std::vector<float> data(static_cast<size_t>(nb_frames) * height * width);
    float global_max = 0.0f;
    for (int n = 0; n < nb_frames; ++n) {
        cv::Mat f;
        pages[n].convertTo(f, CV_32F);
        for (int r = 0; r < height; ++r)
            for (int c = 0; c < width; ++c) {
                float v = f.at<float>(r, c);
                data[(static_cast<size_t>(n) * height + r) * width + c] = v;
                global_max = std::max(global_max, v);
            }
    }
    if (global_max > 0.0f)
        for (auto& v : data) v /= global_max;
    return data;
}
#elif defined(USE_LIBTIFF) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
static std::vector<float> read_tiff_file(const std::string& path, int& nb_frames, int& height, int& width,
                                         NormalizationParams* params, bool shape_only) {
    // Suppress libtiff warnings (e.g., TIFFReadDirectory: unknown field tags)
    TIFFSetWarningHandler(nullptr);
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    if (!tif) { nb_frames = height = width = 0; return {}; }

    // Count directories (frames)
    nb_frames = 0;
    do { nb_frames++; } while (TIFFReadDirectory(tif));

    // Read dimensions from first frame
    TIFFSetDirectory(tif, 0);
    uint32_t w = 0, h = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    width = static_cast<int>(w);
    height = static_cast<int>(h);
    if (shape_only) {
        TIFFClose(tif);
        return {};
    }

    uint16_t bits_per_sample = 8, sample_format = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits_per_sample);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_format);

    if (TIFFIsTiled(tif)) {
        // (the rows of such a file cannot be read one by one; it used to be read as frames of zeros)
        std::cerr << "ERROR: this TIFF file is stored in tiles, which this version of FreeTrace cannot read. "
                     "Save the video again without tiles (as an ordinary TIFF stored in strips)." << std::endl;
        TIFFClose(tif);
        nb_frames = height = width = 0;
        return {};
    }
    if (!video_fits_in_memory(nb_frames, height, width)) {
        TIFFClose(tif);
        nb_frames = height = width = 0;
        return {};
    }
    std::vector<float> data(static_cast<size_t>(nb_frames) * height * width);

    // A frame that cannot be read is not passed over: its rows would keep the values of another frame, and the run
    // would end as a success with wrong localizations in it.
    auto read_failed = [&](int frame, const char* why) {
        std::cerr << "ERROR: frame " << (frame + 1) << " of " << nb_frames << " of the TIFF file could not be read (" << why
                  << "). The file may be damaged or of a kind that FreeTrace does not read, or the memory ran out while it was read."
                  << std::endl;
        TIFFClose(tif);
        nb_frames = height = width = 0;
        return std::vector<float>();
    };
    bool negative_met = false;         // a raw value below 0, in its own kind of number
    for (int n = 0; n < nb_frames; ++n) {
        if (!TIFFSetDirectory(tif, n)) return read_failed(n, "its header");
        uint32_t page_w = 0, page_h = 0;
        uint16_t page_bits = 8, page_format = SAMPLEFORMAT_UINT;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &page_w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &page_h);
        TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &page_bits);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &page_format);
        const tmsize_t line_bytes = TIFFScanlineSize(tif);
        if (page_w != w || page_h != h || page_bits != bits_per_sample || page_format != sample_format
            || line_bytes < static_cast<tmsize_t>(width) * static_cast<tmsize_t>(bits_per_sample / 8))
            return read_failed(n, "it has another size or another kind of values than the first frame");
        std::vector<uint8_t> buf(line_bytes);
        for (int r = 0; r < height; ++r) {
            if (TIFFReadScanline(tif, buf.data(), r) < 0) return read_failed(n, "its pixels");
            for (int c = 0; c < width; ++c) {
                float v = 0.0f;
                if (bits_per_sample == 8) {
                    if (sample_format == SAMPLEFORMAT_INT)          // signed integers (they used to be read as unsigned)
                        v = static_cast<float>(static_cast<int8_t>(buf[c]));
                    else
                        v = static_cast<float>(buf[c]);
                } else if (bits_per_sample == 16) {
                    if (sample_format == SAMPLEFORMAT_UINT)
                        v = static_cast<float>(reinterpret_cast<uint16_t*>(buf.data())[c]);
                    else
                        v = static_cast<float>(reinterpret_cast<int16_t*>(buf.data())[c]);
                } else if (bits_per_sample == 32) {
                    if (sample_format == SAMPLEFORMAT_IEEEFP)
                        v = reinterpret_cast<float*>(buf.data())[c];
                    else if (sample_format == SAMPLEFORMAT_INT)     // signed integers (they used to be read as unsigned)
                        v = static_cast<float>(reinterpret_cast<int32_t*>(buf.data())[c]);
                    else
                        v = static_cast<float>(reinterpret_cast<uint32_t*>(buf.data())[c]);
                } else if (bits_per_sample == 64) {
                    if (sample_format == SAMPLEFORMAT_IEEEFP) {
                        const double raw = reinterpret_cast<double*>(buf.data())[c];
                        if (raw < 0.0) negative_met = true;
                        v = static_cast<float>(raw);
                    } else if (sample_format == SAMPLEFORMAT_INT)
                        v = static_cast<float>(reinterpret_cast<int64_t*>(buf.data())[c]);
                    else
                        v = static_cast<float>(reinterpret_cast<uint64_t*>(buf.data())[c]);
                }
                if (v < 0.0f) negative_met = true;
                data[n * height * width + r * width + c] = v;
            }
        }
    }
    TIFFClose(tif);

    // Normalization matching Python read_tif: // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    // Step 1: global (img - s_min) / (s_max - s_min)
    int total = nb_frames * height * width;
    float s_min = data[0], s_max = data[0];
    bool only_numbers = std::isfinite(data[0]);
    for (int i = 1; i < total; ++i) {
        s_min = std::min(s_min, data[i]);
        s_max = std::max(s_max, data[i]);
        only_numbers = only_numbers && std::isfinite(data[i]);
    }
    if (!only_numbers) {
        say_not_only_numbers();
        nb_frames = height = width = 0;
        return {};
    }
    float range = s_max - s_min;
    if (range > 0.0f)
        for (int i = 0; i < total; ++i)
            data[i] = (data[i] - s_min) / range;

    // Capture raw frame_max BEFORE per-frame normalisation. // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
    // After step 1 each frame's max is fmax_post_global = (fmax_raw - s_min)/range.
    if (params) {
        params->s_min = s_min;
        params->has_negative = negative_met || s_min < 0.0f;
        params->frame_max_raw.resize(nb_frames);
    }

    // Step 2: per-frame normalization by frame max
    int frame_size = height * width;
    for (int n = 0; n < nb_frames; ++n) {
        int base = n * frame_size;
        float fmax = 0.0f;
        for (int i = 0; i < frame_size; ++i)
            fmax = std::max(fmax, data[base + i]);
        if (params)
            params->frame_max_raw[n] = fmax * range + s_min;  // raw ADU
        if (fmax > 0.0f)
            for (int i = 0; i < frame_size; ++i)
                data[base + i] /= fmax;
    }

    return data;
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
#else
static std::vector<float> read_tiff_file(const std::string& path, int& nb_frames, int& height, int& width,
                                         NormalizationParams* params, bool shape_only) {
    (void)path; (void)params; (void)shape_only;
    std::cerr << "TIFF reading requires OpenCV (-DUSE_OPENCV) or libtiff (-DUSE_LIBTIFF)." << std::endl;
    nb_frames = height = width = 0;
    return {};
}
#endif

std::vector<float> read_tiff(const std::string& path, int& nb_frames, int& height, int& width,
                              NormalizationParams* params) {
    return read_tiff_file(path, nb_frames, height, width, params, false);
}

// ============================================================ // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
// ND2 reader (Nikon proprietary chunk-based binary format)
// Supports modern ND2 files (uncompressed). Old JPEG2000 files
// are detected and a clear error message is shown.
// ============================================================

static const uint32_t ND2_CHUNK_MAGIC = 0x0ABECEDA;
static const uint32_t ND2_LEGACY_MAGIC = 0x0C000000;
static const char ND2_FILE_SIGNATURE[] = "ND2 FILE SIGNATURE CHUNK NAME01!";
static const char ND2_CHUNKMAP_SIGNATURE[] = "ND2 CHUNK MAP SIGNATURE 0000001!";

static uint32_t le_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static uint64_t le_u64(const uint8_t* p) {
    return uint64_t(le_u32(p)) | (uint64_t(le_u32(p + 4)) << 32);
}

// Search for a UTF-16LE encoded key in ND2 metadata and extract uint32 value
static bool nd2_find_uint32(const uint8_t* data, size_t len, const std::string& key, uint32_t& out_val) {
    std::vector<uint8_t> key_u16;
    for (char c : key) { key_u16.push_back(static_cast<uint8_t>(c)); key_u16.push_back(0); }

    for (size_t i = 0; i + key_u16.size() + 4 < len; ++i) {
        if (std::memcmp(data + i, key_u16.data(), key_u16.size()) == 0) {
            size_t val_offset = i + key_u16.size() + 2;
            if (val_offset + 4 <= len) {
                out_val = le_u32(data + val_offset);
                return true;
            }
        }
    }
    return false;
}

// Read chunk data at given file offset (skips 16-byte header + name)
static std::vector<uint8_t> nd2_read_chunk_data(std::ifstream& file, uint64_t offset) {
    file.seekg(offset, std::ios::beg);
    uint8_t hdr[16];
    file.read(reinterpret_cast<char*>(hdr), 16);
    if (!file.good() || le_u32(hdr) != ND2_CHUNK_MAGIC) return {};
    uint32_t name_len = le_u32(hdr + 4);
    uint64_t data_len = le_u64(hdr + 8);
    file.seekg(name_len, std::ios::cur);
    std::vector<uint8_t> data(data_len);
    file.read(reinterpret_cast<char*>(data.data()), data_len);
    return file.good() ? data : std::vector<uint8_t>{};
}

static std::vector<float> read_nd2_file(const std::string& path, int& nb_frames, int& height, int& width,
                                        NormalizationParams* params, bool shape_only) {
    nb_frames = height = width = 0;

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open ND2 file: " << path << std::endl;
        return {};
    }

    file.seekg(0, std::ios::end);
    int64_t file_size = file.tellg();
    if (file_size < 48) {
        std::cerr << "ND2 file too small: " << path << std::endl;
        return {};
    }

    // Step 1: Verify first chunk header
    file.seekg(0, std::ios::beg);
    uint8_t first_hdr[16];
    file.read(reinterpret_cast<char*>(first_hdr), 16);
    uint32_t first_magic = le_u32(first_hdr);

    if (first_magic == ND2_LEGACY_MAGIC) {
        std::cerr << "\nERROR: Cannot read ND2 file: " << path << std::endl;
        std::cerr << "  This file uses the old ND2 format (JPEG2000 compression)," << std::endl;
        std::cerr << "  which is not supported by FreeTrace C++." << std::endl;
        std::cerr << "  Please re-export the file from NIS-Elements as a modern ND2 or TIFF." << std::endl;
        std::cerr << "  Alternatively, use the Python version of FreeTrace which supports" << std::endl;
        std::cerr << "  all ND2 formats via the 'nd2' library." << std::endl;
        return {};
    }

    if (first_magic != ND2_CHUNK_MAGIC) {
        std::cerr << "\nERROR: Cannot read ND2 file: " << path << std::endl;
        std::cerr << "  Unrecognized file format (invalid chunk magic)." << std::endl;
        return {};
    }

    // Read chunk name and verify it's the file signature
    uint32_t sig_name_len = le_u32(first_hdr + 4);
    std::vector<char> sig_name(sig_name_len);
    file.read(sig_name.data(), sig_name_len);
    if (sig_name_len < 32 || std::memcmp(sig_name.data(), ND2_FILE_SIGNATURE, 32) != 0) {
        std::cerr << "\nERROR: Cannot read ND2 file: " << path << std::endl;
        std::cerr << "  Missing ND2 file signature." << std::endl;
        return {};
    }

    // Step 2: Read chunk map location from last 40 bytes
    // Format: 32-byte signature ("ND2 CHUNK MAP SIGNATURE 0000001!") + 8-byte offset
    file.seekg(-40, std::ios::end);
    uint8_t tail[40];
    file.read(reinterpret_cast<char*>(tail), 40);
    if (std::memcmp(tail, ND2_CHUNKMAP_SIGNATURE, 32) != 0) {
        std::cerr << "ND2 chunk map signature not found: " << path << std::endl;
        return {};
    }
    uint64_t chunkmap_offset = le_u64(tail + 32);

    // Step 3: Read chunk map data
    auto map_data = nd2_read_chunk_data(file, chunkmap_offset);
    if (map_data.empty()) {
        std::cerr << "Failed to read ND2 chunk map: " << path << std::endl;
        return {};
    }

    // Step 4: Parse chunk map entries
    // Format: chunk names delimited by '!' (not null), followed by 16 bytes (uint64 offset + uint64 size)
    struct ChunkEntry { uint64_t offset; uint64_t size; };
    std::map<std::string, ChunkEntry> chunks;
    size_t pos = 0;
    size_t map_len = map_data.size();
    while (pos < map_len) {
        // Find next '!' to get chunk name
        size_t excl = pos;
        while (excl < map_len && map_data[excl] != '!') excl++;
        if (excl >= map_len) break;
        excl++; // include the '!'

        std::string name(reinterpret_cast<const char*>(map_data.data() + pos), excl - pos);

        // Check for end marker
        if (name == ND2_CHUNKMAP_SIGNATURE) break;

        if (excl + 16 > map_len) break;
        ChunkEntry entry;
        entry.offset = le_u64(map_data.data() + excl);
        entry.size   = le_u64(map_data.data() + excl + 8);
        chunks[name] = entry;
        pos = excl + 16;
    }

    // Step 5: Read ImageAttributesLV! metadata
    auto attr_it = chunks.find("ImageAttributesLV!");
    if (attr_it == chunks.end()) {
        std::cerr << "ND2 file missing ImageAttributesLV! chunk: " << path << std::endl;
        return {};
    }

    auto attr_data = nd2_read_chunk_data(file, attr_it->second.offset);
    if (attr_data.empty()) {
        std::cerr << "Failed to read ND2 attributes: " << path << std::endl;
        return {};
    }

    uint32_t ui_width = 0, ui_height = 0, ui_bpc = 16, ui_comp = 1, ui_seq_count = 0;
    uint32_t ui_compression = 2;
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiWidth", ui_width);
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiHeight", ui_height);
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiBpcInMemory", ui_bpc);
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiComp", ui_comp);
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiSequenceCount", ui_seq_count);
    nd2_find_uint32(attr_data.data(), attr_data.size(), "uiCompression", ui_compression);

    if (ui_width == 0 || ui_height == 0) {
        std::cerr << "ND2 file has zero dimensions: " << path << std::endl;
        return {};
    }

    if (ui_compression == 1) {
        std::cerr << "\nERROR: Cannot read ND2 file: " << path << std::endl;
        std::cerr << "  This file uses lossy (JPEG2000) compression," << std::endl;
        std::cerr << "  which is not supported by FreeTrace C++." << std::endl;
        std::cerr << "  Please re-export the file from NIS-Elements as uncompressed ND2 or TIFF." << std::endl;
        std::cerr << "  Alternatively, use the Python version of FreeTrace which supports" << std::endl;
        std::cerr << "  all ND2 formats via the 'nd2' library." << std::endl;
        return {};
    }

    if (ui_seq_count == 0) {
        for (auto& kv : chunks)
            if (kv.first.find("ImageDataSeq|") == 0) ui_seq_count++;
    }

    width = static_cast<int>(ui_width);
    height = static_cast<int>(ui_height);
    nb_frames = static_cast<int>(ui_seq_count);

    if (nb_frames == 0) {
        std::cerr << "ND2 file has 0 frames: " << path << std::endl;
        return {};
    }
    if (shape_only) return {};

    // Step 6: Read image data from ImageDataSeq|N! chunks
    size_t bytes_per_pixel = ui_bpc / 8;
    size_t pixels_per_frame = static_cast<size_t>(ui_width) * ui_height;
    size_t channel_count = ui_comp > 0 ? ui_comp : 1;

    if (!video_fits_in_memory(nb_frames, height, width)) {
        nb_frames = height = width = 0;
        return {};
    }
    std::vector<float> data(static_cast<size_t>(nb_frames) * height * width);

    for (int n = 0; n < nb_frames; ++n) {
        std::string seq_key = "ImageDataSeq|" + std::to_string(n) + "!";
        auto seq_it = chunks.find(seq_key);
        if (seq_it == chunks.end()) {
            std::cerr << "ND2 missing frame " << n << " (" << seq_key << "): " << path << std::endl;
            return {};
        }

        auto raw = nd2_read_chunk_data(file, seq_it->second.offset);
        if (raw.empty()) {
            std::cerr << "ND2 failed to read frame " << n << ": " << path << std::endl;
            return {};
        }

        // Skip 8-byte timestamp at start
        size_t pixel_offset = 8;
        size_t expected_bytes = pixels_per_frame * channel_count * bytes_per_pixel;
        if (pixel_offset + expected_bytes > raw.size()) {
            pixel_offset = 0;
            if (expected_bytes > raw.size()) {
                std::cerr << "ND2 frame " << n << " data too small: " << path << std::endl;
                return {};
            }
        }

        const uint8_t* px = raw.data() + pixel_offset;
        int base = n * height * width;

        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                size_t pixel_idx = static_cast<size_t>(r) * width + c;
                size_t interleaved_idx = pixel_idx * channel_count;
                float v = 0.0f;
                if (bytes_per_pixel == 2) {
                    const uint8_t* p = px + interleaved_idx * 2;
                    v = static_cast<float>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
                } else if (bytes_per_pixel == 1) {
                    v = static_cast<float>(px[interleaved_idx]);
                } else if (bytes_per_pixel == 4) {
                    const uint8_t* p = px + interleaved_idx * 4;
                    float fv;
                    std::memcpy(&fv, p, 4);
                    v = fv;
                }
                data[base + r * width + c] = v;
            }
        }
    }

    file.close();

    // Normalization matching Python read_tif
    int total = nb_frames * height * width;
    float s_min = data[0], s_max = data[0];
    bool only_numbers = std::isfinite(data[0]);
    for (int i = 1; i < total; ++i) {
        s_min = std::min(s_min, data[i]);
        s_max = std::max(s_max, data[i]);
        only_numbers = only_numbers && std::isfinite(data[i]);
    }
    if (!only_numbers) {
        say_not_only_numbers();
        nb_frames = height = width = 0;
        return {};
    }
    float range = s_max - s_min;
    if (range > 0.0f)
        for (int i = 0; i < total; ++i)
            data[i] = (data[i] - s_min) / range;

    if (params) { // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
        params->s_min = s_min;
        params->frame_max_raw.resize(nb_frames);
    }

    int frame_size = height * width;
    for (int n = 0; n < nb_frames; ++n) {
        int base = n * frame_size;
        float fmax = 0.0f;
        for (int i = 0; i < frame_size; ++i)
            fmax = std::max(fmax, data[base + i]);
        if (params)
            params->frame_max_raw[n] = fmax * range + s_min;
        if (fmax > 0.0f)
            for (int i = 0; i < frame_size; ++i)
                data[base + i] /= fmax;
    }

    return data;
}

std::vector<float> read_nd2(const std::string& path, int& nb_frames, int& height, int& width,
                              NormalizationParams* params) {
    return read_nd2_file(path, nb_frames, height, width, params, false);
}

// ============================================================
// Unified image reader — dispatches by file extension
// ============================================================

static std::string get_extension(const std::string& path) {
    auto dot = path.rfind('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot);
    for (auto& c : ext) c = std::tolower(static_cast<unsigned char>(c));
    return ext;
}

std::vector<float> read_image(const std::string& path, int& nb_frames, int& height, int& width, // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
                                NormalizationParams* params) {
    std::string ext = get_extension(path);
    if (ext == ".nd2") {
        return read_nd2(path, nb_frames, height, width, params);
    } else if (ext == ".tif" || ext == ".tiff") {
        return read_tiff(path, nb_frames, height, width, params);
    } else {
        std::cerr << "Unsupported file format: " << ext << std::endl;
        std::cerr << "Supported formats: .tif, .tiff, .nd2" << std::endl;
        nb_frames = height = width = 0;
        return {};
    }
}

int video_negative_values(const std::string& path) {
    // Used when a video is tracked without having been localized in the same run (track mode): the pixels are
    // looked at frame by frame, without holding the video in the memory, until a negative value is met.
    std::string ext = get_extension(path);
    if (ext != ".tif" && ext != ".tiff") return -1;
#ifdef USE_LIBTIFF
    TIFFSetWarningHandler(nullptr);
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    if (!tif) return -1;
    int answer = 0;
    do {
        uint32_t w = 0, h = 0;
        uint16_t bits = 8, format = SAMPLEFORMAT_UINT;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format);
        // the kinds of values that read_tiff_file() reads as numbers that can be negative
        const bool can_be_negative = (bits == 8 && format == SAMPLEFORMAT_INT) || (bits == 16 && format != SAMPLEFORMAT_UINT)
                                     || ((bits == 32 || bits == 64) && (format == SAMPLEFORMAT_INT || format == SAMPLEFORMAT_IEEEFP));
        if (!can_be_negative) break;       // the frames of a video are all of one kind (read_tiff_file() refuses the others)
        if (TIFFIsTiled(tif)) { answer = -1; break; }
        const tmsize_t line_bytes = TIFFScanlineSize(tif);
        if (line_bytes < static_cast<tmsize_t>(w) * static_cast<tmsize_t>(bits / 8)) { answer = -1; break; }
        std::vector<uint8_t> buf(line_bytes);
        for (uint32_t r = 0; r < h && answer == 0; ++r) {
            if (TIFFReadScanline(tif, buf.data(), r) < 0) { answer = -1; break; }
            for (uint32_t c = 0; c < w; ++c) {
                double v = 0.0;
                if (bits == 8) v = static_cast<int8_t>(buf[c]);
                else if (bits == 16) v = reinterpret_cast<int16_t*>(buf.data())[c];
                else if (bits == 32) v = (format == SAMPLEFORMAT_IEEEFP) ? static_cast<double>(reinterpret_cast<float*>(buf.data())[c])
                                                                           : static_cast<double>(reinterpret_cast<int32_t*>(buf.data())[c]);
                else if (bits == 64) v = (format == SAMPLEFORMAT_IEEEFP) ? reinterpret_cast<double*>(buf.data())[c]
                                                                           : static_cast<double>(reinterpret_cast<int64_t*>(buf.data())[c]);
                if (v < 0.0) { answer = 1; break; }              // the raw value, as read_tiff_file() looks at it
            }
        }
    } while (answer == 0 && TIFFReadDirectory(tif));
    TIFFClose(tif);
    return answer;
#else
    return -1;
#endif
}

bool read_image_shape(const std::string& path, int& nb_frames, int& height, int& width) {
    nb_frames = height = width = 0;
    std::string ext = get_extension(path);
    if (ext == ".nd2") {
        read_nd2_file(path, nb_frames, height, width, nullptr, true);
    } else if (ext == ".tif" || ext == ".tiff") {
        read_tiff_file(path, nb_frames, height, width, nullptr, true);
    } else {
        std::cerr << "Unsupported file format: " << ext << std::endl;
        std::cerr << "Supported formats: .tif, .tiff, .nd2" << std::endl;
    }
    if (nb_frames > 0 && height > 0 && width > 0) return true;
    nb_frames = height = width = 0;
    return false;
}

// ============================================================
// CSV output
// ============================================================

// Opens a result file for writing. When the memory runs out inside the opening itself, the file may already have been
// created (or emptied): an empty file is then taken away again before the error goes on, so that no empty result
// file is left. (A file of an earlier run that the opening has not touched yet is not empty, and stays.)
static void open_result_file(std::ofstream& stream, const std::string& path) {
    try {
        stream.open(path);
    } catch (const std::bad_alloc&) {
        // (the size is read with stat(): it asks for no memory, which is what has just run out)
        try { stream.close(); } catch (...) {}
#ifdef _WIN32
        struct _stat file_info;
        if (_stat(path.c_str(), &file_info) == 0 && file_info.st_size == 0) std::remove(path.c_str());
#else
        struct stat file_info;
        if (stat(path.c_str(), &file_info) == 0 && file_info.st_size == 0) std::remove(path.c_str());
#endif
        throw;
    }
}

bool write_localization_csv( // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-23
    const std::string& output_path,
    const LocalizationResult& result,
    int frame_offset,
    const NormalizationParams* params
) {
    std::string filepath = output_path + "_loc.csv";
    errno = 0;
    std::ofstream ofs;
    open_result_file(ofs, filepath);
    if (!ofs.is_open()) {
        if (errno == ENOMEM)
            std::cerr << "ERROR: Not enough memory (RAM) to write the localization file '" << filepath << "'." << std::endl;
        else
            std::cerr << "ERROR: Cannot write localization file '" << filepath << "'. "
                      << "Please check that the output drive is accessible and you have write permission." << std::endl;
        return false;
    }
    // From here on the file exists. If it cannot be written in full (the drive is full, the memory runs out), it is
    // taken away again: a cut-short file must not stay.
    struct Unfinished {
        std::ofstream& stream;
        const std::string& path;
        bool done;
        ~Unfinished() {
            if (!done) {
                stream.close();
                std::remove(path.c_str());
            }
        }
    } unfinished{ofs, filepath, false};
    ofs << std::setprecision(15);  // Match Python's full float precision output
    // From the sub-pixel fit: intensity = A + B (the peak of the fitted spot), amp = A (amplitude of the Gaussian),
    // bg_fit = B (background under the spot), noise_sd (standard deviation of the noise of the fit).
    // With params they are written in camera units, as bg_median is: a level v of the normalised frame becomes
    // v * (frame_max_raw[frame] - s_min) + s_min, an amplitude or a noise value v * (frame_max_raw[frame] - s_min).
    // bg_median = annulus median (raw ADU); bg_var = annulus pop. variance (ddof=0, ADU^2, mean-centred); // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
    // integrated_flux = sum(raw window) - n_pixels * bg_median (raw ADU, no capture correction)
    ofs << "frame,x,y,z,xvar,yvar,rho,intensity,window_size,bg_median,bg_var,integrated_flux,amp,bg_fit,noise_sd\n";
    const bool has_bg = !result.bg_stats.empty();
    const bool have_norm_params = (params != nullptr) && (params->frame_max_raw.size() == result.coords.size());
    if (params != nullptr && !have_norm_params)
        std::cerr << "WARNING: the raw scale of the frames is not known (image reader without it): intensity, amp, "
                  << "bg_fit and noise_sd are written in the units of the normalised frame, not in camera units."
                  << std::endl;
    for (int frame = 0; frame < static_cast<int>(result.coords.size()); ++frame) {
        double scale = 1.0, level = 0.0;
        if (have_norm_params) {
            const float frame_scale = params->frame_max_raw[frame] - params->s_min;   // as compute_background_stats
            scale = frame_scale;
            level = params->s_min;
        }
        for (int p = 0; p < static_cast<int>(result.coords[frame].size()); ++p) {
            auto& pos = result.coords[frame][p];
            auto& info = result.infos[frame][p];
            auto& pdf = result.pdfs[frame][p];
            int ws = static_cast<int>(std::sqrt(static_cast<float>(pdf.size())));
            const double amp = info[3], bg_fit = info[4], noise_sd = info[5];
            const double intensity = (amp + bg_fit) * scale + level;
            // x/y swap as in Python version
            ofs << (frame + 1 + frame_offset) << ","
                << pos[1] << "," << pos[0] << "," << pos[2] << ","
                << info[0] << "," << info[1] << "," << info[2] << ","
                << intensity << "," << ws;
            float bg_median = std::numeric_limits<float>::quiet_NaN();
            float bg_var = std::numeric_limits<float>::quiet_NaN();
            float flux = std::numeric_limits<float>::quiet_NaN();
            if (has_bg
                && frame < static_cast<int>(result.bg_stats.size())
                && p < static_cast<int>(result.bg_stats[frame].size())) {
                bg_median = result.bg_stats[frame][p][0];
                bg_var = result.bg_stats[frame][p][1];
                flux = result.bg_stats[frame][p][2];
            }
            ofs << "," << bg_median << "," << bg_var << "," << flux
                << "," << amp * scale << "," << bg_fit * scale + level << "," << noise_sd * scale << "\n";
        }
    }
    ofs.flush();
    if (!ofs.good()) {
        std::cerr << "ERROR: Write failed for '" << filepath << "'. "
                  << "The output drive may have run out of space or become inaccessible." << std::endl;
        return false;
    }
    unfinished.done = true;
    return true;
}

// ============================================================
// Background estimation
// ============================================================

BackgroundResult compute_background(
    const std::vector<float>& imgs, int nb_imgs, int rows, int cols,
    const std::vector<WinParams>& window_sizes, float alpha
) {
    std::vector<float> bg_means(nb_imgs, 0.0f);
    std::vector<float> bg_stds(nb_imgs, 0.0f);

    if (USE_GPU) { // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
        // GPU path: histogram-based background estimation in CUDA kernel
        gpu::compute_background_gpu(imgs, nb_imgs, rows, cols, bg_means.data(), bg_stds.data());
    } else { // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
        // CPU path — match Python GPU gpu_module.background() exactly
        int pixel_count = rows * cols;

        // Pre-quantize all frames
        std::vector<std::vector<double>> all_bg_val(nb_imgs, std::vector<double>(pixel_count));
        std::vector<std::vector<int>> all_bg_ibin(nb_imgs, std::vector<int>(pixel_count));
        for (int n = 0; n < nb_imgs; ++n) {
            int base = n * pixel_count;
            double fmax_d = 0.0;
            for (int i = 0; i < pixel_count; ++i)
                fmax_d = std::max(fmax_d, (double)imgs[base + i]);
            if (fmax_d <= 0.0) fmax_d = 1.0;
            for (int i = 0; i < pixel_count; ++i) {
                float normed_f = imgs[base + i] / static_cast<float>(fmax_d);
                int ival = static_cast<int>(static_cast<uint8_t>(normed_f * 100.0f));
                all_bg_val[n][i] = ival / 100.0;
                all_bg_ibin[n][i] = ival;
            }
        }

        // Per-frame state: post_mask, mode_val, mask_std
        std::vector<std::vector<int>> all_post_mask(nb_imgs);
        std::vector<double> all_mode_val(nb_imgs, 0.0);
        std::vector<double> all_mask_std(nb_imgs, 0.0);
        for (int n = 0; n < nb_imgs; ++n) {
            all_post_mask[n].resize(pixel_count);
            std::iota(all_post_mask[n].begin(), all_post_mask[n].end(), 0);
        }

        // 3 iterations matching Python GPU gpu_module.background()
        for (int iter = 0; iter < 3; ++iter) {
            // Step 1: histogram + mode per frame
            for (int n = 0; n < nb_imgs; ++n) {
                auto& post_mask = all_post_mask[n];
                auto& bg_val = all_bg_val[n];
                auto& bg_ibin = all_bg_ibin[n];
                if (post_mask.empty()) continue;

                int max_ival = 0;
                for (int idx : post_mask)
                    max_ival = std::max(max_ival, bg_ibin[idx]);
                int nb_bins = std::max(1, max_ival);

                std::vector<int> hist(nb_bins, 0);
                for (int idx : post_mask) {
                    int b = bg_ibin[idx];
                    if (b > 0 && bg_val[idx] < b * 0.01) b--;
                    if (b >= nb_bins) b = nb_bins - 1;
                    hist[b]++;
                }
                int mode_bin = 0, mode_count = 0;
                for (int b = 0; b < nb_bins; ++b) {
                    if (hist[b] > mode_count) { mode_count = hist[b]; mode_bin = b; }
                }
                all_mode_val[n] = mode_bin * 0.01 + 0.005;
            }

            // Step 2: per-frame std from masked values (every iteration) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
            for (int n = 0; n < nb_imgs; ++n) {
                auto& post_mask = all_post_mask[n];
                auto& bg_val = all_bg_val[n];
                if (post_mask.empty()) { all_mask_std[n] = 0.0; continue; }
                double sum = 0.0, sum2 = 0.0;
                for (int idx : post_mask) { sum += bg_val[idx]; sum2 += bg_val[idx] * bg_val[idx]; }
                double mean_tmp = sum / post_mask.size();
                all_mask_std[n] = std::sqrt(std::max(0.0, sum2 / post_mask.size() - mean_tmp * mean_tmp));
            } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

            // Step 3: rebuild masks
            for (int n = 0; n < nb_imgs; ++n) {
                auto& bg_val = all_bg_val[n];
                double lo = all_mode_val[n] - 3.0 * all_mask_std[n];
                double hi = all_mode_val[n] + 3.0 * all_mask_std[n];
                std::vector<int> new_mask;
                for (int i = 0; i < pixel_count; ++i)
                    if (bg_val[i] > lo && bg_val[i] < hi)
                        new_mask.push_back(i);
                all_post_mask[n] = std::move(new_mask);
            }
        }

        // Final: compute mean/std from final mask
        for (int n = 0; n < nb_imgs; ++n) {
            auto& post_mask = all_post_mask[n];
            auto& bg_val = all_bg_val[n];
            if (!post_mask.empty()) {
                double sum = 0.0, sum2 = 0.0;
                for (int idx : post_mask) { sum += bg_val[idx]; sum2 += bg_val[idx] * bg_val[idx]; }
                double mean_d = sum / post_mask.size();
                bg_means[n] = static_cast<float>(mean_d);
                bg_stds[n] = static_cast<float>(std::sqrt(std::max(0.0, sum2 / post_mask.size() - mean_d * mean_d)));
            }
        }
    } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

    BackgroundResult result;
    for (auto& ws : window_sizes) {
        int area = ws.w * ws.h;
        std::vector<float> bg(nb_imgs * area);
        for (int n = 0; n < nb_imgs; ++n)
            for (int i = 0; i < area; ++i)
                bg[n * area + i] = bg_means[n];
        result.bgs[ws.w] = std::move(bg);
    }

    result.thresholds.resize(nb_imgs);
    for (int n = 0; n < nb_imgs; ++n) {
        float t = (bg_stds[n] > 0) ? 1.0f / (bg_means[n] * bg_means[n] / (bg_stds[n] * bg_stds[n])) * 2.0f : 1.0f;
        t = std::max(t, 1.0f);
        if (std::isnan(t)) t = 1.0f;
        result.thresholds[n] = t * alpha;
    }

    return result;
}

// ============================================================
// Gaussian PSF
// ============================================================

Image2D gauss_psf(int win_w, int win_h, float radius) {
    Image2D grid(win_h, win_w);
    float cx = win_w / 2.0f;
    float cy = win_h / 2.0f;
    float norm = std::sqrt(M_PI) * radius;

    for (int r = 0; r < win_h; ++r) {
        for (int c = 0; c < win_w; ++c) {
            float dx = (c + 0.5f) - cx;
            float dy = (r + 0.5f) - cy;
            grid.at(r, c) = std::exp(-(dx * dx + dy * dy) / (2.0f * radius * radius)) / norm;
        }
    }
    return grid;
}

Image2D gauss_psf_from_sigma(int win_w, int win_h, double psf_sigma) {
    Image2D grid(win_h, win_w);
    double cx = win_w / 2.0;
    double cy = win_h / 2.0;
    double norm = std::sqrt(M_PI) * psf_sigma;

    for (int r = 0; r < win_h; ++r) {
        for (int c = 0; c < win_w; ++c) {
            double dx = (c + 0.5) - cx;
            double dy = (r + 0.5) - cy;
            grid.at(r, c) = static_cast<float>(std::exp(-(dx * dx + dy * dy) / (2.0 * psf_sigma * psf_sigma)) / norm);
        }
    }
    return grid;
}

// ============================================================
// Region max filter (single-window, forward)
// ============================================================

std::vector<DetIndex> region_max_filter2(
    std::vector<float>& maps, int nb_imgs, int rows, int cols,
    const WinParams& window_size, const std::vector<float>& thresholds,
    int detect_range
) {
    std::vector<DetIndex> indices;
    int r_start = (detect_range == 0) ? window_size.h / 2 : detect_range;
    int c_start = (detect_range == 0) ? window_size.w / 2 : detect_range;

    for (int pass = 0; pass < 2; ++pass) {
        for (int n = 0; n < nb_imgs; ++n) {
            float thresh = thresholds[n];
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    int idx = n * rows * cols + r * cols + c;
                    if (maps[idx] <= thresh) { maps[idx] = 0.0f; continue; }

                    int r0 = std::max(0, r - r_start);
                    int r1 = std::min(rows, r + r_start + 1);
                    int c0 = std::max(0, c - c_start);
                    int c1 = std::min(cols, c + c_start + 1);

                    float local_max = 0.0f;
                    for (int ri = r0; ri < r1; ++ri)
                        for (int ci = c0; ci < c1; ++ci)
                            local_max = std::max(local_max, maps[n * rows * cols + ri * cols + ci]);

                    if (maps[idx] == local_max && maps[idx] != 0.0f) {
                        indices.push_back({n, r, c});
                        for (int ri = r0; ri < r1; ++ri)
                            for (int ci = c0; ci < c1; ++ci)
                                maps[n * rows * cols + ri * cols + ci] = 0.0f;
                    }
                }
            }
        }
    }
    return indices;
}

// ============================================================
// Region max filter (multi-window, backward) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// ============================================================

std::vector<DetIndexWin> region_max_filter_multi(
    std::vector<float>& maps,
    int nb_wins, int nb_imgs, int rows, int cols,
    const std::vector<WinParams>& window_sizes,
    const std::vector<float>& thresholds,
    int detect_range
) {
    // maps: [nb_wins][nb_imgs][rows][cols] flattened
    // thresholds: [nb_imgs * nb_wins]
    std::vector<DetIndexWin> all_indices;

    // Per-frame aggregation: collect detections from all windows, sort by score, apply NMS
    // For each frame, gather (win_idx, r, c, score)
    struct CandidateInfo { int win_idx; int r; int c; float score; };
    std::vector<std::vector<CandidateInfo>> per_frame(nb_imgs);

    for (int wi = 0; wi < nb_wins; ++wi) {
        int r_half = (detect_range == 0) ? window_sizes[wi].h / 2 : detect_range;
        int c_half = (detect_range == 0) ? window_sizes[wi].w / 2 : detect_range;

        for (int n = 0; n < nb_imgs; ++n) {
            float thresh = thresholds[n * nb_wins + wi];
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    int idx = wi * nb_imgs * rows * cols + n * rows * cols + r * cols + c;
                    if (maps[idx] <= thresh) { maps[idx] = 0.0f; continue; }

                    int r0 = std::max(0, r - r_half);
                    int r1 = std::min(rows, r + r_half + 1);
                    int c0 = std::max(0, c - c_half);
                    int c1 = std::min(cols, c + c_half + 1);

                    float local_max = 0.0f;
                    for (int ri = r0; ri < r1; ++ri)
                        for (int ci = c0; ci < c1; ++ci)
                            local_max = std::max(local_max,
                                maps[wi * nb_imgs * rows * cols + n * rows * cols + ri * cols + ci]);

                    if (maps[idx] == local_max && maps[idx] != 0.0f) {
                        per_frame[n].push_back({wi, r, c, maps[idx]});
                        // Zero out neighborhood for this window
                        for (int ri = r0; ri < r1; ++ri)
                            for (int ci = c0; ci < c1; ++ci)
                                maps[wi * nb_imgs * rows * cols + n * rows * cols + ri * cols + ci] = 0.0f;
                    }
                }
            }
        }
    }

    // NMS per frame: sort by score descending, mask overlaps
    for (int n = 0; n < nb_imgs; ++n) {
        auto& cands = per_frame[n];
        std::sort(cands.begin(), cands.end(),
                  [](const CandidateInfo& a, const CandidateInfo& b) { return a.score > b.score; });

        std::vector<std::vector<bool>> mask(rows, std::vector<bool>(cols, false));
        for (auto& cand : cands) {
            if (mask[cand.r][cand.c]) continue;
            int ext = (detect_range == 0) ? (window_sizes[cand.win_idx].w - 1) / 2 : detect_range;
            int r0 = std::max(0, cand.r - ext);
            int r1 = std::min(rows - 1, cand.r + ext);
            int c0 = std::max(0, cand.c - ext);
            int c1 = std::min(cols - 1, cand.c + ext);

            all_indices.push_back({{n, cand.r, cand.c}, window_sizes[cand.win_idx].w});
            for (int ri = r0; ri <= r1; ++ri)
                for (int ci = c0; ci <= c1; ++ci)
                    mask[ri][ci] = true;
        }
    }
    return all_indices;
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

// ============================================================
// Bivariate normal PDF (unnormalized) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// ============================================================

std::vector<float> bi_variate_normal_pdf(
    int nb_imgs, int win_w, int win_h,
    const std::vector<float>& x_var, const std::vector<float>& y_var,
    const std::vector<float>& rho, const std::vector<float>& amp
) {
    int win_area = win_w * win_h;
    std::vector<float> result(nb_imgs * win_area, 0.0f);

    for (int n = 0; n < nb_imgs; ++n) {
        float xv = x_var[n], yv = y_var[n], r = rho[n];
        float k = 1.0f - r * r;
        if (std::abs(k) < 1e-12f) k = 1e-12f;
        float sx = std::sqrt(std::abs(xv));
        float sy = std::sqrt(std::abs(yv));

        // Covariance matrix: [[xv, r*sx*sy], [r*sx*sy, yv]]
        // inv(cov) = 1/det * [[yv, -r*sx*sy], [-r*sx*sy, xv]]
        // det = xv*yv - (r*sx*sy)^2 = xv*yv*k
        float det = xv * yv * k;
        if (std::abs(det) < 1e-12f) det = 1e-12f;

        float inv00 = yv / det;
        float inv01 = -r * sx * sy / det;
        float inv11 = xv / det;

        for (int ri = 0; ri < win_h; ++ri) {
            for (int ci = 0; ci < win_w; ++ci) {
                float dx = static_cast<float>(ci - win_w / 2);
                float dy = static_cast<float>(ri - win_h / 2);
                float exponent = -0.5f * (dx * dx * inv00 + 2.0f * dx * dy * inv01 + dy * dy * inv11);
                result[n * win_area + ri * win_w + ci] = amp[n] * std::exp(exponent);
            }
        }
    }
    return result;
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

// ============================================================
// Image regression: sub-pixel fit of the detected spots (psf_fit.cpp)
// ============================================================

RegressionResult image_regression(
    std::vector<float>& imgs,
    const std::vector<float>& bgs,
    int nb_imgs, int win_w, int win_h,
    const float* p0, int repeat,
    double psf_sigma
) {
    // bgs, p0 and repeat belonged to the fit used up to version 1.6.3. They are ignored, and kept so that calls
    // written for it still compile.
    (void)bgs; (void)p0; (void)repeat;
    const int win_area = win_w * win_h;
    RegressionResult res;
    res.pdfs.assign(nb_imgs, std::vector<float>(win_area, 0.0f));
    res.xs.assign(nb_imgs, 0.0f);
    res.ys.assign(nb_imgs, 0.0f);
    res.x_vars.assign(nb_imgs, 0.0f);
    res.y_vars.assign(nb_imgs, 0.0f);
    res.amps.assign(nb_imgs, 0.0f);
    res.rhos.assign(nb_imgs, 0.0f);
    res.bgs_fit.assign(nb_imgs, 0.0f);
    res.noise_sds.assign(nb_imgs, 0.0f);
    if (nb_imgs <= 0) return res;

    // Without a PSF width: the width that goes with the window, as in Python ((window_size // 2) / 2).
    const double sigma = psf_sigma > 0.0 ? psf_sigma : (win_w / 2) / 2.0;
    // The spots are fitted in chunks, so that the model images in double precision of a batch with very many
    // spots are not all held at once. The fit of a spot does not depend on the other spots.
    const int chunk = 4096;
    std::vector<PsfFit> fits(std::min(nb_imgs, chunk));
    std::vector<double> model(fits.size() * static_cast<size_t>(win_area));
    for (int first = 0; first < nb_imgs; first += chunk) {
        const int count = std::min(chunk, nb_imgs - first);
        const float* windows = imgs.data() + static_cast<size_t>(first) * win_area;
        const bool fitted = (win_w == win_h) && fit_spots(windows, count, win_w, sigma, fits.data(), model.data());
        if (!fitted && first == 0)
            std::cerr << "ERROR: the sub-pixel fit cannot use a window of " << win_w << " x " << win_h
                      << " pixels with a PSF width of " << sigma << " (the window must be square, odd and at most"
                      << " 1001 pixels wide): no spot is localized." << std::endl;
        for (int k = 0; k < count; ++k) {
            const int i = first + k;
            const PsfFit& fit = fits[k];
            if (!fitted || fit.rejected) {
                // A spot without a credible fit is marked with -100, as before: the caller drops it.
                res.x_vars[i] = -100.0f;
                res.y_vars[i] = -100.0f;
                continue;
            }
            res.xs[i] = static_cast<float>(fit.x);
            res.ys[i] = static_cast<float>(fit.y);
            res.x_vars[i] = static_cast<float>(fit.x_var);
            res.y_vars[i] = static_cast<float>(fit.y_var);
            res.rhos[i] = static_cast<float>(fit.rho);
            res.amps[i] = static_cast<float>(fit.amp);
            res.bgs_fit[i] = static_cast<float>(fit.bg);
            res.noise_sds[i] = static_cast<float>(fit.noise_sd);
            const double* spot_model = model.data() + static_cast<size_t>(k) * win_area;
            for (int p = 0; p < win_area; ++p)
                res.pdfs[i][p] = static_cast<float>(spot_model[p]);
        }
    }
    return res;
}

// ============================================================
// Subtract PDF (deflation) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// ============================================================
// DEPRECATED (deflation): do not modify. See the note above subtract_pdf() in include/localization.h.

void subtract_pdf(
    std::vector<float>& ext_imgs,
    int nb_imgs, int ext_rows, int ext_cols,
    const std::vector<std::vector<float>>& pdfs,
    const std::vector<std::array<int, 3>>& indices,
    int win_w, int win_h,
    const std::vector<float>& bg_means,
    int extend
) {
    int half_w = (win_w - 1) / 2;
    int half_h = (win_h - 1) / 2;
    int half_ext = extend / 2;

    for (size_t i = 0; i < indices.size(); ++i) {
        int n = indices[i][0];
        int r = indices[i][1];
        int c = indices[i][2];
        float bg_val = bg_means[n];

        int r0 = r - half_h + half_ext;
        int c0 = c - half_w + half_ext;

        for (int ri = 0; ri < win_h; ++ri) {
            for (int ci = 0; ci < win_w; ++ci) {
                int er = r0 + ri;
                int ec = c0 + ci;
                if (er < 0 || er >= ext_rows || ec < 0 || ec >= ext_cols) continue;
                int ext_idx = n * ext_rows * ext_cols + er * ext_cols + ec;
                ext_imgs[ext_idx] -= pdfs[i][ri * win_w + ci];
                ext_imgs[ext_idx] = std::max(ext_imgs[ext_idx], bg_val);
            }
        }

        // Boundary smoothing around the subtracted region
        // (simplified — smooth the border of the subtracted area)
        int row_min = r0, row_max = r0 + win_h - 1;
        int col_min = c0, col_max = c0 + win_w - 1;
        if (row_min >= 0 && row_max < ext_rows && col_min >= 0 && col_max < ext_cols) {
            // Create a temporary Image2D view of this frame
            // Use the already-ported boundary_smoothing on a crop
            // For efficiency, do a simple local mean smoothing on the border pixels
            const int erase_space = 2;
            const int border_iters = 2;
            for (int iter = 0; iter < border_iters; ++iter) {
                // Top and bottom edges
                for (int ec = col_min; ec <= col_max; ++ec) {
                    for (int edge_r : {row_min, row_max}) {
                        int er0 = std::max(0, edge_r - erase_space);
                        int er1 = std::min(ext_rows - 1, edge_r + erase_space);
                        int ec0 = std::max(0, ec - erase_space);
                        int ec1 = std::min(ext_cols - 1, ec + erase_space);
                        float sum = 0; int cnt = 0;
                        for (int rr = er0; rr <= er1; ++rr)
                            for (int cc = ec0; cc <= ec1; ++cc) {
                                sum += ext_imgs[n * ext_rows * ext_cols + rr * ext_cols + cc];
                                cnt++;
                            }
                        ext_imgs[n * ext_rows * ext_cols + edge_r * ext_cols + ec] = sum / cnt;
                    }
                }
                // Left and right edges
                for (int er = row_min; er <= row_max; ++er) {
                    for (int edge_c : {col_min, col_max}) {
                        int er0 = std::max(0, er - erase_space);
                        int er1 = std::min(ext_rows - 1, er + erase_space);
                        int ec0 = std::max(0, edge_c - erase_space);
                        int ec1 = std::min(ext_cols - 1, edge_c + erase_space);
                        float sum = 0; int cnt = 0;
                        for (int rr = er0; rr <= er1; ++rr)
                            for (int cc = ec0; cc <= ec1; ++cc) {
                                sum += ext_imgs[n * ext_rows * ext_cols + rr * ext_cols + cc];
                                cnt++;
                            }
                        ext_imgs[n * ext_rows * ext_cols + er * ext_cols + edge_c] = sum / cnt;
                    }
                }
            }
        }
    }
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

// ============================================================
// Parameter generation
// ============================================================

int window_from_psf_sigma(double psf_sigma) {
    // Size of the sliding window (odd number of pixels) that contains a PSF of the given width.
    return std::max(5, 2 * static_cast<int>(std::ceil(PSF_WINDOW_SIGMAS * psf_sigma)) + 1);
}

static void params_gen(int win_s,
    std::vector<WinParams>& single_ws, std::vector<float>& single_rad,
    std::vector<WinParams>& multi_ws, std::vector<float>& multi_rad,
    double psf_sigma = 0.0
) {
    if (win_s < 5) win_s = 5;
    if (win_s % 2 == 0) win_s += 1;

    single_ws = {{win_s, win_s}};
    multi_ws = {{win_s - 2, win_s - 2}, {win_s, win_s}, {win_s + 2, win_s + 2}};
    single_rad.clear();
    for (auto& ws : single_ws) single_rad.push_back((ws.w / 2) / 2.0f);
    multi_rad.clear();
    for (auto& ws : multi_ws) multi_rad.push_back((ws.w / 2) / 2.0f);
    // PSF width given by the user: the template has this width, it does not follow the window size.
    if (psf_sigma > 0.0)
        for (auto& r : single_rad) r = static_cast<float>(psf_sigma);
}

// ============================================================
// Local background statistics per spot // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
// Builds residual = raw - sum(fitted PSFs) per frame, extracts annulus stats per spot.
// Pure additive: existing fields (coords, pdfs, infos) are not modified.
// ============================================================

void compute_background_stats(
    LocalizationResult& result,
    const std::vector<float>& imgs,
    int nb_imgs, int rows, int cols,
    const NormalizationParams& params  // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
) {
    constexpr int R_BG = 6;             // half-window for annulus (13x13 patch)
    constexpr int R_SIGNAL = 3;         // central exclusion radius
    constexpr int R_SIGNAL_SQ = R_SIGNAL * R_SIGNAL;
    const float NaN = std::numeric_limits<float>::quiet_NaN();

    // De-normalisation: scale[f] = frame_max_raw[f] - s_min
    // bg_median_raw = bg_median_norm * scale + s_min
    // bg_var_raw    = bg_var_norm * scale^2
    // flux_raw      = flux_norm * scale
    const bool have_norm_params = (static_cast<int>(params.frame_max_raw.size()) == nb_imgs);

    result.bg_stats.assign(nb_imgs, {});

    for (int f = 0; f < nb_imgs; ++f) {
        if (f >= static_cast<int>(result.coords.size())) break;
        int n_spots = static_cast<int>(result.coords[f].size());
        if (n_spots == 0) continue;

        // ---- 1. Build residual frame = raw - sum(pure PSFs) ----
        const float* raw_frame = imgs.data() + static_cast<size_t>(f) * rows * cols;
        std::vector<float> residual(static_cast<size_t>(rows) * cols);
        std::copy(raw_frame, raw_frame + static_cast<size_t>(rows) * cols, residual.begin());

        for (int i = 0; i < n_spots; ++i) {
            float yc_sub = result.coords[f][i][0];   // pos[0] = row (image y)
            float xc_sub = result.coords[f][i][1];   // pos[1] = col (image x)
            float xv = result.infos[f][i][0];
            float yv = result.infos[f][i][1];
            float rho = result.infos[f][i][2];
            float amp = result.infos[f][i][3];

            // Skip spots without a valid fit (xvar/yvar not above 0)
            if (!(xv > 0.0f) || !(yv > 0.0f)) continue;

            int ws_pdf = static_cast<int>(std::sqrt(static_cast<float>(result.pdfs[f][i].size())));
            if (ws_pdf <= 0) continue;
            int half = ws_pdf / 2;
            int cy = static_cast<int>(std::round(yc_sub));
            int cx = static_cast<int>(std::round(xc_sub));

            // Same coefficients as bi_variate_normal_pdf (L809-823)
            float k_cov = 1.0f - rho * rho;
            if (std::abs(k_cov) < 1e-12f) k_cov = 1e-12f;
            float det = xv * yv * k_cov;
            if (std::abs(det) < 1e-12f) det = 1e-12f;
            float sx = std::sqrt(std::abs(xv));
            float sy = std::sqrt(std::abs(yv));
            float inv00 = yv / det;
            float inv01 = -rho * sx * sy / det;
            float inv11 = xv / det;

            for (int dy = -half; dy <= half; ++dy) {
                int rr = cy + dy;
                if (rr < 0 || rr >= rows) continue;
                for (int dx = -half; dx <= half; ++dx) {
                    int cc = cx + dx;
                    if (cc < 0 || cc >= cols) continue;
                    float fdx = static_cast<float>(dx);
                    float fdy = static_cast<float>(dy);
                    float exponent = -0.5f * (fdx * fdx * inv00
                                              + 2.0f * fdx * fdy * inv01
                                              + fdy * fdy * inv11);
                    float psf = amp * std::exp(exponent);
                    residual[static_cast<size_t>(rr) * cols + cc] -= psf;
                }
            }
        }

        // ---- 2. Per-spot annulus stats from residual + flux from raw ----
        result.bg_stats[f].resize(n_spots);
        std::vector<float> annulus;
        annulus.reserve((2 * R_BG + 1) * (2 * R_BG + 1));

        for (int i = 0; i < n_spots; ++i) {
            float xv = result.infos[f][i][0];
            float yv = result.infos[f][i][1];
            if (!(xv > 0.0f) || !(yv > 0.0f)) {
                result.bg_stats[f][i] = {NaN, NaN, NaN};
                continue;
            }

            float yc_sub = result.coords[f][i][0];
            float xc_sub = result.coords[f][i][1];
            int cy = static_cast<int>(std::round(yc_sub));
            int cx = static_cast<int>(std::round(xc_sub));

            // Annulus pixels (residual frame, central R_SIGNAL disk excluded)
            annulus.clear();
            for (int dy = -R_BG; dy <= R_BG; ++dy) {
                int rr = cy + dy;
                if (rr < 0 || rr >= rows) continue;
                for (int dx = -R_BG; dx <= R_BG; ++dx) {
                    int r2 = dx * dx + dy * dy;
                    if (r2 <= R_SIGNAL_SQ) continue;
                    int cc = cx + dx;
                    if (cc < 0 || cc >= cols) continue;
                    annulus.push_back(residual[static_cast<size_t>(rr) * cols + cc]);
                }
            }

            if (annulus.size() < 10) {
                result.bg_stats[f][i] = {NaN, NaN, NaN};
                continue;
            }

            // bg_median = median of annulus (sort and take middle)
            std::sort(annulus.begin(), annulus.end());
            size_t n = annulus.size();
            float bg_median;
            if (n % 2 == 1) {
                bg_median = annulus[n / 2];
            } else {
                bg_median = 0.5f * (annulus[n / 2 - 1] + annulus[n / 2]);
            }

            // bg_var = population variance (ddof=0) centred at the MEAN of annulus
            // (matches numpy.var default; standard form for the Thompson-Mortensen CRLB).
            double sum = 0.0;
            for (float v : annulus) sum += v;
            double mean = sum / static_cast<double>(n);
            double ssq = 0.0;
            for (float v : annulus) {
                double d = static_cast<double>(v) - mean;
                ssq += d * d;
            }
            float bg_var = static_cast<float>(ssq / static_cast<double>(n));

            // integrated_flux = sum(raw window) - n_pixels * bg_median
            int ws_pdf = static_cast<int>(std::sqrt(static_cast<float>(result.pdfs[f][i].size())));
            int half = ws_pdf / 2;
            double flux_sum = 0.0;
            int flux_n = 0;
            for (int dy = -half; dy <= half; ++dy) {
                int rr = cy + dy;
                if (rr < 0 || rr >= rows) continue;
                for (int dx = -half; dx <= half; ++dx) {
                    int cc = cx + dx;
                    if (cc < 0 || cc >= cols) continue;
                    flux_sum += static_cast<double>(raw_frame[static_cast<size_t>(rr) * cols + cc]);
                    flux_n += 1;
                }
            }
            float integrated_flux = static_cast<float>(
                flux_sum - static_cast<double>(flux_n) * static_cast<double>(bg_median));

            // De-normalise per-spot stats from normalised pixel space to raw ADU. // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
            // (verified equivalent to direct raw-space computation, see verify_denorm.py)
            if (have_norm_params) {
                float scale = params.frame_max_raw[f] - params.s_min;
                bg_median = bg_median * scale + params.s_min;
                bg_var = bg_var * scale * scale;
                integrated_flux = integrated_flux * scale;
            }

            result.bg_stats[f][i] = {bg_median, bg_var, integrated_flux};
        }
    }
}

// ============================================================
// Core localization (forward + backward) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// ============================================================

LocalizationResult localize(
    const std::vector<float>& imgs, int nb_imgs, int rows, int cols,
    int window_size, float threshold_alpha, int shift,
    int deflation_loop_backward,
    NumpyRNG* external_rng,
    double psf_sigma
) {
    // Generate window params
    std::vector<WinParams> single_ws, multi_ws;
    std::vector<float> single_rad, multi_rad;
    params_gen(window_size, single_ws, single_rad, multi_ws, multi_rad, psf_sigma);

    // Compute background
    std::vector<WinParams> all_ws = single_ws;
    all_ws.insert(all_ws.end(), multi_ws.begin(), multi_ws.end());
    auto bg_result = compute_background(imgs, nb_imgs, rows, cols, all_ws, threshold_alpha);

    // Generate Gaussian PSFs
    std::vector<Image2D> forward_grids, backward_grids;
    for (size_t i = 0; i < single_ws.size(); ++i)
        forward_grids.push_back(psf_sigma > 0.0 ? gauss_psf_from_sigma(single_ws[i].w, single_ws[i].h, psf_sigma)
                                                : gauss_psf(single_ws[i].w, single_ws[i].h, single_rad[i]));
    for (size_t i = 0; i < multi_ws.size(); ++i)
        backward_grids.push_back(gauss_psf(multi_ws[i].w, multi_ws[i].h, multi_rad[i]));

    int extend = multi_ws.back().w * 4;
    int ext_rows = rows + extend;
    int ext_cols = cols + extend;
    int half_ext = extend / 2;

    // Create extended images with zero padding
    std::vector<float> ext_imgs(nb_imgs * ext_rows * ext_cols, 0.0f);
    for (int n = 0; n < nb_imgs; ++n)
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                ext_imgs[n * ext_rows * ext_cols + (r + half_ext) * ext_cols + (c + half_ext)] =
                    imgs[n * rows * cols + r * cols + c];

    // Add block noise to borders // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    add_block_noise(ext_imgs, nb_imgs, ext_rows, ext_cols, extend, external_rng);

    // DEBUG: dump ext_imgs for specific frame // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
    if (std::getenv("FREETRACE_DEBUG_LOC")) {
        static int ext_batch_idx = 0;
        if (ext_batch_idx == 3 && nb_imgs > 53) {
            int lf = 53;
            std::string p = "/tmp/freetrace_debug_cpp_ext_f353.bin";
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&ext_imgs[lf * ext_rows * ext_cols]),
                      ext_rows * ext_cols * sizeof(float));
            std::cout << "Saved ext_imgs batch3 frame53 to " << p << std::endl;
        }
        ext_batch_idx++;
    } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

    // Background means (per-frame scalar)
    auto& bg_vec = bg_result.bgs[multi_ws[0].w];
    std::vector<float> bg_means(nb_imgs);
    for (int n = 0; n < nb_imgs; ++n)
        bg_means[n] = bg_vec[n * multi_ws[0].w * multi_ws[0].h]; // all same per frame

    // DEBUG: dump bg_means and thresholds // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
    if (std::getenv("FREETRACE_DEBUG_LOC")) {
        static int bg_batch_idx = 0;
        std::cout << std::setprecision(15);
        std::cout << "BG_BATCH " << bg_batch_idx << ": " << nb_imgs << " frames" << std::endl;
        for (int i = 0; i < nb_imgs; ++i)
            std::cout << "  f" << i << " bg_mean=" << bg_means[i] << " threshold=" << bg_result.thresholds[i] << std::endl;
        bg_batch_idx++;
    } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

    // Initial parameters of the fit used up to version 1.6.3 (passed on, no longer used)
    float p0[6] = {1.5f, 0.0f, 1.5f, 0.0f, 0.0f, 0.5f};

    // Result
    LocalizationResult result;
    result.coords.resize(nb_imgs);
    result.pdfs.resize(nb_imgs);
    result.infos.resize(nb_imgs);

    // ==============================
    // FORWARD PASS (single window) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    // ==============================
    {
        auto& ws0 = single_ws[0];
        auto& grid0 = forward_grids[0];

        // Crop images // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50
        int nb_crops = 0;
        std::vector<float> crop_imgs;
        if (USE_GPU) {
            crop_imgs = gpu::image_cropping_gpu(ext_imgs, nb_imgs, ext_rows, ext_cols,
                                                 extend, ws0.w, ws0.h, shift, nb_crops);
        } else {
            crop_imgs = image_cropping(ext_imgs, nb_imgs, ext_rows, ext_cols,
                                         extend, ws0.w, ws0.h, shift, nb_crops);
        }

        // For every sliding window: the fitted height (before negative values are set to 0) and the centre pixel
        // minus the mean of the window
        std::vector<float> i_raw, centre, g_bar;
        if (USE_GPU) {
            int sw = ws0.h * ws0.w;
            std::vector<float> gdata(sw);
            float gmean = image_mean(grid0);
            for (int i = 0; i < ws0.h; ++i)
                for (int j = 0; j < ws0.w; ++j)
                    gdata[i * ws0.w + j] = grid0.data[i * grid0.cols + j];
            gpu::window_values_gpu(crop_imgs, gdata, gmean, nb_imgs, nb_crops, sw, i_raw, centre);
            g_bar.resize(sw);
            for (int i = 0; i < sw; ++i)
                g_bar[i] = gdata[i] - gmean;
        } else {
            window_values(crop_imgs, grid0, nb_imgs, nb_crops, ws0.h, ws0.w, i_raw, centre, g_bar);
        }

        // The fitted height of every window against the noise of the image, measured from the image itself
        std::vector<float> lik = likelihood_noise(i_raw, centre, g_bar, imgs, ext_imgs, nb_imgs, rows, cols,
                                                   extend, ws0.w, shift, nb_crops, REMOVE_SINGLE);

        // Map likelihood back to image space // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50
        auto h_map = mapping(lik, nb_imgs, rows, cols, shift);

        // DEBUG: dump h_map for specific batches // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
        if (std::getenv("FREETRACE_DEBUG_LOC")) {
            static int hmap_batch_idx = 0;
            std::string p = "/tmp/freetrace_debug_cpp_hmap_batch" + std::to_string(hmap_batch_idx) + ".bin";
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(h_map.data()), nb_imgs * rows * cols * sizeof(float));
            std::cout << "Saved h_map batch" << hmap_batch_idx << " (" << nb_imgs << " frames) to " << p << std::endl;
            hmap_batch_idx++;
        } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

        // The detection threshold as the user gives it: the noise of the image is already in the likelihood
        std::vector<float> thresholds(nb_imgs, threshold_alpha);

        // Region max filter with NMS (matching Python region_max_filter) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-13
        // Step 1: Find local maxima above threshold
        int r_half = (shift == 0) ? ws0.h / 2 : shift;
        int c_half = (shift == 0) ? ws0.w / 2 : shift;
        struct CandInfo { int frame; int r; int c; float score; };
        std::vector<std::vector<CandInfo>> per_frame_cands(nb_imgs);
        // (An error cannot leave a parallel loop by itself: when the memory runs out inside one, it is noted and
        // raised again after the loop.)
        bool out_of_memory = false;

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < nb_imgs; ++n) {
            try {
                float thresh = thresholds[n];
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        int idx = n * rows * cols + r * cols + c;
                        if (h_map[idx] <= thresh) continue;

                        int r0 = std::max(0, r - r_half);
                        int r1 = std::min(rows, r + r_half + 1);
                        int c0 = std::max(0, c - c_half);
                        int c1 = std::min(cols, c + c_half + 1);

                        float local_max = 0.0f;
                        for (int ri = r0; ri < r1; ++ri)
                            for (int ci = c0; ci < c1; ++ci)
                                local_max = std::max(local_max, h_map[n * rows * cols + ri * cols + ci]);

                        if (h_map[idx] == local_max)
                            per_frame_cands[n].push_back({n, r, c, h_map[idx]});
                    }
                }
            } catch (const std::bad_alloc&) {
                #pragma omp critical(localization_out_of_memory)
                out_of_memory = true;
            }
        }
        if (out_of_memory) throw std::bad_alloc();

        // Step 2: Per-frame NMS with mask (sort by score desc, suppress overlaps) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-13
        // Matching Python: mask[row_min:row_max, col_min:col_max] = 1 (exclusive upper bound)
        std::vector<std::vector<DetIndex>> per_frame_indices(nb_imgs);
        int ext_nms = (shift == 0) ? (ws0.w - 1) / 2 : shift;

        #pragma omp parallel for schedule(static)
        for (int n = 0; n < nb_imgs; ++n) {
            try {
                auto& cands = per_frame_cands[n];
                std::sort(cands.begin(), cands.end(),
                          [](const CandInfo& a, const CandInfo& b) { return a.score > b.score; });

                std::vector<std::vector<uint8_t>> mask(rows, std::vector<uint8_t>(cols, 0));
                for (auto& cand : cands) {
                    if (mask[cand.r][cand.c] != 0) continue;
                    per_frame_indices[n].push_back({n, cand.r, cand.c});
                    int r0 = std::max(0, cand.r - ext_nms);
                    int r1 = std::min(rows - 1, cand.r + ext_nms);
                    int c0 = std::max(0, cand.c - ext_nms);
                    int c1 = std::min(cols - 1, cand.c + ext_nms);
                    for (int ri = r0; ri < r1; ++ri)
                        for (int ci = c0; ci < c1; ++ci)
                            mask[ri][ci] = 1;
                }
            } catch (const std::bad_alloc&) {
                #pragma omp critical(localization_out_of_memory)
                out_of_memory = true;
            }
        }
        if (out_of_memory) throw std::bad_alloc();
        // Merge in frame order (deterministic)
        std::vector<DetIndex> indices;
        for (int n = 0; n < nb_imgs; ++n)
            indices.insert(indices.end(), per_frame_indices[n].begin(), per_frame_indices[n].end());

        // DEBUG: dump NMS counts and positions // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15
        if (std::getenv("FREETRACE_DEBUG_LOC")) {
            static int nms_batch_idx = 0;
            std::cout << "BATCH " << nms_batch_idx << ": total=" << indices.size() << std::endl;
            for (int fn = 0; fn < nb_imgs; ++fn) {
                std::vector<std::pair<int,int>> fpos;
                for (auto& idx : indices)
                    if (idx.frame == fn) fpos.push_back({idx.row, idx.col});
                if (!fpos.empty()) {
                    std::cout << "  frame" << fn << ": " << fpos.size();
                    for (auto& p : fpos) std::cout << " (" << p.first << "," << p.second << ")";
                    std::cout << std::endl;
                }
            }
            nms_batch_idx++;
        } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-15

        if (!indices.empty()) {
            int ws = ws0.w;
            int win_area = ws * ws;

            // Gather crop images and background for detected points
            int nb_det = static_cast<int>(indices.size());
            std::vector<float> regress_imgs(nb_det * win_area);
            std::vector<float> bg_regress(nb_det * win_area);
            std::vector<int> ns(nb_det), det_rs(nb_det), det_cs(nb_det);

            int cols_per_row = cols / shift;
            if (shift == 1) cols_per_row = cols;

            for (int d = 0; d < nb_det; ++d) {
                int n = indices[d].frame;
                int r = indices[d].row;
                int c = indices[d].col;
                ns[d] = n;
                det_rs[d] = r;
                det_cs[d] = c;

                // Get the crop from crop_imgs
                int crop_idx = (r / shift) * (cols / shift) + (c / shift);
                if (crop_idx < nb_crops) {
                    for (int p = 0; p < win_area; ++p)
                        regress_imgs[d * win_area + p] = crop_imgs[n * nb_crops * win_area + crop_idx * win_area + p];
                }

                // Background for this detection
                auto& bg_for_ws = bg_result.bgs[ws];
                for (int p = 0; p < win_area; ++p)
                    bg_regress[d * win_area + p] = bg_for_ws[n * win_area + p];
            }


            // Run image regression
            auto reg = image_regression(regress_imgs, bg_regress, nb_det, ws, ws, p0, 5, psf_sigma);

            // Filter errors and collect valid results
            std::vector<int> err_indices;
            for (int d = 0; d < nb_det; ++d) {
                if (reg.x_vars[d] < 0 || reg.y_vars[d] < 0 ||
                    reg.x_vars[d] > 3 * ws || reg.y_vars[d] > 3 * ws ||
                    reg.rhos[d] > 1 || reg.rhos[d] < -1)
                    err_indices.push_back(d);
            }

            // Collect valid detections
            std::vector<std::array<int, 3>> del_indices;
            for (int d = 0; d < nb_det; ++d) {
                if (std::find(err_indices.begin(), err_indices.end(), d) != err_indices.end())
                    continue;

                int n = ns[d];
                float r_f = det_rs[d] + reg.ys[d];
                float c_f = det_cs[d] + reg.xs[d];
                if (r_f <= -1 || r_f >= rows || c_f <= -1 || c_f >= cols)
                    continue;

                float x_coord = std::max(0.0f, std::min(r_f, static_cast<float>(rows - 1)));
                float y_coord = std::max(0.0f, std::min(c_f, static_cast<float>(cols - 1)));
                float z_coord = 0.0f;

                result.coords[n].push_back({x_coord, y_coord, z_coord});
                result.pdfs[n].push_back(reg.pdfs[d]);
                result.infos[n].push_back({reg.x_vars[d], reg.y_vars[d], reg.rhos[d], reg.amps[d],
                                           reg.bgs_fit[d], reg.noise_sds[d]});

                // Collect indices for deflation
                del_indices.push_back({n,
                    static_cast<int>(std::round(det_rs[d] + reg.ys[d])),
                    static_cast<int>(std::round(det_cs[d] + reg.xs[d]))});
            }

            // Deflation: subtract fitted PSFs from extended images
            // DEPRECATED (deflation): the subtracted images are used only by the backward (deflation) pass.
            if (!del_indices.empty()) {
                // Gather pdfs for valid detections only
                std::vector<std::vector<float>> valid_pdfs;
                int valid_idx = 0;
                for (int d = 0; d < nb_det; ++d) {
                    if (std::find(err_indices.begin(), err_indices.end(), d) != err_indices.end())
                        continue;
                    int n = ns[d];
                    float r_f = det_rs[d] + reg.ys[d];
                    float c_f = det_cs[d] + reg.xs[d];
                    if (r_f <= -1 || r_f >= rows || c_f <= -1 || c_f >= cols)
                        continue;
                    valid_pdfs.push_back(reg.pdfs[d]);
                }
                subtract_pdf(ext_imgs, nb_imgs, ext_rows, ext_cols,
                             valid_pdfs, del_indices, ws, ws, bg_means, extend);
            }
        }
    }

    // ==============================
    // BACKWARD PASS (multi-window) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    // ==============================
    // DEPRECATED (deflation): this backward pass is skipped when deflation_loop_backward is 0.
    // See the note above subtract_pdf() in include/localization.h.
    for (int df_loop = 0; df_loop < deflation_loop_backward; ++df_loop) {
        int nb_multi = static_cast<int>(multi_ws.size());

        // Compute likelihood maps for each backward window size
        // h_maps: [nb_multi][nb_imgs * rows * cols]
        std::vector<std::vector<float>> h_maps(nb_multi);

        for (int wi = 0; wi < nb_multi; ++wi) {
            auto& ws = multi_ws[wi];
            auto& grid = backward_grids[wi];

            int nb_crops = 0; // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50
            std::vector<float> crop_imgs;
            if (USE_GPU) {
                crop_imgs = gpu::image_cropping_gpu(ext_imgs, nb_imgs, ext_rows, ext_cols,
                                                     extend, ws.w, ws.h, shift, nb_crops);
            } else {
                crop_imgs = image_cropping(ext_imgs, nb_imgs, ext_rows, ext_cols,
                                             extend, ws.w, ws.h, shift, nb_crops);
            }

            std::vector<float> bg_sq_sums(nb_imgs);
            for (int n = 0; n < nb_imgs; ++n)
                bg_sq_sums[n] = ws.w * ws.h * bg_means[n] * bg_means[n];

            std::vector<float> lik;
            if (USE_GPU) {
                int sw = ws.h * ws.w;
                std::vector<float> gdata(sw);
                float gmean = image_mean(grid);
                for (int i = 0; i < ws.h; ++i)
                    for (int j = 0; j < ws.w; ++j)
                        gdata[i * ws.w + j] = grid.data[i * grid.cols + j];
                lik = gpu::likelihood_gpu(crop_imgs, gdata, gmean, bg_sq_sums, bg_means,
                                           nb_imgs, nb_crops, sw);
            } else {
                lik = likelihood(crop_imgs, grid, bg_sq_sums, bg_means,
                                  nb_imgs, nb_crops, ws.h, ws.w);
            }

            auto h_map = mapping(lik, nb_imgs, rows, cols, shift); // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-12 20:50

            // Scale by window area ratio (as in Python)
            float scale = static_cast<float>(multi_ws[0].w * multi_ws[0].w) /
                          static_cast<float>(ws.w * ws.w);
            for (auto& v : h_map) v *= scale;

            h_maps[wi] = std::move(h_map);
        }

        // Run region_max_filter2 per window size (backward pass)
        // Then do multi-scale selection + regression
        for (int wi = nb_multi - 1; wi >= 0; --wi) {
            auto& ws = multi_ws[wi];
            auto indices = region_max_filter2(h_maps[wi], nb_imgs, rows, cols,
                                              ws, bg_result.thresholds, shift);

            if (indices.empty()) continue;

            int win = ws.w;
            int win_area = win * win;
            int nb_det = static_cast<int>(indices.size());

            // Extract regression images from extended_imgs
            std::vector<float> regress_imgs(nb_det * win_area);
            std::vector<float> bg_regress(nb_det * win_area);

            for (int d = 0; d < nb_det; ++d) {
                int n = indices[d].frame;
                int r = indices[d].row + half_ext;
                int c = indices[d].col + half_ext;

                int r0 = r - (win - 1) / 2;
                int c0 = c - (win - 1) / 2;

                for (int ri = 0; ri < win; ++ri)
                    for (int ci = 0; ci < win; ++ci) {
                        int er = r0 + ri, ec = c0 + ci;
                        if (er >= 0 && er < ext_rows && ec >= 0 && ec < ext_cols)
                            regress_imgs[d * win_area + ri * win + ci] =
                                ext_imgs[n * ext_rows * ext_cols + er * ext_cols + ec];
                    }

                auto& bg_for_ws = bg_result.bgs[win];
                for (int p = 0; p < win_area; ++p)
                    bg_regress[d * win_area + p] = bg_for_ws[n * win_area + p];
            }

            // Regression
            float p0_back[6] = {1.5f, 0.0f, 1.5f, 0.0f, 0.0f, 0.5f};
            auto reg = image_regression(regress_imgs, bg_regress, nb_det, win, win, p0_back, 5);

            // Collect valid results
            std::vector<std::array<int, 3>> del_indices;
            std::vector<std::vector<float>> valid_pdfs;

            for (int d = 0; d < nb_det; ++d) {
                if (reg.x_vars[d] < 0 || reg.y_vars[d] < 0 ||
                    reg.x_vars[d] > 3 * win || reg.y_vars[d] > 3 * win ||
                    reg.rhos[d] > 1 || reg.rhos[d] < -1)
                    continue;

                int n = indices[d].frame;
                float r_f = indices[d].row + reg.ys[d];
                float c_f = indices[d].col + reg.xs[d];
                if (r_f <= -1 || r_f >= rows || c_f <= -1 || c_f >= cols)
                    continue;

                float x_coord = std::max(0.0f, std::min(r_f, static_cast<float>(rows - 1)));
                float y_coord = std::max(0.0f, std::min(c_f, static_cast<float>(cols - 1)));

                result.coords[n].push_back({x_coord, y_coord, 0.0f});
                result.pdfs[n].push_back(reg.pdfs[d]);
                result.infos[n].push_back({reg.x_vars[d], reg.y_vars[d], reg.rhos[d], reg.amps[d]});

                del_indices.push_back({n,
                    static_cast<int>(std::round(indices[d].row + reg.ys[d])),
                    static_cast<int>(std::round(indices[d].col + reg.xs[d]))});
                valid_pdfs.push_back(reg.pdfs[d]);
            }

            // Deflation
            if (!del_indices.empty() && df_loop < deflation_loop_backward - 1) {
                subtract_pdf(ext_imgs, nb_imgs, ext_rows, ext_cols,
                             valid_pdfs, del_indices, win, win, bg_means, 0);
            }
        }
    }

    return result;
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

// ============================================================
// Top-level run
// ============================================================

// ============================================================
// Interferometric videos
// ============================================================
// The spots of such a video are bright OR dark on a background near zero, and a particle can change its sign from
// frame to frame. The detection and the fit look for bright spots only, and they are not changed: run() hands them
// the frames twice, as they are (bright spots) and with their sign flipped (the dark spots then show as bright
// ones). What follows is the post-processing of the two results: the spots that the detection sees only because of
// something of the other sign beside them are taken out (remove_shadows(), then median_check()).
// (Python: Localization.py, same names.)

static const double SHADOW_SHARE = 0.5;    // see remove_shadows()
static const double SHADOW_CLEAR = 12.0;   // see remove_shadows()
static const double MEDIAN_SHARE = 0.5;    // see median_check()

// The fit results of the sweep on the flipped frames, expressed in the frames as they are. The frames are scaled to
// 0..1 and the flipped frame is 1 - frame: a spot fitted there as B' + A' g(x, y) is (1 - B') - A' g(x, y) in the
// frame as it is. Its amplitude is -A' (a dark spot has a negative amplitude), its background 1 - B'.
static void dark_spots_to_original(LocalizationResult& dark) {
    for (auto& frame_infos : dark.infos) {
        for (auto& info : frame_infos) {
            info[3] = -info[3];
            info[4] = 1.0f - info[4];
        }
    }
}

// The fitted Gaussian of a spot, with height 1, at the pixel (pixel_row, pixel_col) (x = column, y = row, as in the fit).
static inline double fitted_gaussian(double pixel_row, double pixel_col, double row, double col,
                                     double x_var, double y_var, double rho) {
    const double dx = pixel_col - col;
    const double dy = pixel_row - row;
    const double k = std::max(1.0 - rho * rho, 1e-12);
    return std::exp(-(dx * dx / x_var + dy * dy / y_var - 2.0 * rho * dx * dy / std::sqrt(x_var * y_var)) / (2.0 * k));
}

// The height of `shape` that best matches `values` when a constant level is fitted together with it (least squares):
// sum((values - their mean) x (shape - its mean)) / sum((shape - its mean)^2), and that last sum in `norm` (with
// noise of standard deviation s in every pixel, the standard error of the height is s / sqrt(norm)). False when the
// shape is flat over these pixels.
static bool matched_height(const std::vector<double>& values, const std::vector<double>& shape, double& height,
                           double& norm) {
    const size_t n = values.size();
    if (n == 0) return false;
    double mean_values = 0.0, mean_shape = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mean_values += values[i];
        mean_shape += shape[i];
    }
    mean_values /= static_cast<double>(n);
    mean_shape /= static_cast<double>(n);
    double product = 0.0;
    norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double centred = shape[i] - mean_shape;
        norm += centred * centred;
        product += (values[i] - mean_values) * centred;
    }
    if (!(norm > 0.0)) return false;
    height = product / norm;
    return true;
}

// The median of the values (an even number of them: the mean of the two in the middle, as numpy.median). The values
// are reordered.
static double median_of(std::vector<double>& values) {
    const size_t n = values.size();
    if (n == 0) return 0.0;
    std::nth_element(values.begin(), values.begin() + n / 2, values.end());
    double median = values[n / 2];
    if (n % 2 == 0) {
        const double below = *std::max_element(values.begin(), values.begin() + n / 2);
        median = (below + median) / 2.0;
    }
    return median;
}

// How much a matched height really scatters in this frame. The height of the PSF template is read (as matched_height
// does) on the windows of a tiling of the frame, one window beside the other from the top left corner; returned:
// their robust standard deviation, 1.4826 x the median distance from their median (the windows that hold a spot do
// not count), and sum((template - its mean)^2) in template_norm. Read this way the value also holds when the noise of
// neighbouring pixels is linked (a smoothed or enlarged video), where a noise read from the differences between
// neighbouring pixels is far too small. 0 when the frame holds fewer than 16 such windows.
static double height_scatter(const float* frame, int height, int width, int half,
                             const std::vector<double>& psf_template, double& template_norm) {
    const int w = 2 * half + 1;
    const size_t n = static_cast<size_t>(w) * w;
    double mean_template = 0.0;
    for (size_t k = 0; k < n; ++k) mean_template += psf_template[k];
    mean_template /= static_cast<double>(n);
    template_norm = 0.0;
    for (size_t k = 0; k < n; ++k) template_norm += (psf_template[k] - mean_template) * (psf_template[k] - mean_template);
    if (height < w || width < w) return 0.0;
    std::vector<double> heights;
    for (int r0 = 0; r0 + w <= height; r0 += w) {
        for (int c0 = 0; c0 + w <= width; c0 += w) {
            double mean_values = 0.0;
            for (int r = 0; r < w; ++r)
                for (int c = 0; c < w; ++c) mean_values += frame[static_cast<size_t>(r0 + r) * width + c0 + c];
            mean_values /= static_cast<double>(n);
            double product = 0.0;
            for (int r = 0; r < w; ++r)
                for (int c = 0; c < w; ++c)
                    product += (frame[static_cast<size_t>(r0 + r) * width + c0 + c] - mean_values)
                               * (psf_template[static_cast<size_t>(r) * w + c] - mean_template);
            heights.push_back(product / template_norm);
        }
    }
    if (heights.size() < 16) return 0.0;
    const double middle = median_of(heights);
    for (double& value : heights) value = std::abs(value - middle);
    return 1.4826 * median_of(heights);
}

// The spots of one frame that are shadows (1 = shadow). See remove_shadows(). left_over: working memory.
static std::vector<char> shadows_of_frame(const float* frame, int height, int width,
                                          const std::vector<std::array<float, 3>>& coords,
                                          const std::vector<std::array<float, 6>>& infos,
                                          int half, const std::vector<double>& psf_template, double share,
                                          double clear, std::vector<double>& left_over) {
    const int n = static_cast<int>(coords.size());
    const int w = 2 * half + 1;
    std::vector<char> shadow(n, 0), bright(n, 0), valid(n, 0), kept(n, 0);
    std::vector<double> rows(n), cols(n), x_var(n), y_var(n), rho(n), amp(n), width_of(n), reach(n), strength(n, 0.0);
    std::vector<int> centre_row(n), centre_col(n), row_a(n), row_b(n), col_a(n), col_b(n);
    for (int i = 0; i < n; ++i) {
        rows[i] = coords[i][0];
        cols[i] = coords[i][1];
        x_var[i] = infos[i][0];
        y_var[i] = infos[i][1];
        rho[i] = infos[i][2];
        amp[i] = infos[i][3];
        bright[i] = amp[i] >= 0.0;
        valid[i] = x_var[i] > 0.0 && y_var[i] > 0.0 && amp[i] != 0.0;
        width_of[i] = valid[i] ? std::sqrt(std::max(x_var[i], y_var[i])) : 0.0;
        // the pixel a spot lies in: the nearest whole number, a half going up (the same in the Python version)
        centre_row[i] = static_cast<int>(std::floor(rows[i] + 0.5));
        centre_col[i] = static_cast<int>(std::floor(cols[i] + 0.5));
        row_a[i] = std::max(0, centre_row[i] - half);
        row_b[i] = std::min(height, centre_row[i] + half + 1);
        col_a[i] = std::max(0, centre_col[i] - half);
        col_b[i] = std::min(width, centre_col[i] + half + 1);
        // how far the Gaussian of a spot can be felt in the window of another one
        reach[i] = half * std::sqrt(2.0) + 5.0 * width_of[i] + 1.0;
    }

    // 1. the order: by the height of the PSF found in the frame at the place of each spot (what the detection saw)
    std::vector<double> values, shape;
    for (int i = 0; i < n; ++i) {
        if (!(row_a[i] < row_b[i] && col_a[i] < col_b[i])) continue;
        values.clear();
        shape.clear();
        for (int r = row_a[i]; r < row_b[i]; ++r) {
            for (int c = col_a[i]; c < col_b[i]; ++c) {
                values.push_back(frame[static_cast<size_t>(r) * width + c]);
                shape.push_back(psf_template[static_cast<size_t>(r - (centre_row[i] - half)) * w + (c - (centre_col[i] - half))]);
            }
        }
        double found = 0.0, norm = 0.0;
        if (matched_height(values, shape, found, norm)) strength[i] = std::abs(found);
    }
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return strength[a] > strength[b]; });

    // 2. from the strongest to the weakest: test, then subtract the spots that are kept
    const size_t frame_size = static_cast<size_t>(height) * width;
    left_over.resize(frame_size);                    // the frame minus the Gaussians of the spots kept so far
    for (size_t k = 0; k < frame_size; ++k) left_over[k] = frame[k];
    double scatter = -1.0, template_norm = 0.0;      // of a matched height in this frame: read when first needed
    for (int i : order) {
        double subtracted_height = amp[i];
        if (valid[i] && row_a[i] < row_b[i] && col_a[i] < col_b[i]) {
            bool close_by = false;
            for (int j = 0; j < n && !close_by; ++j) {
                close_by = kept[j] && bright[j] != bright[i]
                       && std::hypot(rows[j] - rows[i], cols[j] - cols[i]) <= reach[j];
            }
            if (close_by) {
                values.clear();
                shape.clear();
                for (int r = row_a[i]; r < row_b[i]; ++r) {
                    for (int c = col_a[i]; c < col_b[i]; ++c) {
                        values.push_back(left_over[static_cast<size_t>(r) * width + c]);
                        shape.push_back(fitted_gaussian(r, c, rows[i], cols[i], x_var[i], y_var[i], rho[i]));
                    }
                }
                double left = 0.0, norm = 0.0;
                if (matched_height(values, shape, left, norm) && left / amp[i] < share) {
                    // Less than `share` of the fitted amplitude is left. The spot is kept all the same when what is
                    // left of it stands clearly above the noise: its fitted amplitude was too large (the fit had the
                    // stronger spot in its window), but its own Gaussian is in the frame.
                    if (scatter < 0.0) scatter = height_scatter(frame, height, width, half, psf_template, template_norm);
                    const double sign = amp[i] >= 0.0 ? 1.0 : -1.0;
                    // (the scatter is that of the PSF template: brought to the shape of this spot)
                    if (scatter > 0.0 && left * sign >= clear * scatter * std::sqrt(template_norm / norm)) {
                        subtracted_height = left;    // ... and it is subtracted with the height that is there
                    } else {
                        shadow[i] = 1;
                        continue;
                    }
                }
            }
        }
        if (valid[i]) {
            const int box = static_cast<int>(std::ceil(5.0 * width_of[i])) + 1;
            const int ra = std::max(0, centre_row[i] - box), rb = std::min(height, centre_row[i] + box + 1);
            const int ca = std::max(0, centre_col[i] - box), cb = std::min(width, centre_col[i] + box + 1);
            for (int r = ra; r < rb; ++r) {
                for (int c = ca; c < cb; ++c) {
                    left_over[static_cast<size_t>(r) * width + c] -=
                        subtracted_height * fitted_gaussian(r, c, rows[i], cols[i], x_var[i], y_var[i], rho[i]);
                }
            }
            kept[i] = 1;
        }
    }
    return shadow;
}

// Takes out the shadows of the spots of an interferometric video.
//
// The detection compares each window with its own mean. Around a spot it therefore sees a weak spot of the OPPOSITE
// sign: the spot sits at the edge of the windows around it and lifts their mean. In an ordinary video these shadows
// are dark and are never looked for; here the other sweep finds them. Two or three spots of the same sign close
// together add their shadows, and the shadow of a spot wider than the PSF lies farther out.
//
// The rule, frame by frame (only frames that hold spots of both signs):
//   1. The spots are gone through from the strongest to the weakest. 'Strongest' = the height of the PSF found in
//      the frame at the place of the spot (what the detection saw), not the fitted amplitude: the fit of a shadow
//      can give a large amplitude that is not in the frame.
//   2. A spot that has a stronger KEPT spot of the OTHER sign near it is tested: the Gaussians of all the spots kept
//      so far are subtracted from the frame, and what is left is matched with the spot's own fitted Gaussian on the
//      window around it (least squares, with a constant level). A real spot keeps its own Gaussian in the frame; a
//      shadow has nothing of its own. The spot is kept when
//        - at least `share` (half) of its fitted amplitude is left, or
//        - what is left stands clearly above the noise: at least `clear` (12) standard errors of that height. The
//          standard error is read from the frame itself (how much the height of the PSF scatters over the windows of
//          a tiling of the frame), so it also holds for smoothed or enlarged videos. This is for a spot whose fit
//          had the stronger spot in its window and gave an amplitude several times too large.
//      Otherwise it is a shadow and is taken out.
//   3. A spot that is kept is subtracted for the tests of the weaker ones (with its fitted amplitude; with the height
//      that was left when it was kept by the second condition). A spot that is taken out is not.
// A spot with no stronger kept spot of the other sign near it is never tested: it stays.
//
// Known limits (measured on simulated frames, see the report of the 1.6.4 update):
//   - a real spot that lies on the shadow of a much stronger spot of the other sign (about 4 to 6 PSF widths from it)
//     is taken out with the shadow when it is both weaker than the shadow and below the 12 standard errors;
//   - two strong spots of opposite sign closer than about 5 PSF widths are fitted badly, and a false spot can stay
//     beside them;
//   - a shadow is taken out only when what casts it was itself localized. Shadows of things that are not localized
//     stay: a single very bright or very dark pixel (100 noise sd or more), a spot cut by the frame edge that the
//     detection missed, edges and steep steps of the background.
//
// images: the frames as they are (scaled to 0..1, not flipped), result.coords.size() frames of height x width.
// Returns the number of spots taken out. (Python: Localization.remove_shadows, the same arithmetic.)
static int remove_shadows(LocalizationResult& result, const std::vector<float>& images, int height, int width,
                          int window, double psf_sigma, double share, double clear) {
    const int half = window / 2;
    const int w = 2 * half + 1;
    std::vector<double> psf_template(static_cast<size_t>(w) * w);
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            psf_template[static_cast<size_t>(dr + half) * w + (dc + half)] =
                std::exp(-(static_cast<double>(dr) * dr + static_cast<double>(dc) * dc) / (2.0 * psf_sigma * psf_sigma));
        }
    }
    const size_t frame_size = static_cast<size_t>(height) * width;
    std::vector<double> left_over;
    int removed = 0;
    for (size_t f = 0; f < result.coords.size(); ++f) {
        const size_t n = result.coords[f].size();
        if (n < 2 || (f + 1) * frame_size > images.size()) continue;
        bool any_bright = false, any_dark = false;
        for (const auto& info : result.infos[f]) {
            if (info[3] >= 0.0f) any_bright = true;
            else any_dark = true;
        }
        if (!any_bright || !any_dark) continue;
        const std::vector<char> shadow = shadows_of_frame(images.data() + f * frame_size, height, width,
                                                          result.coords[f], result.infos[f], half, psf_template,
                                                          share, clear, left_over);
        size_t out = 0;
        for (size_t i = 0; i < n; ++i) {
            if (shadow[i]) { ++removed; continue; }
            if (out != i) {
                result.coords[f][out] = result.coords[f][i];
                result.pdfs[f][out] = std::move(result.pdfs[f][i]);
                result.infos[f][out] = result.infos[f][i];
            }
            ++out;
        }
        result.coords[f].resize(out);
        result.pdfs[f].resize(out);
        result.infos[f].resize(out);
    }
    return removed;
}

// The z that a detection threshold stands for: the detection takes a window when
// (n / 2) log(1 + z^2 / (n DETECTION_SCALE)) is above the threshold (noise_map), n = pixels of the window.
static double threshold_z(double threshold, double window_pixels) {
    return std::sqrt(window_pixels * DETECTION_SCALE * (std::exp(2.0 * threshold / window_pixels) - 1.0));
}

// Robust standard deviation of the noise of one pixel of a frame, from the differences between neighbouring pixels
// (down and across together): 1.4826 x their median size / sqrt(2). Spots and a slowly changing background do not
// count. Too small when the noise of neighbouring pixels is linked. sizes: working memory.
static double pixel_noise(const float* frame, int height, int width, std::vector<double>& sizes) {
    sizes.clear();
    for (int r = 0; r + 1 < height; ++r)
        for (int c = 0; c < width; ++c)
            sizes.push_back(std::abs(static_cast<double>(frame[static_cast<size_t>(r + 1) * width + c])
                                     - static_cast<double>(frame[static_cast<size_t>(r) * width + c])));
    for (int r = 0; r < height; ++r)
        for (int c = 0; c + 1 < width; ++c)
            sizes.push_back(std::abs(static_cast<double>(frame[static_cast<size_t>(r) * width + c + 1])
                                     - static_cast<double>(frame[static_cast<size_t>(r) * width + c])));
    if (sizes.empty()) return 0.0;
    return 1.4826 * median_of(sizes) / std::sqrt(2.0);
}

// The spots of one frame that do not pass the median check (1 = taken out). See median_check(). sizes, box_values:
// working memory.
static std::vector<char> fails_median_check(const float* frame, int height, int width,
                                            const std::vector<std::array<float, 3>>& coords,
                                            const std::vector<std::array<float, 6>>& infos,
                                            int half, const std::vector<double>& psf_template, double z_of_threshold,
                                            double share, std::vector<double>& sizes, std::vector<double>& box_values) {
    const int n = static_cast<int>(coords.size());
    const int w = 2 * half + 1;
    std::vector<char> gone(n, 0);
    // the standard error of a height of the PSF in this frame: the smaller of the two readings; a reading of 0 is no
    // reading (too few windows for the scatter; for the pixel noise, a frame of whole numbers with little noise,
    // where more than half of the neighbouring pixels are equal) and the other one is used alone
    double template_norm = 0.0;
    const double scatter = height_scatter(frame, height, width, half, psf_template, template_norm);
    const double from_pixels = template_norm > 0.0 ? pixel_noise(frame, height, width, sizes) / std::sqrt(template_norm) : 0.0;
    const double error = (scatter > 0.0 && from_pixels > 0.0) ? std::min(scatter, from_pixels) : std::max(scatter, from_pixels);
    if (!(error > 0.0)) return gone;                 // a frame without noise: nothing to compare with
    const double limit = share * z_of_threshold * error;
    const int box = 2 * half;
    for (int i = 0; i < n; ++i) {
        // the pixel a spot lies in: the nearest whole number, a half going up (as in shadows_of_frame)
        const int r0 = static_cast<int>(std::floor(static_cast<double>(coords[i][0]) + 0.5));
        const int c0 = static_cast<int>(std::floor(static_cast<double>(coords[i][1]) + 0.5));
        const int ra = std::max(0, r0 - half), rb = std::min(height, r0 + half + 1);
        const int ca = std::max(0, c0 - half), cb = std::min(width, c0 + half + 1);
        if (ra >= rb || ca >= cb) continue;
        box_values.clear();
        for (int r = std::max(0, r0 - box); r < std::min(height, r0 + box + 1); ++r)
            for (int c = std::max(0, c0 - box); c < std::min(width, c0 + box + 1); ++c)
                box_values.push_back(frame[static_cast<size_t>(r) * width + c]);
        const double base = median_of(box_values);
        double product = 0.0, norm = 0.0;
        for (int r = ra; r < rb; ++r) {
            for (int c = ca; c < cb; ++c) {
                const double part = psf_template[static_cast<size_t>(r - (r0 - half)) * w + (c - (c0 - half))];
                product += (static_cast<double>(frame[static_cast<size_t>(r) * width + c]) - base) * part;
                norm += part * part;
            }
        }
        const double found = product / norm;
        const double sign = infos[i][3] >= 0.0f ? 1.0 : -1.0;
        if (found * sign < limit) gone[i] = 1;
    }
    return gone;
}

// Takes out the spots of an interferometric video that have nothing of their own in the frame.
//
// The detection compares each window with its own MEAN. Something of the other sign at the edge of the window (a
// spot, a step or a slope of the background) moves that mean, and the middle of the window then looks like a spot
// although nothing is there. remove_shadows() takes such a spot out when what causes it was itself localized; this
// check needs no neighbour. It asks every spot again, with a base that such a thing does not move: the MEDIAN of the
// pixels around it.
//
// Per spot: the height of the PSF at the place of the spot, read in the frame against the median of a box of twice
// the window (side 4 x half + 1 px) as the base:
//     height = sum((window - median of the box) x PSF) / sum(PSF^2), in the sign of the spot.
// The spot is kept when this height is at least `share` (half) of the weakest height the detection takes at the
// threshold of the run: (z of the threshold) x (standard error of a height of the PSF in this frame). The standard
// error is read from the frame in two ways and the smaller is used: the scatter of the height of the PSF over a
// tiling of the frame (height_scatter: right when the noise of neighbouring pixels is linked, too large when the
// frame is crowded with strong spots), and the noise of neighbouring pixels / sqrt(sum((PSF - its mean)^2))
// (pixel_noise: right in a crowded frame, too small with linked noise). When one of the two reads 0 the other is
// used alone. A spot seen by the detection only because its window mean was moved has a height near zero here; a
// real spot keeps about its own height.
//
// Every spot of every frame is asked, after remove_shadows(). A frame without noise is left as it is.
//
// Known limits (measured on simulated frames, see the report of the 1.6.4 update):
//   - a real weak spot that sits on a wide structure of the other sign (several PSF widths wide) can be taken out;
//   - a false spot that has light of its own stays: a second localization of a real spot, a detection of noise;
//   - in the middle of several strong spots of one sign that fill most of the box, the median itself is moved.
//
// images: the frames as they are (scaled to 0..1, not flipped), result.coords.size() frames of height x width.
// Returns the number of spots taken out. (Python: Localization.median_check, the same arithmetic.)
static int median_check(LocalizationResult& result, const std::vector<float>& images, int height, int width,
                        int window, double psf_sigma, double threshold, double share) {
    const int half = window / 2;
    const int w = 2 * half + 1;
    std::vector<double> psf_template(static_cast<size_t>(w) * w);
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            psf_template[static_cast<size_t>(dr + half) * w + (dc + half)] =
                std::exp(-(static_cast<double>(dr) * dr + static_cast<double>(dc) * dc) / (2.0 * psf_sigma * psf_sigma));
        }
    }
    const double z_of_threshold = threshold_z(threshold, static_cast<double>(w) * w);
    const size_t frame_size = static_cast<size_t>(height) * width;
    std::vector<double> sizes, box_values;
    int removed = 0;
    for (size_t f = 0; f < result.coords.size(); ++f) {
        const size_t n = result.coords[f].size();
        if (n < 1 || (f + 1) * frame_size > images.size()) continue;
        const std::vector<char> gone = fails_median_check(images.data() + f * frame_size, height, width,
                                                          result.coords[f], result.infos[f], half, psf_template,
                                                          z_of_threshold, share, sizes, box_values);
        size_t out = 0;
        for (size_t i = 0; i < n; ++i) {
            if (gone[i]) { ++removed; continue; }
            if (out != i) {
                result.coords[f][out] = result.coords[f][i];
                result.pdfs[f][out] = std::move(result.pdfs[f][i]);
                result.infos[f][out] = result.infos[f][i];
            }
            ++out;
        }
        result.coords[f].resize(out);
        result.pdfs[f].resize(out);
        result.infos[f].resize(out);
    }
    return removed;
}

// How many of these frames hold (almost) the same value in every pixel (a black or blank frame): after the frame is
// divided by its largest value and cut to steps of 0.01, as the background estimate reads it, all its pixels are
// equal. Nothing is localized in such a frame; run() says it once at the end. (Python: BLANK_FRAMES, blank_frames().)
static int count_blank_frames(const float* imgs, int nb_imgs, int rows, int cols) {
    const size_t pixel_count = static_cast<size_t>(rows) * cols;
    int blank = 0;
    for (int n = 0; n < nb_imgs; ++n) {
        const float* frame = imgs + static_cast<size_t>(n) * pixel_count;
        double largest = 0.0;
        for (size_t i = 0; i < pixel_count; ++i) largest = std::max(largest, static_cast<double>(frame[i]));
        if (largest <= 0.0) largest = 1.0;
        const uint8_t first = static_cast<uint8_t>(frame[0] / static_cast<float>(largest) * 100.0f);
        bool same = true;
        for (size_t i = 1; i < pixel_count && same; ++i)
            same = static_cast<uint8_t>(frame[i] / static_cast<float>(largest) * 100.0f) == first;
        if (same) ++blank;
    }
    return blank;
}

bool run(const std::string& input_video_path,
         const std::string& output_path,
         int window_size,
         float threshold,
         int shift,
         bool verbose,
         int batch_size,
         int first_frame,
         int num_frames,
         double psf_sigma,
         bool* interferometric_out)
{
    // The user gives the PSF width (1 standard deviation, in pixels); the sliding window is set from it.
    // If only window_size is given, the PSF width follows the window as before ((window_size / 2) / 2).
    if (psf_sigma <= 0.0 && window_size <= 0) psf_sigma = DEFAULT_PSF_SIGMA;
    if (!(psf_sigma <= MAX_PSF_SIGMA)) {
        std::cerr << "Invalid PSF width '" << psf_sigma << "': the PSF width must be a number of pixels above 0 and at most "
                  << MAX_PSF_SIGMA << " (for example 1.0)." << std::endl;
        return false;
    }
    if (psf_sigma > 0.0) window_size = window_from_psf_sigma(psf_sigma);

    try { // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-23
        std::filesystem::create_directories(output_path);
    } catch (const std::filesystem::filesystem_error& e) {
        std::cerr << "ERROR: Cannot create output directory '" << output_path << "': " << e.what() << std::endl;
        return false;
    } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-23
    keep_large_blocks_out_of_the_pools();
#ifdef _OPENMP
    {
        // The worker threads are started now, while the memory is free. When they cannot be started later, in the
        // middle of a batch, the threading library ends the program by itself.
        int started = 0;
        #pragma omp parallel reduction(+:started)
        started += 1;
        (void)started;
    }
#endif
    // GPU detection: always use GPU if available (FREETRACE_FORCE_CPU in the environment forces the CPU, for
    // comparison testing). The card is looked for, and its runtime started, BEFORE the video is read: the runtime
    // takes memory of the computer too (about 100 MB), and it ends the program by itself when it cannot get it.
    bool card_found = false;
    if (!std::getenv("FREETRACE_FORCE_CPU")) {
        card_found = gpu::is_available();
        if (card_found) gpu::warm_up();
    }

    int nb_frames, height, width;
    NormalizationParams norm_params;
    auto images = read_image(input_video_path, nb_frames, height, width, &norm_params);
    if (images.empty()) {
        std::cerr << "Failed to read: " << input_video_path << std::endl;
        return false;
    }

    // A video that holds negative values is taken as an interferometric video (see above).
    const bool interferometric = norm_params.s_min < 0.0f || norm_params.has_negative;
    if (interferometric_out) *interferometric_out = interferometric;
    if (interferometric)
        std::cerr << "This video holds negative values: it is taken as an interferometric video. Bright and dark spots "
                     "are localized: the localization runs twice, on the frames as they are and on the frames with "
                     "their sign flipped." << std::endl;

    USE_GPU = card_found;
    if (verbose) {
        std::cout << "Loaded " << nb_frames << " frames (" << height << "x" << width << ")" << std::endl;
        if (USE_GPU) {
            std::cout << "GPU detected (" << gpu::get_gpu_mem_size() << " GB free). Using CUDA acceleration." << std::endl;
        } else {
            std::cout << "No GPU detected. Running on CPU." << std::endl;
        }
    } // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14

    // Optional frame range (GUI preview).
    // The video above was read and normalised as a whole, exactly as in a full run; from here on
    // only frames [first_frame, first_frame + num_frames) are kept and localized. Normalising a
    // file that holds just these frames would use their own minimum and change the detections.
    int frame_offset = 0;
    if (num_frames > 0) {
        frame_offset = std::clamp(first_frame - 1, 0, nb_frames - 1);
        int n_keep = std::min(num_frames, nb_frames - frame_offset);
        size_t fsize = static_cast<size_t>(height) * static_cast<size_t>(width);
        images.erase(images.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(frame_offset + n_keep) * fsize),
                     images.end());
        images.erase(images.begin(),
                     images.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(frame_offset) * fsize));
        if (static_cast<int>(norm_params.frame_max_raw.size()) >= frame_offset + n_keep) {
            std::vector<float> kept(norm_params.frame_max_raw.begin() + frame_offset,
                                    norm_params.frame_max_raw.begin() + frame_offset + n_keep);
            norm_params.frame_max_raw.swap(kept);
        }
        nb_frames = n_keep;
        if (verbose)
            std::cout << "Localizing frames " << (frame_offset + 1) << "-" << (frame_offset + n_keep)
                      << " only (video normalised as a whole)." << std::endl;
    }

    // Batch size — use parameter if given, otherwise compute dynamically
    int div_q = 1;
    int index_limit_frames = 500;
    int ws2 = window_size * window_size;
    // The window really used (params_gen makes it odd and at least 5): for the memory estimate and the messages.
    int w_eff = std::max(5, window_size);
    if (w_eff % 2 == 0) w_eff += 1;
    const int step_est = std::max(1, shift);
    const double crops_est = static_cast<double>((height + step_est - 1) / step_est) * static_cast<double>((width + step_est - 1) / step_est);
    const double frame_pixels = static_cast<double>(height) * static_cast<double>(width);
    // RAM that one frame of a step needs, and what the run needs besides (see the constants at the top of the file).
    const double ram_frame = MEMORY_WINDOW_COPIES * crops_est * w_eff * w_eff * sizeof(float) + MEMORY_FRAME_BYTES_PER_PIXEL * frame_pixels;
    const double ram_fixed = MEMORY_FIXED_BYTES_PER_PIXEL * frame_pixels + MEMORY_FIXED_BYTES;
    // How many frames of a step the free RAM holds now (below 1: not even one); very many when it cannot be read.
    auto frames_in_ram = [&](double& free_ram) {
        free_ram = available_ram_bytes();
        if (!(free_ram > 0.0)) return 1e9;
        return (MEMORY_SAFETY * free_ram - ram_fixed) / ram_frame;
    };
    {
        // The buffers of one batch are indexed with int: the windows (frames x crops x window area,
        // one crop every `shift` pixels) and the padded images. Keep one batch below that limit,
        // whatever batch size was asked for.
        size_t crops = static_cast<size_t>((height + step_est - 1) / step_est) * static_cast<size_t>((width + step_est - 1) / step_est);
        size_t pad = 4 * (static_cast<size_t>(w_eff) + 2);
        size_t per_frame = std::max(crops * static_cast<size_t>(w_eff) * static_cast<size_t>(w_eff),
                                    (static_cast<size_t>(height) + pad) * (static_cast<size_t>(width) + pad));
        size_t limit = static_cast<size_t>(std::numeric_limits<int>::max()) - 1024;   // margin for the GPU launch arithmetic
        if (per_frame > limit) {
            std::cerr << "ERROR: one frame of " << height << " x " << width << " pixels with a " << w_eff << " x " << w_eff
                      << " window is too large to process. Use a smaller PSF width / window or crop the video." << std::endl;
            return false;
        }
        index_limit_frames = static_cast<int>(std::min<size_t>(limit / per_frame, 500));
    }
    // The usual number of frames per step on the CPU, within the three limits: 500, the index range, the free RAM.
    auto cpu_step = [&]() {
        int n = std::min(50, static_cast<int>(2.7 * 4194304.0 / height / width * (49.0 / ws2)));
        if (batch_size > 0) n = batch_size;
        double free_ram = 0.0;
        const double fit = frames_in_ram(free_ram);
        if (static_cast<double>(n) > fit) n = static_cast<int>(fit);
        return std::clamp(std::min(n, index_limit_frames), 1, 500);
    };
    if (USE_GPU) {
        // Estimate GPU memory per frame: ext_imgs + crops (dominant) + background raw imgs
        int ext_est = window_size;
        int ext_h = height + ext_est, ext_w = width + ext_est;
        int nb_crops_est = ((height + 1) / shift) * ((width + 1) / shift);
        size_t per_frame_crop = (size_t)nb_crops_est * ws2 * sizeof(float);
        size_t per_frame_ext = (size_t)ext_h * ext_w * sizeof(float);
        size_t per_frame_bg = (size_t)height * width * sizeof(float);
        size_t per_frame_noise = 2 * (size_t)nb_crops_est * sizeof(float);   // two values of every sliding window for the likelihood
        size_t per_frame = per_frame_crop + per_frame_ext + per_frame_bg + per_frame_noise;
        double free_mem = static_cast<double>(gpu::get_gpu_free_mem_bytes());
        memory_from_environment("FREETRACE_AVAILABLE_VRAM_MB", free_mem);
        const double on_card = MEMORY_SAFETY * free_mem / static_cast<double>(per_frame);
        if (on_card < 1.0) {
            // Not even one frame fits on the card: the CPU does the same work, more slowly.
            const auto card_text = two_sizes(per_frame / MEMORY_SAFETY, free_mem);
            std::cerr << "Not enough graphics-card memory to localize one frame of " << height << " x " << width << " pixels with a "
                      << w_eff << " x " << w_eff << " window (about " << card_text.first
                      << " of free memory needed on the card, " << card_text.second << " free): the localization runs on the CPU instead."
                      << std::endl;
            USE_GPU = false;
        } else {
            div_q = static_cast<int>(std::min(on_card, 500.0));
        }
    }
    if (!USE_GPU) div_q = std::min(50, static_cast<int>(2.7 * 4194304.0 / height / width * (49.0 / ws2)));
    if (batch_size > 0) div_q = batch_size;
    div_q = std::clamp(div_q, 1, 500);
    {
        // No more frames at once than the free RAM holds: on both paths the sliding windows of a batch are kept in
        // the RAM (for the fit), so a large graphics card does not make a large batch possible by itself.
        double free_ram = 0.0;
        const double fit = frames_in_ram(free_ram);
        if (fit < 1.0) {
            std::cerr << "ERROR: Not enough memory (RAM) to localize this video: one frame of " << height << " x " << width
                      << " pixels with a " << w_eff << " x " << w_eff << " window needs about "
                      << need_and_free((ram_frame + ram_fixed) / MEMORY_SAFETY, free_ram)
                      << ". Use a smaller PSF width, crop the video, or close other programs." << std::endl;
            return false;
        }
        if (static_cast<double>(div_q) > fit) {
            if (batch_size > 0)
                std::cerr << batch_size << " frames per step do not fit in the free memory: " << static_cast<int>(fit)
                          << " frame(s) per step are used." << std::endl;
            div_q = static_cast<int>(fit);
        }
    }
    div_q = std::max(1, std::min(div_q, index_limit_frames));

    if (verbose)
        std::cout << "Batch size: " << div_q << std::endl;

    // Process in batches, matching Python's batch loop. An ordinary video goes through the detection and the fit
    // once. An interferometric video goes through them twice: as it is (bright spots) and with the sign of its
    // frames flipped (dark spots).
    const int nb_sweeps = interferometric ? 2 : 1;
    std::vector<LocalizationResult> found(nb_sweeps);
    int frame_size = height * width;
    int nb_blank = 0;       // frames that hold the same value in every pixel (counted once, in the first sweep)

    for (int sweep_index = 0; sweep_index < nb_sweeps; ++sweep_index) {
    const bool dark = (sweep_index == 1);
    LocalizationResult& result = found[sweep_index];
    result.coords.resize(nb_frames);
    result.pdfs.resize(nb_frames);
    result.infos.resize(nb_frames);

    // Create a persistent RNG (seed=42) that carries state across batches,
    // matching Python which calls add_block_noise once for all frames. Every sweep starts from the same seed.
    NumpyRNG batch_rng(42);

    for (int batch_start = 0; batch_start < nb_frames; ) {
        int batch_end = std::min(batch_start + div_q, nb_frames);
        int batch_n = batch_end - batch_start;

        // Progress output for GUI parsing
        int loc_pct = static_cast<int>(100.0 * (static_cast<double>(sweep_index) * nb_frames + batch_end)
                                       / (static_cast<double>(nb_frames) * nb_sweeps));
        std::cerr << "PROGRESS:" << loc_pct << ":Localizing frame " << (batch_start + 1) << "-" << batch_end << " / " << nb_frames << std::endl;

        LocalizationResult batch_result;

        try {
            // the persistent RNG keeps the noise sequence continuous across batches
            std::vector<float> batch_imgs(static_cast<size_t>(batch_n) * frame_size);
            if (dark) {
                // the frames with their sign flipped (they are scaled to 0..1, so 1 - frame is on the same scale)
                for (int i = 0; i < batch_n * frame_size; ++i)
                    batch_imgs[i] = 1.0f - images[batch_start * frame_size + i];
            } else {
                for (int i = 0; i < batch_n * frame_size; ++i)
                    batch_imgs[i] = images[batch_start * frame_size + i];
            }
            batch_result = localize(batch_imgs, batch_n, height, width,
                                     window_size, threshold, shift, /*deflation_loop_backward=*/0,
                                     &batch_rng, psf_sigma);
        } catch (const std::bad_alloc&) {
            // The memory ran out although the estimate said it would hold: half the frames of this step, then the
            // CPU, and only then give up.
            release_freed_memory();
            if (batch_n > 1) {
                div_q = std::max(1, batch_n / 2);
                std::cerr << "Not enough memory for " << batch_n << " frames at once: going on with " << div_q << " frame(s) per step." << std::endl;
                continue;
            }
            if (USE_GPU) {
                USE_GPU = false;
                div_q = cpu_step();
                std::cerr << "Not enough memory for one frame with the graphics card: going on with the CPU, "
                          << div_q << " frame(s) per step." << std::endl;
                continue;
            }
            std::cerr << "ERROR: Not enough memory (RAM) to localize this video: the memory ran out while one frame of " << height
                      << " x " << width << " pixels with a " << w_eff << " x " << w_eff
                      << " window was worked on. Use a smaller PSF width, crop the video, or close other programs." << std::endl;
            return false;
        } catch (const gpu::CardError& error) {
            // The card or its driver failed for another reason than its memory: the CPU does the same work.
            if (!USE_GPU) throw;
            release_freed_memory();
            USE_GPU = false;
            div_q = cpu_step();
            std::cerr << "The graphics card reported an error (" << error.what() << "): going on with the CPU, "
                      << div_q << " frame(s) per step." << std::endl;
            continue;
        }

        // Merge results with correct frame offset
        for (int i = 0; i < batch_n; ++i) {
            int global_frame = batch_start + i;
            result.coords[global_frame] = std::move(batch_result.coords[i]);
            result.pdfs[global_frame] = std::move(batch_result.pdfs[i]);
            result.infos[global_frame] = std::move(batch_result.infos[i]);
        }
        if (!dark)
            nb_blank += count_blank_frames(images.data() + static_cast<size_t>(batch_start) * frame_size, batch_n, height, width);
        batch_start = batch_end;
        release_freed_memory();
    }
    if (dark) dark_spots_to_original(result);
    }   // sweeps

    // The spots of the two sweeps in one list per frame (bright ones first), after the two post-processing steps.
    LocalizationResult result = std::move(found[0]);
    if (interferometric) {
        size_t nb_bright = 0, nb_dark = 0;
        for (int f = 0; f < nb_frames; ++f) {
            nb_bright += result.coords[f].size();
            nb_dark += found[1].coords[f].size();
            result.coords[f].insert(result.coords[f].end(), found[1].coords[f].begin(), found[1].coords[f].end());
            result.infos[f].insert(result.infos[f].end(), found[1].infos[f].begin(), found[1].infos[f].end());
            for (auto& pdf : found[1].pdfs[f]) result.pdfs[f].push_back(std::move(pdf));
        }
        // the PSF width of the detection's template: the one given, or the one that goes with the window
        const double psf_of_template = psf_sigma > 0.0 ? psf_sigma : (w_eff / 2) / 2.0;
        const int nb_shadows = remove_shadows(result, images, height, width, w_eff, psf_of_template, SHADOW_SHARE,
                                              SHADOW_CLEAR);
        const int nb_unsupported = median_check(result, images, height, width, w_eff, psf_of_template,
                                                static_cast<double>(threshold), MEDIAN_SHARE);
        std::cerr << "Interferometric video: " << nb_bright << " bright and " << nb_dark << " dark spots found; " << nb_shadows
                  << " of them taken out as shadows of stronger spots of the other sign, " << nb_unsupported
                  << " by the median check." << std::endl;
    }
    found.clear();
    if (nb_blank > 0)
        std::cerr << nb_blank << " frame(s) hold (almost) the same value in every pixel (blank frames?): nothing is "
                  << "localized in them." << std::endl;

    if (verbose) std::cerr << std::endl; // end progress line

    // Count total detections
    int total = 0;
    for (auto& frame_coords : result.coords) total += frame_coords.size();

    if (verbose)
        std::cout << "Localization complete: " << total << " detections across "
                  << nb_frames << " frames." << std::endl;

    // Write output
    auto last_sep = input_video_path.find_last_of("/\\");
    std::string vid_fname = (last_sep != std::string::npos)
        ? input_video_path.substr(last_sep + 1) : input_video_path;
    // Strip known extensions: .tif, .tiff, .nd2. Only the NAME OF THE VIDEO is cut (as build_loc_csv_path() of
    // main.cpp does, which the tracking uses to find this file): the output folder may hold ".tif" or ".nd2" in its
    // own path, and cutting there sent the file elsewhere.
    auto tif_pos = vid_fname.find(".tif");
    if (tif_pos != std::string::npos) vid_fname = vid_fname.substr(0, tif_pos);
    auto nd2_pos = vid_fname.find(".nd2");
    if (nd2_pos != std::string::npos) vid_fname = vid_fname.substr(0, nd2_pos);
#ifdef _WIN32
    std::string loc_output = output_path + "\\" + vid_fname;
#else
    std::string loc_output = output_path + "/" + vid_fname;
#endif

    // Compute per-spot local background statistics. // Modified by Claude (claude-opus-4-7, Anthropic AI) - 2026-04-28
    // imgs is in normalised pixel space; norm_params (captured in read_image) lets us
    // de-normalise per-spot results back to raw ADU. Pure additive — only fills
    // LocalizationResult.bg_stats; does not modify coords/pdfs/infos used by tracking.
    try {
        compute_background_stats(result, images, nb_frames, height, width, norm_params);
    } catch (const std::bad_alloc&) {
        // Three optional columns: the localization itself is complete and is written without them.
        result.bg_stats.clear();
        std::cerr << "Not enough memory (RAM) for the background values of the spots: the columns bg_median, bg_var and "
                     "integrated_flux are written as nan. The localization itself is complete." << std::endl;
    }

    if (!write_localization_csv(loc_output, result, frame_offset, &norm_params)) {
        return false;
    }
    bool density_written = false;
    try {
        density_written = make_loc_depth_image(loc_output, result, /*multiplier=*/4, /*winsize=*/window_size, /*resolution=*/2);
    } catch (const std::bad_alloc&) {
        std::cerr << "The density image was not drawn: not enough memory (RAM). The localization itself is complete." << std::endl;
    }

    if (verbose)
        std::cout << "Written to " << loc_output << "_loc.csv" << (density_written ? " and _loc_2d_density.png" : "") << std::endl;

    return true; // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-23
} // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11

// ============================================================ // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
// 2D density image (matching Python make_loc_depth_image)
// ============================================================

// Matplotlib 'hot' colormap LUT (256 entries, RGB) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
static void hot_colormap(float t, uint8_t& r, uint8_t& g, uint8_t& b) {
    // t in [0, 1]
    t = std::max(0.0f, std::min(1.0f, t));
    // Red: ramps 0->1 over [0, 0.375]
    float rf = std::min(1.0f, t / 0.375f);
    // Green: ramps 0->1 over [0.375, 0.75]
    float gf = (t < 0.375f) ? 0.0f : std::min(1.0f, (t - 0.375f) / 0.375f);
    // Blue: ramps 0->1 over [0.75, 1.0]
    float bf = (t < 0.75f) ? 0.0f : (t - 0.75f) / 0.25f;
    r = static_cast<uint8_t>(rf * 255.0f);
    g = static_cast<uint8_t>(gf * 255.0f);
    b = static_cast<uint8_t>(bf * 255.0f);
}

// The picture is written row by row: row(y, buffer) fills the width x 3 bytes (red, green, blue) of row y.
#ifdef USE_LIBPNG
#include <png.h>
template <typename Row>
static bool write_png(const std::string& path, int width, int height, Row row) {
    std::vector<uint8_t> buffer(static_cast<size_t>(width) * 3);
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp) return false;
    // A picture that cannot be written in full is taken away again: half a file opens in no viewer.
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info) {
        if (png) png_destroy_write_struct(&png, nullptr);
        fclose(fp);
        std::remove(path.c_str());
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        std::remove(path.c_str());
        return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    for (int y = 0; y < height; ++y) {
        row(y, buffer.data());
        png_write_row(png, buffer.data());
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    const bool closed = (fclose(fp) == 0);      // the last bytes go to the drive here
    if (!closed) std::remove(path.c_str());
    return closed;
}
#else
// Fallback: write PPM (no dependencies)
template <typename Row>
static bool write_png(const std::string& path, int width, int height, Row row) {
    std::string ppm_path = path.substr(0, path.rfind('.')) + ".ppm";
    std::ofstream f(ppm_path, std::ios::binary);
    if (!f.is_open()) return false;
    f << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> buffer(static_cast<size_t>(width) * 3);
    for (int y = 0; y < height; ++y) {
        row(y, buffer.data());
        f.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    }
    return true;
}
#endif

// Returns true when the picture was written.
bool make_loc_depth_image(
    const std::string& output_path,
    const LocalizationResult& result,
    int multiplier, int winsize, int resolution
) {
    // The picture of an earlier run in the same folder must not stay beside the new localization file when no new
    // picture is drawn (no localization, too little memory, nothing to show): it is taken away first of all.
    const std::string png_path = output_path + "_loc_2d_density.png";
    std::remove(png_path.c_str());

    resolution = std::max(1, std::min(3, resolution));
    if (multiplier % 2 == 1) multiplier -= 1;
    winsize += multiplier * resolution;
    int cov_std = multiplier * resolution;
    int amp = 1;
    float amp_ = static_cast<float>(std::pow(10, amp));
    float margin_pixel = 2.0f * 10.0f * amp_;
    amp_ *= resolution;

    // Collect all coords (Python stores as [y_row, x_col, z]) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    std::vector<std::array<float, 3>> all_coords;
    for (auto& frame_coords : result.coords)
        for (auto& c : frame_coords)
            all_coords.push_back(c);

    if (all_coords.empty()) return false;

    // In Python: coords are [row, col, z], CSV writes x=col, y=row
    // all_coords[i] = {row, col, z} from result.coords
    // Python does: all_coords[:,1] -= x_min (col), all_coords[:,0] -= y_min (row) // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    float x_min = 1e30f, x_max = -1e30f; // x = col = [1]
    float y_min = 1e30f, y_max = -1e30f; // y = row = [0]
    for (auto& c : all_coords) {
        x_min = std::min(x_min, c[1]); x_max = std::max(x_max, c[1]);
        y_min = std::min(y_min, c[0]); y_max = std::max(y_max, c[0]);
    }
    for (auto& c : all_coords) {
        c[1] -= x_min;
        c[0] -= y_min;
    }

    // Image dimensions // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    int img_h = static_cast<int>((y_max - y_min) * amp_ + margin_pixel);
    int img_w = static_cast<int>((x_max - x_min) * amp_ + margin_pixel);

    // Build Gaussian template // Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-11
    std::vector<float> templ(winsize * winsize);
    int half = winsize / 2;
    float inv_cov = 1.0f / static_cast<float>(cov_std);
    for (int r = 0; r < winsize; ++r) {
        for (int c = 0; c < winsize; ++c) {
            float y = static_cast<float>(r - half);
            float x = static_cast<float>(c - half);
            templ[r * winsize + c] = std::exp(-0.5f * (x * x + y * y) * inv_cov);
        }
    }

    // The image takes 4 bytes per pixel, and as much again while its 99.5 % quantile is looked for: it is not drawn
    // when the free RAM cannot hold that (the localization is already written).
    const size_t img_pixels = static_cast<size_t>(std::max(img_h, 0)) * static_cast<size_t>(std::max(img_w, 0));
    {
        const double need = static_cast<double>(img_pixels) * MEMORY_DENSITY_BYTES_PER_PIXEL / MEMORY_SAFETY;
        const double free_ram = available_ram_bytes();
        if (free_ram > 0.0 && need > free_ram) {
            std::cerr << "The density image (" << png_path << ") was not drawn: it needs about "
                      << need_and_free(need, free_ram) << " (RAM). The localization itself is complete." << std::endl;
            return false;
        }
    }

    // Accumulate density
    std::vector<float> image(img_pixels, 0.0f);
    int margin_half = static_cast<int>(margin_pixel) / 2;

    for (auto& c : all_coords) {
        int coord_col = static_cast<int>(std::round(c[1] * amp_)) + margin_half;
        int coord_row = static_cast<int>(std::round(c[0] * amp_)) + margin_half;
        int row = std::min(std::max(0, coord_row), img_h - 1);
        int col = std::min(std::max(0, coord_col), img_w - 1);

        for (int ri = 0; ri < winsize; ++ri) {
            int ir = row - half + ri;
            if (ir < 0 || ir >= img_h) continue;
            for (int ci = 0; ci < winsize; ++ci) {
                int ic = col - half + ci;
                if (ic < 0 || ic >= img_w) continue;
                image[static_cast<size_t>(ir) * img_w + ic] += templ[ri * winsize + ci];
            }
        }
    }

    // Normalize: quantile over ALL pixels (including zeros), matching Python np.quantile. Only the value at that
    // rank is needed, so the copy is not sorted in full, and it is given back before the picture is made.
    float img_max = 0.0f;
    {
        std::vector<float> ranked(image.begin(), image.end());
        const size_t rank = std::min(ranked.size() - 1, static_cast<size_t>(static_cast<double>(ranked.size()) * 0.995));
        std::nth_element(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(rank), ranked.end());
        img_max = ranked[rank];
    }
    if (img_max <= 0.0f) return false;

    for (auto& v : image)
        v = std::min(v, img_max);
    float global_max = *std::max_element(image.begin(), image.end());
    if (global_max > 0.0f)
        for (auto& v : image) v /= global_max;

    // Apply colormap and write PNG, one row at a time
    const bool written = write_png(png_path, img_w, img_h, [&](int y, uint8_t* out) {
        const float* values = image.data() + static_cast<size_t>(y) * img_w;
        for (int x = 0; x < img_w; ++x)
            hot_colormap(values[x], out[x * 3], out[x * 3 + 1], out[x * 3 + 2]);
    });
    if (!written)
        std::cerr << "The density image (" << png_path << ") could not be written. The localization itself is complete." << std::endl;
    return written;
}

} // namespace freetrace
