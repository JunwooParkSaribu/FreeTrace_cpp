# FreeTrace C++

A high-performance C++ port of [FreeTrace](https://github.com/JunwooParkSaribu/FreeTrace), a single-molecule tracking software for fluorescence microscopy.

**Data privacy:** FreeTrace runs entirely on your local machine. No data is transmitted to any external server.

> **Standalone installer (GPU):** Download the self-contained installer — no compilation or dependency installation required:
> - **Windows (NVIDIA GPU recommended):** **[Download FreeTrace](https://doi.org/10.5281/zenodo.13336251)** (RTX 2000–5000 series, cuDNN 9.20)
> - **Mac (Apple Silicon — Apple Neural Engine):** **[Download FreeTrace for macOS](https://doi.org/10.5281/zenodo.13336251)**

> **Don't have a GPU? Run it on CPU:** Download a pre-built binary from the [Releases page](https://github.com/JunwooParkSaribu/FreeTrace_cpp/releases) — no compilers needed. Available for Linux, macOS (Apple Silicon), and Windows (the latest pre-built CPU binaries are those of version 1.6.3.0).

## Motivation and Reflection (Edited by the author)

This project started to estimate how GPT-like / Claude-like models can do code something. Via this porting project, it could be checked that Claude understands the core structure well and has the ability to convert Python to C++. However, it also produced tons of minor bugs that Claude didn't realise. These minor bugs could only be fixed by Claude itself under detailed human guidance. Moreover, this porting project can be relatively easily completed with appropriate human guidance, since FreeTrace C++ has the ground truth (FreeTrace Python). However, the new projects will require more strict step-by-step supervision by Humans to avoid a large number of minor/major bugs that Claude cannot catch.

---

**Table of Contents**

- [Usage](#usage) — CLI commands, options, outputs
- [FreeTrace GUI](#freetrace-gui) — graphical interface
- [About](#about) — algorithm overview and pipeline diagram
- [Build](#build) — build instructions for Linux, macOS, and Windows
- [Windows Installer](#windows-installer) — automated installer build for Windows
- [Project Structure](#project-structure) — source files and models
- [Verification](#verification) — agreement with the Python version
- [Paper](#paper) — bioRxiv preprint link
- [Links](#links) — related projects and license

---

## Usage

```bash
# Full pipeline: localization + tracking
./freetrace video.tiff results/

# Localization only
./freetrace localize video.tiff results/

# Tracking only (from existing loc CSV)
./freetrace track results/video_loc.csv results/ 100 --tiff video.tiff
```

### Options

**Localization:** `--psf-sigma F` (PSF width: standard deviation of a spot in pixels, default: 1.0; the sliding window is set from it, 2*ceil(3*F)+1 pixels), `--threshold F` (default: 1.0), `--shift N` (default: 1), `--batch-size N`, `--cpu` (force CPU mode). `--window N` is still accepted when `--psf-sigma` is not given: the PSF width then follows the window, (N/2)/2, as in earlier versions.

**Tracking:** `--depth N` (default: 3), `--cutoff N` (default: 3), `--jump F` (default: auto), `--tiff PATH`, `--no-fbm` (disable NN, fixed alpha/K), `--postprocess`, `--quiet`

### Tracking Modes

| | **fBm mode ON** (default) | **fBm mode OFF** (`--no-fbm`) |
|---|---|---|
| **Alpha / K** | Predicted by ConvLSTM / Dense NN | Fixed: alpha=1.0, K=0.3 |
| **H-K output** | `_diffusion.csv` + `_diffusion_distribution.png` | Not produced |
| **With GPU** | Localization + NN on GPU | Localization on GPU |
| **Without GPU** | Localization + NN on CPU | Localization on CPU |

### Outputs

- `{name}_loc.csv` — localization CSV (columns: `frame, x, y, z, xvar, yvar, rho, intensity, window_size, bg_median, bg_var, integrated_flux, amp, bg_fit, noise_sd`). From the sub-pixel fit, in camera units: `intensity` = peak of the spot (amplitude + background), `amp` = amplitude of the fitted Gaussian, `bg_fit` = background under the spot, `noise_sd` = standard deviation of the noise. Up to version 1.6.3 the file had a column `norm_cst` (the amplitude) and no `amp`, `bg_fit`, `noise_sd`, and `intensity` was the centre pixel of the fitted model; both were in the units of the normalised frame, so `intensity` of a new file is not comparable with that of an older one. (A build that reads TIFF through OpenCV instead of libtiff does not know the raw scale of the frames and writes these four columns in the units of the normalised frame, with a warning.)
- `{name}_loc_2d_density.png` — particle density image
- `{name}_traces.csv` — trajectory CSV
- `{name}_traces.png` — trajectory visualization
- `{name}_diffusion.csv` — H and K per trajectory (fBm mode only)
- `{name}_diffusion_distribution.png` — H-K distribution plot (fBm mode only)

**Interferometric videos.** A video that holds negative values is taken as an interferometric video: noise around zero, spots that are bright or dark. Its bright and its dark spots are localized: the detection and the fit run twice, on the frames as they are and on the frames with their sign flipped, so the localization takes about twice as long. A dark spot has a negative `amp`, and its `intensity` is negative on a background near zero. Around a strong spot the detection also sees weak spots of the opposite sign (shadows); they are taken out: a spot that has a stronger spot of the other sign near it is kept only when its own Gaussian is still found at its place after the stronger spots around it have been subtracted from the frame (at least half of its fitted amplitude, or at least 12 standard errors). Every spot is then asked once more, with a base that nothing beside it can move (the median check): the height of the PSF at its place, read against the median of the pixels around it instead of the mean of its window, must be at least half of the weakest height the detection takes at the threshold of the run. This also takes out spots seen only because of a step of the background or of a spot that was itself not localized. The log gives the number of spots taken out by each of the two steps. For such a video `{name}_traces.csv` gets a last column `intensity`: the `intensity` of the localization of every point of a trajectory. In tracking-only mode the video given with `--tiff` decides whether the column is written (TIFF); without it, a negative `amp` in the localization file does.

### As a library

```cpp
#include "localization.h"
#include "tracking.h"

// Localization
// PSF width 1.0 px (last argument); window_size 0 = derived from the PSF width
freetrace::run("input.tiff", "output_dir/", /*window_size=*/0, /*threshold=*/1.0f, /*shift=*/1, /*verbose=*/true,
               /*batch_size=*/0, /*first_frame=*/1, /*num_frames=*/0, /*psf_sigma=*/1.0);

// Tracking (defaults: depth=3, cutoff=3, jump=auto, fBm=ON)
freetrace::TrackingConfig config;
config.tiff_path = "input.tiff";
freetrace::run_tracking("output_dir/input_loc.csv", "output_dir/", 100, config);

// To disable fBm: config.fbm_mode = false; config.use_nn = false; config.hk_output = false;
```

## FreeTrace GUI

FreeTrace includes a graphical interface built with PyQt6. The GUI wraps the command-line binary, providing file/batch selection, parameter controls, real-time progress tracking, and result visualization.

**Running the GUI:**
```bash
pip install PyQt6 numpy pandas scipy matplotlib seaborn tifffile nd2
python gui.py
```
(`google-genai` is needed only for the optional, experimental chat panel.)

**Building a standalone executable (Windows):**
```bash
pip install pyinstaller PyQt6 numpy pandas scipy matplotlib seaborn tifffile nd2 google-genai
python -m PyInstaller gui.spec --noconfirm --clean
# Output: dist/FreeTrace.exe
```

**Building the macOS app (.dmg):** run `installer/build_macos_dmg.sh` from a Python environment that has all of the packages above (for example a virtual environment). The script stops with an error if one of them is missing, instead of building an app that cannot start.

The GUI automatically finds the `freetrace` binary in the same directory, `build_gpu/`, `build/`, or system PATH (GPU build is preferred over CPU).

## About

FreeTrace localizes and tracks fluorescent particles in microscopy video data (TIFF stacks).

**Localization:** Background estimation → sliding-window likelihood detection (Gaussian PSF; the fitted height of a spot is compared with the noise of the image, measured from the image itself: in blocks from the differences between neighbouring pixels, with one correction per frame for videos whose neighbouring pixels are linked) → NMS → sub-pixel fit (elliptical Gaussian on a flat background, least squares on the pixel values of the window, Levenberg–Marquardt).

**Tracking:** Greedy segmentation → jump threshold estimation → directed graph construction → multi-hypothesis optimization (2^depth alternatives per subgraph) → fBm Cauchy cost with qt_99 abnormal detection → sliding-window forecast → trajectory visualization (libpng).

### Pipeline Diagram

```
                         ┌─────────────────────────────────┐
                         │         LOCALIZATION            │
                         │                                 │
  GPU available          │  background ──► crop ──► likelihood ──► NMS ──► fit
  & no --cpu?  ──YES──►  │     [CUDA]       [CUDA]    [CUDA]      [CPU]   [CPU]
               │         │                                 │
               NO──────► │     [CPU]        [CPU]     [CPU]       [CPU]   [CPU]
                         │                                 │
                         └────────────┬────────────────────┘
                                      │ *_loc.csv
                         ┌────────────▼────────────────────┐
                         │    TRACKING (CPU + GPU NN)      │
                         │                                 │
  fBm mode ON? ──YES──►  │  segmentation ──► forecast      │
  (default)    │         │       (NN α,K prediction)      │──► traces + diffusion
               │         │                                 │
               NO──────► │  segmentation ──► forecast      │
  (--no-fbm)             │       (fixed α=1, K=0.3)       │──► traces only
                         └─────────────────────────────────┘
```

GPU is auto-detected at startup. Tracking NN inference is GPU-accelerated via ONNX Runtime CUDA when available (e.g., sample0: ~380s CPU → 17s GPU).

## Build

FreeTrace C++ supports **Linux**, **macOS**, and **Windows**.

### Requirements

| Dependency | Required? | Purpose |
|---|---|---|
| C++17 compiler | **Yes** | GCC 7+, Clang 5+, or MSVC 2019+ |
| libtiff | **Yes** (or OpenCV) | Reading TIFF microscopy stacks |
| libpng | Recommended | Trajectory visualization images |
| ONNX Runtime | Optional | NN inference for fBm mode |
| NVIDIA GPU + CUDA 12.x | Optional | GPU-accelerated localization and NN inference |

---

### Linux (Ubuntu / Debian)

```bash
sudo apt update && sudo apt install -y build-essential cmake libtiff-dev libpng-dev
cd /path/to/FreeTrace_cpp
```

**Without fBm** (basic tracking):
```bash
mkdir build && cd build && cmake .. && make -j$(nproc)
```

> **ONNX Runtime download.** The release files on `github.com/microsoft/onnxruntime` were not reachable in December 2026 (404). The commands below take the same version (1.24.3) from the official NuGet packages, which are zip files, and arrange them as the `include/` and `lib/` folders that the build expects.

**With fBm + GPU** (recommended):
```bash
# Download ONNX Runtime GPU 1.24.3 (NuGet package, a zip file) and lay it out as include/ and lib/
wget -O ort.zip https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.24.3/microsoft.ml.onnxruntime.gpu.linux.1.24.3.nupkg
mkdir -p onnxruntime/include onnxruntime/lib
unzip -j ort.zip 'buildTransitive/native/include/*' -d onnxruntime/include
unzip -j ort.zip 'runtimes/linux-x64/native/*' -d onnxruntime/lib
ln -s libonnxruntime.so onnxruntime/lib/libonnxruntime.so.1

# Install cuDNN 9 (required by ONNX Runtime GPU)
pip install nvidia-cudnn-cu12

# Build
mkdir -p build_gpu && cd build_gpu
cmake .. -DUSE_CUDA=ON -DUSE_ONNXRUNTIME=ON -DONNXRUNTIME_DIR=$(pwd)/../onnxruntime
make -j$(nproc)

# Run (both ORT and cuDNN must be on LD_LIBRARY_PATH)
export LD_LIBRARY_PATH=$(pwd)/../onnxruntime/lib:$(python3 -c "import nvidia.cudnn; print(nvidia.cudnn.__path__[0])")/lib:$LD_LIBRARY_PATH
./freetrace video.tiff results/
```

> **Troubleshooting:**
> - Use `nvcc --version` (not `nvidia-smi`) to verify your CUDA toolkit version.
> - If CMake cannot find `nvcc`, add `-DCMAKE_CUDA_COMPILER=/usr/bin/nvcc` (or `/usr/local/cuda/bin/nvcc`).
> - If CMake fails to detect CUDA with a very new CMake version (e.g., 4.x), downgrade to CMake 3.x: `pip install cmake==3.31.6`.
> - If you get `libcudnn.so.9: cannot open shared object file`, ensure cuDNN is installed and on `LD_LIBRARY_PATH`.

**With fBm, CPU only** (no GPU needed):
```bash
wget -O ort.zip https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.24.3/microsoft.ml.onnxruntime.1.24.3.nupkg
mkdir -p onnxruntime/include onnxruntime/lib
unzip -j ort.zip 'build/native/include/*' -d onnxruntime/include
unzip -j ort.zip 'runtimes/linux-x64/native/*' -d onnxruntime/lib
ln -s libonnxruntime.so onnxruntime/lib/libonnxruntime.so.1
mkdir build && cd build
cmake .. -DUSE_ONNXRUNTIME=ON -DONNXRUNTIME_DIR=$(pwd)/../onnxruntime
make -j$(nproc)

export LD_LIBRARY_PATH=$(pwd)/../onnxruntime/lib:$LD_LIBRARY_PATH
./freetrace video.tiff results/
```

---

### macOS

```bash
brew install cmake libtiff libpng
cd /path/to/FreeTrace_cpp
```

> Apple Silicon (M1/M2/M3/M4) does not support AVX2. The code falls back to `std::sort` automatically.

**Without fBm:**
```bash
mkdir build && cd build && cmake .. && make -j$(sysctl -n hw.ncpu)
```

**With fBm** (CPU only — macOS has no CUDA):
```bash
# Apple Silicon (the 1.24.3 package holds no library for Intel Macs)
curl -fL -o ort.zip https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.24.3/microsoft.ml.onnxruntime.1.24.3.nupkg
mkdir -p onnxruntime/include onnxruntime/lib
unzip -j ort.zip 'build/native/include/*' -d onnxruntime/include
unzip -j ort.zip 'runtimes/osx-arm64/native/*' -d onnxruntime/lib
ln -s libonnxruntime.dylib onnxruntime/lib/libonnxruntime.1.24.3.dylib
mkdir build && cd build
cmake .. -DUSE_ONNXRUNTIME=ON -DONNXRUNTIME_DIR=$(pwd)/../onnxruntime
make -j$(sysctl -n hw.ncpu)

export DYLD_LIBRARY_PATH=$(pwd)/../onnxruntime/lib:$DYLD_LIBRARY_PATH
./freetrace video.tiff results/
```

---

### Windows

Install in this order (GPU support):
1. [**Visual Studio 2022**](https://visualstudio.microsoft.com/vs/older-downloads/) — select "Desktop development with C++"
2. [**CMake**](https://cmake.org/download/)

Run from **Developer Command Prompt**:

```powershell
# Install vcpkg (one-time)
cd C:\; git clone https://github.com/microsoft/vcpkg.git; cd vcpkg; .\bootstrap-vcpkg.bat; .\vcpkg install tiff:x64-windows libpng:x64-windows

# Go to FreeTrace_cpp
cd C:\path\to\FreeTrace_cpp
```

**Without fBm:**
```powershell
mkdir build; cd build; cmake .. -G "Visual Studio 17 2022" "-DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake"; cmake --build . --config Release
```

**With fBm (GPU):** requires [**CUDA Toolkit 12.x**](https://developer.nvidia.com/cuda-downloads) (install after VS 2022) and [**cuDNN 9.20+**](https://developer.nvidia.com/cudnn-downloads) (CUDA 12, Windows, Tarball).
```powershell
Invoke-WebRequest -Uri https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.3/microsoft.ml.onnxruntime.gpu.windows.1.24.3.nupkg -OutFile ort.zip; Expand-Archive ort.zip ort_pkg; mkdir onnxruntime-win-x64-gpu-1.24.3\include, onnxruntime-win-x64-gpu-1.24.3\lib; copy ort_pkg\buildTransitive\native\include\* onnxruntime-win-x64-gpu-1.24.3\include\; copy ort_pkg\runtimes\win-x64\native\* onnxruntime-win-x64-gpu-1.24.3\lib\; mkdir build; cd build; cmake .. -G "Visual Studio 17 2022" "-DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake" "-DUSE_ONNXRUNTIME=ON" "-DONNXRUNTIME_DIR=..\onnxruntime-win-x64-gpu-1.24.3"; cmake --build . --config Release; copy ..\onnxruntime-win-x64-gpu-1.24.3\lib\*.dll Release\
```
> **Important:** After extracting cuDNN, copy **all DLLs** from cuDNN's `bin/` folder into the `Release/` folder. Without this, you will get `cudnn64_9.dll not found` errors at runtime.

> For CPU-only fBm, use the package `microsoft.ml.onnxruntime` (same address with that name in both places; headers in `build\native\include`, libraries in `runtimes\win-x64\native`) instead.
>
> **Note:** CUDA 12.x requires Visual Studio 2022. Newer VS versions (2025/2026) are not yet supported by NVIDIA.

## Windows Installer

For end-user distribution on Windows, an automated installer build script is provided. It downloads its dependencies (cuDNN, vcpkg libraries, Inno Setup), builds `freetrace.exe` and `FreeTrace.exe` (GUI), and creates a self-contained installer. ONNX Runtime is the exception: its release files on GitHub were not reachable in December 2026, so put an unpacked copy (a folder `onnxruntime-win-x64-gpu-1.24.3` with `include\` and `lib\`, as made in the Windows build section above) into `installer\deps\` before running the script.

**Prerequisites:** Visual Studio 2022 (C++), CMake, Python, Git, CUDA 12.x

```powershell
cd installer
.\build_installer_rtx5000.bat
```

The script performs 4 steps:
1. **Build** `freetrace.exe` (C++ CLI binary via CMake/MSBuild)
2. **Build** `FreeTrace.exe` (PyQt6 GUI via PyInstaller)
3. **Stage** all files (executables, models, DLLs) into `installer_staging/`
4. **Create** the installer via Inno Setup → `installer/FreeTrace_<version>_RTX5000_win64_setup.exe`

The resulting installer is fully self-contained — users only need an NVIDIA GPU driver.

## Project Structure

```
FreeTrace_cpp/
├── CMakeLists.txt           # Build configuration
├── include/
│   ├── image_pad.h          # Image2D, statistics, likelihood, cropping
│   ├── regression.h         # Gaussian fitting used up to 1.6.3 (Guo algorithm)
│   ├── psf_fit.h            # Sub-pixel fit of the spots (Gaussian + background)
│   ├── noise_map.h          # Noise of the image for the detection
│   ├── cost_function.h      # fBm Cauchy log-PDF cost function
│   ├── localization.h       # Localization pipeline
│   ├── tracking.h           # Tracking pipeline
│   ├── nn_inference.h       # NN models and inference
│   ├── nn_coreml.h          # CoreML inference interface (macOS)
│   └── gpu_module.h         # GPU acceleration interface
├── src/
│   ├── main.cpp             # CLI entry point
│   ├── image_pad.cpp        # Image operations
│   ├── regression.cpp       # Guo algorithm with 6x6 QR solver (fit used up to 1.6.3)
│   ├── psf_fit.cpp          # Sub-pixel fit of the spots (Gaussian + background)
│   ├── noise_map.cpp        # Noise of the image for the detection (measured in blocks)
│   ├── cost_function.cpp    # Cost function for trajectory linking
│   ├── localization.cpp     # Localization pipeline
│   ├── tracking.cpp         # Tracking pipeline
│   ├── nn_inference.cpp     # ONNX Runtime NN inference
│   ├── nn_inference_stub.cpp# CPU-only fallback (no ONNX Runtime)
│   ├── nn_coreml.mm         # CoreML inference (macOS, GPU / Neural Engine)
│   ├── gpu_module.cu        # CUDA kernels
│   └── gpu_module_stub.cpp  # CPU fallback (no CUDA)
├── models/
│   ├── qt_99.bin            # Abnormal detection thresholds
│   ├── reg_model_*.onnx     # Alpha ConvLSTM models (window 3/5/8)
│   ├── reg_k_model.onnx     # K Dense model (ONNX fallback)
│   ├── k_model_weights.bin  # K Dense model weights (fast path)
│   └── traj_colors.bin      # Trajectory visualization colors
├── gui.py                   # FreeTrace GUI (PyQt6)
├── gui.spec                 # PyInstaller spec for FreeTrace.exe
└── installer/
    ├── build_installer_rtx5000.bat      # Automated Windows installer build (RTX 2000–5000)
    ├── freetrace_installer_rtx5000.iss  # Inno Setup script for it
    ├── build_installer.bat              # Earlier Windows build script
    ├── freetrace_installer.iss          # Inno Setup script for it
    └── build_macos_dmg.sh               # macOS app and .dmg build
```

## Verification

Version 1.6.4.0 was compared with the Python version of [FreeTrace](https://github.com/JunwooParkSaribu/FreeTrace) on the test videos: both write the same localized spots, with positions that agree within 0.00004 px.

## Paper

- **FreeTrace** on bioRxiv: https://doi.org/10.64898/2026.01.08.698486

## Links

- **FreeTrace (Python)**: https://github.com/JunwooParkSaribu/FreeTrace
- **Author**: Junwoo PARK — Sorbonne Université
- **License**: GPLv3+

