# yolov9-sahi

YOLOv9 inference on large images with the **SAHI** method (Slicing Aided Hyper Inference), running on
[MNN](https://github.com/alibaba/MNN) with a **CUDA** or **Vulkan** backend (one per build), or on the CPU.

This is the `mnn` branch. Other branches: `main` (tiling, ncnn), `cuda-backend` (tiling, ONNX Runtime CUDA),
`sahi-cuda` (SAHI, ONNX Runtime CUDA).

You only need the model's **.onnx** file. On first use it is converted to MNN's format (`model.mnn`, next to the
`.onnx`) by MNN's own converter, which is built together with the program.

## How it works

1. **Slicing** – the image is cut into overlapping slices of the model's input size (default 640×640, 20 % overlap;
   the last slice in each row/column is moved back so it ends at the image border). With `--full`, the whole image is
   added as one more region so large objects are found too.
2. **Preprocessing** – each region is letterboxed as YOLOv9 expects: bilinear resize (as OpenCV `INTER_LINEAR`),
   gray (114) padding, centred (or top-left for LibreYOLO-trained checkpoints, from the model's metadata), RGB
   scaled to 0–1.
3. **Inference** – regions are run in batches (`--batch`, default 8) on the selected MNN backend.
4. **Per-region NMS** – class-aware NMS inside each region (`--iou`).
5. **Merging across slices** – as in the SAHI library: greedy non-maximum *merging* (NMM) with the IOS metric
   (intersection over the smaller box), so an object cut by a slice edge becomes one box again. `--merge nms` and
   `--match iou` give plain NMS instead.

Preprocessing, decoding and un-letterboxing are parallelised with OpenMP; the next image is decoded and the previous
result is drawn and saved in the background.

## Model

The model comes from [LibreYOLO](https://github.com/LibreYOLO/libreyolo) (MIT license), exported to ONNX with a
dynamic batch size, so several slices run per call:

```bash
pip install libreyolo
libreyolo export --model LibreYOLO9t.pt --format onnx --imgsz 640 --dynamic   # or your own trained checkpoint
```

The class names, input size, box format and letterbox placement are read from the ONNX file's metadata (also when
you pass the converted `.mnn` and the `.onnx` of the same name is next to it). LibreYOLO's YOLOv9 outputs one
`(4 + classes) × anchors` tensor: `x1, y1, x2, y2` in input pixels, then sigmoid class scores.

Without LibreYOLO metadata, the box format (`x1,y1,x2,y2` or centre/width/height) is detected from the model's
output, the image is centred, and class names come from `--names`. `--box`, `--pad`, `--in` and `--out` override
the detection. A model exported with a fixed batch of 1 still works, one slice per run; so does a model whose graph MNN can only
shape at batch 1 (e.g. some YOLOv9-P2 exports, which print a `Broadcast error ... Compute Shape Error` once while
the larger batch is tried).

## Requirements

- CMake ≥ 3.18, a C++17 compiler, OpenCV (core, imgproc, imgcodecs, dnn), OpenMP
- **Compiler:** GCC 14 is used when installed (`g++-14`, `gcc-14`; on Ubuntu `sudo apt install g++-14 gcc-14`), for
  this project and for MNN's build. GCC 16 can't build MNN. To use another compiler, set it when configuring a **new**
  build directory: `CXX=g++-13 CC=gcc-13 cmake -B build ...` (or `-DYOLOV9_GCC14=OFF` for the system default).
- **CUDA backend:** the CUDA toolkit (`nvcc`). cuDNN is **not** needed.
- **Vulkan backend:** nothing at build time (MNN ships its own Vulkan headers); a Vulkan driver at run time.

```bash
sudo apt install build-essential cmake libopencv-dev
```

## Build

```bash
git clone --recursive -b mnn https://github.com/detu/yolov9-sahi.git
cd yolov9-sahi
# (already cloned without --recursive, or switched branches?  git submodule update --init)

# Vulkan (+ CPU)
cmake -B build-vulkan -DYOLOV9_VULKAN=ON
cmake --build build-vulkan -j 2

# or CUDA (+ CPU)
cmake -B build-cuda -DYOLOV9_CUDA=ON
cmake --build build-cuda -j 2

# or CPU only, the default
cmake -B build
cmake --build build -j 2
```

Only **one** GPU backend can be built: `YOLOV9_CUDA` and `YOLOV9_VULKAN` cannot both be `ON` (CMake stops with an
error). Both are off by default, which gives a CPU-only build. The CPU backend is always included, so `--backend cpu`
works in every build. Use a separate build directory per backend. Builds are Release by default.

The MNN submodule (pinned at 3.6.2) is configured and built automatically, including `MNNConvert`. The first build
takes a while; on machines with little RAM keep `-j` low (`-j 2`) — an out-of-memory kill shows up as
`Error 137` / `Killed`.

| CMake option | Default | Meaning |
|---|---|---|
| `YOLOV9_CUDA` | `OFF` | Build MNN's CUDA backend |
| `YOLOV9_VULKAN` | `OFF` | Build MNN's Vulkan backend |
| `YOLOV9_CUDA_ARCH` | *(nvidia-smi)* | GPU compute capability to compile for, e.g. `8.9` (RTX 40xx / RTX Ada laptop GPUs), `8.6` (RTX 30xx), `12.0` (RTX 50xx) |
| `YOLOV9_CUDA_NATIVE_ARCH` | `ON` | Compile the CUDA kernels only for that one GPU (much faster build) |
| `YOLOV9_NVCC` | *(search)* | Path to `nvcc` |

`nvcc` is searched on `PATH`, in `$CUDA_HOME`, `$CUDA_PATH`, `/usr/local/cuda` and `/usr/local/cuda-*` (newest
first), so it does not need to be on `PATH` (common on WSL2).

### With MNN already installed

If MNN is already installed on the system, `-DYOLOV9_SYSTEM_MNN=ON` links that MNN instead of building the
submodule. The build then takes seconds, and the submodule doesn't need to be checked out (clone without
`--recursive`).

```bash
git clone -b mnn-express https://github.com/detu/yolov9-sahi.git
cd yolov9-sahi

# MNN in a standard prefix (/usr/local, /usr)
cmake -B build -DYOLOV9_SYSTEM_MNN=ON
cmake --build build -j 2

# MNN somewhere else, with a Vulkan backend
cmake -B build-vulkan -DYOLOV9_SYSTEM_MNN=ON -DMNN_ROOT=/opt/mnn -DYOLOV9_VULKAN=ON
cmake --build build-vulkan -j 2
```

What CMake looks for, under `MNN_ROOT` (CMake option or environment variable) and then the standard prefixes:

- `include/MNN/Interpreter.hpp` and `libMNN.so` (required);
- `libMNN_Express.so`, `libMNN_Vulkan.so`, `libMNN_CUDA.so` next to `libMNN.so`, if present. MNN's own default
  (`MNN_SEP_BUILD=ON`) puts these in separate libraries; they are linked when found. An MNN built with
  `MNN_SEP_BUILD=OFF` has everything inside `libMNN.so`.
- `MNNConvert` in `MNN_ROOT/bin`, the install prefix's `bin/` or on `PATH`. It is only needed to convert `.onnx`
  files; without it, pass a `.mnn` model (convert it yourself with
  `MNNConvert -f ONNX --modelFile model.onnx --MNNModel model.mnn --bizCode MNN`).

With a system MNN, `YOLOV9_CUDA` and `YOLOV9_VULKAN` build nothing. They only tell the program which GPU backends
your MNN has, so `--backend auto` tries them, and both may be `ON`. If the MNN doesn't actually have a backend you
turn on, the program prints `... backend not available here; MNN uses CPU` and runs on the CPU. The configure step
prints the MNN headers, libraries and converter it found. The MNN version should be 3.x (the submodule is 3.6.2).

To install MNN yourself, for example with Vulkan into `/opt/mnn`:

```bash
git clone -b 3.6.2 https://github.com/alibaba/MNN.git && cd MNN
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMNN_VULKAN=ON -DMNN_BUILD_CONVERTER=ON \
      -DCMAKE_INSTALL_PREFIX=/opt/mnn -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build -j 2 && cmake --install build
```

For an MNN outside the standard library directories (such as `/opt/mnn/lib`), CMake adds its directory to the
program's run path, so no `LD_LIBRARY_PATH` is needed. After installing into `/usr/local`, run `sudo ldconfig` once.

## Usage

```bash
./build/yolov9_sahi <model.onnx|model.mnn> <image|dir> [<image|dir> ...] [options]
```

```bash
# One image -> output.jpg
./build/yolov9_sahi models/LibreYOLO9t.onnx big_image.jpg

# A folder (recursively) -> out/<name>_det.jpg, plus all detections as CSV
./build/yolov9_sahi models/LibreYOLO9t.onnx images/ -r -o out --csv detections.csv

# Vulkan build, whole image as an extra region, own class names
./build-vulkan/yolov9_sahi models/LibreYOLO9t.onnx images/ --full -n classes.txt
```

The model is loaded once and every image is processed with it. `.png` inputs are converted to JPEG (in memory,
quality 95) before detection, and their outputs are saved as `<name>_det.jpg`. Output boxes are drawn with a label (class name and
score), colored per class: each class id always gets the same color, and the label text switches between black and
white for readability. A panel in the top-right corner lists all detections of the image (class name and confidence,
highest first, with a swatch of the class color); if they don't fit in the image height, the last line says how many
more there are. `--no-panel` turns it off.

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `output.jpg` / `output/` | Output file (one image) or directory (several images) |
| `--csv <file>` | | Write all detections (`image,class_id,class_name,score,x1,y1,x2,y2`) |
| `-n, --names <file>` | model metadata | Class names, one per line: line 1 = class 0, line 2 = class 1, … |
| `-r, --recursive` | | Scan directories recursively |
| `-q, --quiet` | | Don't print each detection's class name and confidence |
| `--no-panel` | | Don't list the detections (class name and confidence) in the top-right corner of the output image |
| `-d, --backend` | `auto` | `cuda` or `vulkan` (whichever was built), or `cpu`; `auto` = the GPU backend if it works here, else CPU |
| `--precision` | `normal` | `normal`, `high`, or `low` (fp16 where the backend supports it) |
| `-b, --batch` | `8` | Regions per inference run (falls back to 1 if the model can't run a larger batch) |
| `-t, --threads` | all cores | CPU backend threads and pre/post-processing threads |
| `--fp16` | | Convert the `.onnx` with fp16 weights (`model.fp16.mnn`) |
| `--reconvert` | | Convert again even if the `.mnn` is up to date |
| `-s, --size` | model | Model input size |
| `--slice` | input size | Slice size |
| `--overlap` | `0.2` | Slice overlap ratio |
| `--full` | | Also detect on the whole image |
| `--conf` | `0.25` | Confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold inside a region |
| `--merge` | `nmm` | Cross-slice merging: `nmm` (merge boxes) or `nms` (keep the best) |
| `--match` | `ios` | Overlap metric for merging: `ios` or `iou` |
| `--match-thresh` | `0.5` | Overlap above which boxes are merged |
| `--preprocess` | metadata / `yolo` | `yolo` (RGB, 0–1, OpenCV-style bilinear resize) or `rtmdet` (BGR, mmdet mean/std) |
| `--pad` | metadata / `center` | Letterbox placement: `center` or `topleft` (LibreYOLO-trained checkpoints) |
| `--box` | metadata / detected | Box format of the output: `xyxy` or `cxcywh` |
| `--in`, `--out` | | Input / output tensor names |

## Troubleshooting

- **`redefinition of 'struct std::numeric_limits<__int128 unsigned>'`** (in `bits/std_abs.h`, while building MNN) –
  GCC 16 can't build MNN. Install GCC 14 (`g++-14 gcc-14`) and configure a **new** build directory; it is picked up
  automatically.
- **`nvcc not found`** – install the CUDA toolkit or pass `-DYOLOV9_NVCC=/usr/local/cuda/bin/nvcc`; or build the
  Vulkan backend instead: `-DYOLOV9_CUDA=OFF -DYOLOV9_VULKAN=ON`.
- **`Error generating file ... MNN_Cuda_Main_generated_*.cu.o`** – nvcc failed on one of MNN's CUDA files; the real
  message is a few lines above it (rebuild with `cmake --build build -j 1 2>&1 | tee build.log` to see it clearly).
  - `Unsupported gpu architecture 'compute_60'` (CUDA 13): the GPU architecture was not known while configuring.
    It is now read from `nvidia-smi`; otherwise pass it, e.g. `-DYOLOV9_CUDA_ARCH=8.9`, in a **new** build directory.
  - `cutlass/matrix.h: ... has no member named 'set_slice3x3'` (GCC 14 and newer): a typo in MNN's bundled CUTLASS
    that newer GCC rejects. Handled automatically (`-Wno-template-body` is passed to the host compiler).
  - `Killed` / `Error 137` / `cicc died`: out of memory; MNN's CUTLASS kernels are heavy to compile. Use `-j 1`.
- **`Warning: cuda backend not available here; MNN uses CPU`** – the CUDA driver/GPU is not visible (check
  `nvidia-smi`). Under WSL2, `/usr/lib/wsl/lib` must be on the library path.
- **Vulkan under WSL2** uses the Dozen (D3D12) driver, which works but is slower than CUDA.
- **Slower after a while on a laptop** – usually thermal/power throttling of the GPU; check with
  `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active --format=csv -l 1`.

## License

MNN (the `MNN/` submodule) is licensed under Apache-2.0. YOLOv9 models from LibreYOLO are MIT-licensed.
