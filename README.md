# yolov9-sahi

YOLOv9 inference using [ncnn](https://github.com/Tencent/ncnn) for a full image using
tiling: the image is cut into model-sized tiles overlapping by 50%, each tile is run
through YOLOv9 at native resolution, detections cut by an interior tile edge are dropped
(the neighbouring tile sees those objects whole), and the rest are merged with one NMS.
Small objects in large images stay at native resolution.

## Layout

```
yolov9-sahi/
├── CMakeLists.txt
├── main.cpp
├── ncnn/                     # git submodule (Tencent/ncnn, release 20261020)
└── models/
    └── LibreYOLO9t_ncnn/     # not committed: model.ncnn.param, model.ncnn.bin, metadata.yaml
```

## Clone

```bash
git clone --recursive https://github.com/detu/yolov9-sahi
# already cloned without --recursive:
git submodule update --init --recursive
```

## Model

The model comes from [LibreYOLO](https://github.com/LibreYOLO/libreyolo) (MIT license),
exported to ncnn (any machine with Python; WSL is fine):

```bash
pip install "libreyolo[ncnn]"
libreyolo export --model LibreYOLO9t.pt --format ncnn --imgsz 640   # or your own trained checkpoint
mv weights/LibreYOLO9t_ncnn models/
```

This writes `model.ncnn.param`, `model.ncnn.bin` and `metadata.yaml`. Pass the two model
files; the `metadata.yaml` next to the `.param` file is read automatically for the class
names, input size, box format and letterbox placement:

```bash
./build/yolov9_sahi models/LibreYOLO9t_ncnn/model.ncnn.param models/LibreYOLO9t_ncnn/model.ncnn.bin images/
```

LibreYOLO's YOLOv9 (including the NMS-free E2E variant) outputs one `(4 + classes) × anchors`
tensor: `x1, y1, x2, y2` in input pixels, then sigmoid class scores. LibreYOLO-trained
checkpoints letterbox the image into the top-left corner; converted official checkpoints
centre it; `metadata.yaml` records which (`letterbox_pad`).

Without a `metadata.yaml`, the box format (`x1,y1,x2,y2` or centre/width/height) is
detected from the model's output, the image is centred, and class names come from
`--names`. This also covers other YOLOv9 ncnn conversions, e.g. the YOLOv9-C model from
[twlelev/Yolov9-Ncnn](https://github.com/twlelev/Yolov9-Ncnn) (blobs `images` → `output0`,
picked up automatically). `--box`, `--pad`, `--in` and `--out` override the detection.

## Build

Requires CMake ≥ 3.18, a C++17 compiler with OpenMP, and OpenCV (core, imgproc,
imgcodecs, dnn). ncnn is built from the submodule; the build type defaults to Release.

```bash
cmake -B build
cmake --build build -j 4
```

Options:

```bash
cmake -B build -DSAHI_VULKAN=ON        # ncnn with Vulkan GPU support (run with --gpu)
cmake -B build -DSAHI_SYSTEM_NCNN=ON -Dncnn_DIR=<prefix>/lib/cmake/ncnn   # use an installed ncnn
```

ncnn runs fast on CPU, so the default build is CPU-only. **WSL2:** Vulkan in WSL2 goes
through Mesa's Dozen driver (Vulkan on Direct3D 12), which is very slow, so stay on CPU
there, or build natively on Windows/Linux for `--gpu`.

## Run

Arguments are, in order: the model's `.param` file, its `.bin` file, then one or more
images and/or directories:

```
yolov9_sahi <model.param> <model.bin> <image|dir> [<image|dir> ...] [options]
```

```bash
# one image
./build/yolov9_sahi models/yolov9.param models/yolov9.bin image.jpg -o result.jpg

# a whole folder (add -r for subfolders), with a CSV of all detections
./build/yolov9_sahi models/yolov9.param models/yolov9.bin images/ -o results/ --csv detections.csv
```

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `output.jpg` / `output/` | output file for one image, output directory for several (`<name>_det.<ext>`) |
| `--csv` | off | write all detections: `image,class_id,class_name,score,x1,y1,x2,y2` |
| `-n, --names` | `metadata.yaml` | text file of class names, one per line: line 1 = class 0, line 2 = class 1, ... |
| `-r, --recursive` | off | scan directories recursively |
| `-q, --quiet` | off | don't print each detection's class name and confidence |
| `--no-panel` | off | don't list the detections in the top-right corner of the output image |
| `-s, --size` | `metadata.yaml` imgsz, else 640 | model input size = tile size |
| `--merge` | `drop` | how tiles are joined: `drop` (drop detections at interior tile edges, then NMS; 50% overlap), `nmm` (SAHI: keep all, merge an object's full box and fragments into one; 20% overlap) or `nms` (SAHI: keep all, suppress overlaps; 20% overlap). See [How the tiling works](#how-the-tiling-works) |
| `--overlap` | 0.5 with `drop`, 0.2 with `nmm`/`nms` | tile overlap ratio, 0 ≤ r < 1 |
| `--stride` | from `--overlap` | tile stride in pixels, instead of `--overlap` |
| `--match` | `ios` | `nmm`/`nms`: overlap metric, `ios` (intersection over the smaller box; joins fragments) or `iou` |
| `--match-thresh` | 0.5 | `nmm`/`nms`: overlap above which boxes are joined |
| `--margin` | 8 | `drop`: drop detections within this many pixels of an interior tile edge |
| `--pre-scale` | 1 | downscale the image by this factor (0–1] before tiling: fewer tiles, larger objects fit |
| `-w, --workers` | CPU: physical cores; GPU: 2 | CPU: tiles run in parallel (OpenMP). GPU: batches in flight at once |
| `-t, --threads` | cores / workers | ncnn threads per tile |
| `-j, --cores` | physical cores | total thread budget |
| `--gpu` | off | Vulkan (needs `-DSAHI_VULKAN=ON`) |
| `-b, --batch` | 8 | GPU: tiles recorded into one Vulkan submission |
| `--precision` | `fp32` | GPU: `fp32`, `mixed` (fp16 storage, fp32 arithmetic) or `fp16` (ncnn's own default: fastest, but trained YOLOv9 activations can overflow fp16 and lose all detections) |
| `--conf` | 0.25 | confidence threshold |
| `--iou` | 0.45 | NMS IoU threshold within a tile, and for the final merge with `drop` |
| `--box` | `metadata.yaml`, else detected | box format in the output: `xyxy` or `cxcywh` |
| `--pad` | `metadata.yaml`, else `center` | letterbox placement: `center` or `topleft` |
| `--in`, `--out` | model's first input/output (`in0`, `out0`) | ncnn blob names |

### Output image

Boxes are drawn with a label (class name and score), colored per class: each class id
always gets the same color, and the label text switches between black and white for
readability. A panel in the top-right corner lists all detections of the image (class
name and confidence, highest first, with a swatch of the class color); if they don't fit
in the image height, the last line says how many more there are. `--no-panel` turns it
off.

### How the tiling works

1. **Work image.** With `--pre-scale f < 1` the image is first downscaled (area
   averaging). If it is smaller than one tile, it is padded at the bottom/right with gray
   (114) to one tile, so coordinates don't move.
2. **Tile grid.** Tiles are `size × size` (the model input size) at every `stride` pixels
   (default 50% overlap with `--merge drop`, 20% with `nmm`/`nms`). The number of tiles per row/column is the
   smallest that covers the image, and the last tile is clamped to the image border, so
   there are no partial or duplicate tiles. Tiles are read in place, not copied.
3. **Per tile.** The tile is normalized to 0–1 RGB and run through YOLOv9; boxes are
   decoded (best class per anchor) and de-duplicated with class-aware NMS.
4. **Edge filter** (`--merge drop` only). A detection within `--margin` pixels of an
   *interior* tile edge (an edge that isn't the image border) is dropped: it is probably
   cut, and with 50% overlap the neighbouring tile sees the object whole. Detections on
   the real image border are kept.
5. **Merge.** The detections are mapped back to the original image (undoing the
   pre-scale) and clipped to the real image (dropping the gray padding). Then:
   - `drop`: one class-aware NMS removes objects seen whole by two overlapping tiles.
   - `nmm` / `nms`: as in the SAHI library. An object cut by a tile edge shows up as a
     full box from one tile plus a fragment from the neighbour. The fragment lies mostly
     inside the full box, so `ios` (intersection over the smaller box) matches it where
     IoU would not. Per class, highest score first, every box overlapping it by more than
     `--match-thresh` is merged into it (`nmm`: the union box, keeping the best score) or
     dropped (`nms`).

Output is deterministic regardless of the number of threads or the GPU batch size.

**Which merge?** `drop` needs 50% overlap, because it relies on the neighbouring tile
seeing every cut object whole. `nmm` joins the pieces instead, so 20% overlap is enough:
about half the tiles, about twice as fast (1920×1080: 8 tiles instead of 15). This is
the same tiling and merge as the `mnn` branch.

| 1920×1080, YOLOv9-t, 2 CPU cores | Tiles | Inference |
|---|---|---|
| `--merge drop` (default) | 15 | 0.73 s |
| `--merge nmm` | 8 | 0.39 s |

With `drop`, objects larger than about a tile can't be seen whole by any tile, so the
edge filter drops them; `nmm` merges their pieces, though the result is only as good as
the pieces. Use `--pre-scale` to shrink such images until the large objects fit in a
tile. For example, `--pre-scale 0.5` turns a 4000 px wide image into tiles that cover
1280 px of the original.

### Threading

By default the program runs **one tile per physical core, with ncnn single-threaded**.
Tiling produces many equal tiles, and running them side by side scales almost linearly,
while ncnn's own per-layer threading scales worse on a single 640×640 tile and nesting the
two levels costs extra. Measured on 2 cores with YOLOv9-C, 35 tiles:

| Setup | Inference | vs 1 core |
|---|---|---|
| 1 core | 32.0 s | 1.0× |
| 1 tile × 2 ncnn threads | 21.8 s | 1.47× |
| 2 tiles × 1 thread (default) | 16.1 s | 1.99× |

Details:

- The split is fixed at startup: ncnn's convolution layers fix their thread count when
  the model is loaded. `-w` (tiles in parallel) and `-t` (ncnn threads per tile) override
  it; `-j` sets the total budget (default: physical cores; hyperthreads add little here).
- Images that fit in a single tile can't use tile parallelism. For those, a second copy
  of the model with all cores is loaded the first time such an image appears.
- All tiles share one copy of the model weights; each worker has its own ncnn memory pools
  (by default ncnn's extractors share one locked pool, which serializes concurrent tiles).
- With several tiles in flight, ncnn threads don't spin-wait between layers, so idle
  threads don't take cores from other tiles.
- The next image is decoded and the previous result is drawn and saved in the background
  while the current image runs.

### GPU (Vulkan)

With `--gpu`, tiles are not sent to the GPU one at a time. Up to `--batch` tiles (default
8) are recorded into **one Vulkan command buffer**: every tile's upload, network and
download, submitted and waited on once. This saves a submit and fence wait per tile and
lets the GPU run the tiles back to back, which is the closest ncnn gets to MNN's batched
input. Each tile in a batch has its own GPU memory pool, so tiles never share
intermediate buffers.

`--workers` batches are in flight at once (default 2): while the GPU runs one batch, the
CPU prepares the next batch's tiles and decodes the last one's results. The tiles of an
image are split into the fewest batches of at most `--batch`, as even as possible (15
tiles → 8 + 7). More GPU memory is used with larger batches; `-b 1` gives the old
one-tile-per-submission behaviour.

**Precision.** ncnn's Vulkan path stores and computes in fp16 by default. With trained
YOLOv9 weights some activations exceed fp16's range, the class scores become inf/NaN
and nothing is detected, so this program runs the GPU in fp32 by default.
`--precision mixed` keeps fp16 storage (half the memory traffic) with fp32 arithmetic;
`--precision fp16` is ncnn's default. Check the detections against a CPU run before
using either.

ncnn also has a batch dimension (`NCNN_BATCH`), but most layers (convolutions included)
run it as a loop over the batch, plus a copy of every activation into the batch buffer,
so recording separate tiles into one submission does the same GPU work without the copies.
