// YOLOv9 tiled inference with ncnn.
//
// The image is cut into model-sized tiles on a grid; the last tile in each
// row/column is clamped to the image border. Every tile runs through YOLOv9 at
// native resolution. Two ways to join the tiles (--merge):
//   drop (default): 50% overlap. Detections touching an interior tile edge are
//     dropped, because the neighbouring tile sees those objects whole; the rest
//     are mapped back to the image and merged with one class-aware NMS.
//   nmm / nms: 20% overlap, as in SAHI (fewer tiles). Every detection is kept,
//     and the full box and the fragments of an object cut by a tile edge are
//     joined by greedy merging (nmm) or suppressed (nms), matched by
//     intersection over the smaller box (ios) or IoU.
// With Vulkan (--gpu), several tiles are recorded into one GPU submission
// (--batch), and a few such batches are in flight at once (--workers).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu.h"  // ncnn
#include "net.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace fs = std::filesystem;

struct Detection {
    cv::Rect2f box;  // Global (x, y, width, height)
    float confidence;
    int class_id;
};

struct Region {
    int x, y, width, height;
};

struct Options {
    std::string param;                // model structure (.param)
    std::string bin;                  // model weights (.bin)
    std::vector<std::string> inputs;  // image files and/or directories
    std::string output;               // -o: output file (single image) or directory
    std::string csv_path;             // --csv: optional detections CSV
    std::string names_path;           // --names: class names, one per line (line 1 = class 0)
    std::string in_blob, out_blob;    // ncnn blob names (default: first input/output)
    std::string box = "auto";         // box format in the output: auto, xyxy or cxcywh
    std::string pad = "auto";         // letterbox placement: auto, center or topleft
    bool recursive = false;
    bool quiet = false;               // -q: don't print each detection's class and confidence
    bool panel = true;                // --no-panel: no list of detections in the output image's top-right corner
    bool gpu = false;                // Vulkan, if ncnn was built with it
    int size = 0;                     // model input size = tile size (0 = metadata.yaml or 640)
    int stride = 0;                   // tile stride (0 = from --overlap, else per --merge: 50% or 20% overlap)
    float overlap = -1.0f;            // tile overlap ratio (< 0 = per --merge)
    std::string merge = "drop";       // joining tiles: drop (edge drop + NMS), nmm or nms (SAHI-style)
    std::string match = "ios";        // overlap metric for nmm/nms: ios or iou
    float match_thresh = 0.5f;        // overlap above which nmm/nms join boxes
    int margin = 8;                   // drop: drop detections within this many px of an interior tile edge
    int batch = 8;                    // GPU: tiles per Vulkan submission
    std::string precision = "fp32";   // GPU: fp32, mixed (fp16 storage, fp32 math) or fp16 (ncnn's default)
    float pre_scale = 1.0f;           // downscale the image before tiling (fewer tiles)
    int workers = 0;                  // parallel tile workers (0 = auto: one per core, up to the tile count)
    int threads_per_worker = 0;       // ncnn threads per worker (0 = auto: cores / workers)
    int cores = 0;                    // thread budget (0 = physical cores)
    float conf = 0.25f;
    float nms_iou = 0.45f;
};

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

// Thread budget: physical cores. ncnn's kernels share each core's vector units,
// so hyperthreads add little and mostly cause contention.
static int physical_cores() {
    int n = ncnn::get_physical_big_cpu_count();
    if (n <= 0) n = ncnn::get_physical_cpu_count();
    if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, n);
}

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " <model.param> <model.bin> <image|dir> [<image|dir> ...] [options]\n"
        << "\n"
        << "Loads the YOLOv9 ncnn model (.param, then .bin) once and runs tiled detection on every\n"
        << "image given.\n"
        << "Directories are scanned for .jpg/.jpeg/.png/.bmp/.tif/.tiff/.webp files (sorted by name).\n"
        << "\n"
        << "  -o, --output <path>    single image: output file (default: output.jpg)\n"
        << "                         several images: output directory (default: output/)\n"
        << "                         files are written as <name>_det.<ext>\n"
        << "      --csv <path>       also write all detections to a CSV file\n"
        << "  -n, --names <file>     class names, one per line: line 1 = class 0, line 2 = class 1, ...\n"
        << "                         (default: names from a metadata.yaml next to the .param, if present)\n"
        << "  -r, --recursive        scan directories recursively\n"
        << "  -q, --quiet            don't print each detection's class name and confidence\n"
        << "      --no-panel         don't list the detections in the top-right corner of the output image\n"
        << "  -s, --size <n>         model input size = tile size (default: imgsz from metadata.yaml, else 640)\n"
        << "      --merge <m>        how tiles are joined:\n"
        << "                           drop = drop detections at interior tile edges, then NMS (default; 50% overlap)\n"
        << "                           nmm  = keep all, merge an object's full box and fragments into one (20% overlap)\n"
        << "                           nms  = keep all, suppress overlapping boxes (20% overlap)\n"
        << "      --overlap <r>      tile overlap ratio, 0 <= r < 1 (default: 0.5 with drop, 0.2 with nmm/nms)\n"
        << "      --stride <n>       tile stride in pixels, instead of --overlap\n"
        << "      --match <m>        nmm/nms: ios = intersection over the smaller box (default; joins\n"
        << "                         fragments of an object cut by a tile edge), iou = intersection over union\n"
        << "      --match-thresh <t> nmm/nms: overlap above which boxes are joined (default: 0.5)\n"
        << "      --margin <n>       drop: drop detections within n px of an interior tile edge (default: 8)\n"
        << "      --pre-scale <f>    downscale the image by f (0 < f <= 1) before tiling (default: 1)\n"
        << "  -w, --workers <n>      CPU: tiles run in parallel (default: one per core, never more than tiles)\n"
        << "                         GPU: batches in flight at once (default: 2)\n"
        << "  -t, --threads <n>      ncnn threads per tile (default: cores / workers)\n"
        << "  -j, --cores <n>        total thread budget (default: physical CPU cores)\n"
        << "      --gpu              use Vulkan (needs a build with -DSAHI_VULKAN=ON)\n"
        << "  -b, --batch <n>        GPU: tiles recorded into one Vulkan submission (default: 8)\n"
        << "      --precision <p>    GPU: fp32 (default), mixed (fp16 storage, fp32 arithmetic) or fp16\n"
        << "                         (fp16 storage and arithmetic: fastest, but YOLOv9 activations can\n"
        << "                         overflow fp16, which loses detections)\n"
        << "      --conf <c>         confidence threshold (default: 0.25)\n"
        << "      --iou <i>          NMS IoU threshold per tile, and for the final merge with drop (default: 0.45)\n"
        << "      --box <fmt>        box format in the model output: xyxy (LibreYOLO) or cxcywh\n"
        << "                         (default: from metadata.yaml, else detected from the output)\n"
        << "      --pad <mode>       letterbox placement: center or topleft (LibreYOLO checkpoints)\n"
        << "                         (default: letterbox_pad from metadata.yaml, else center)\n"
        << "      --in <blob>        input blob name (default: the model's first input, e.g. in0)\n"
        << "      --out <blob>       output blob name (default: the model's first output, e.g. out0)\n";
}

static bool parse_args(int argc, char** argv, Options& opt) {
    std::vector<std::string> positional;
    bool overlap_given = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        const char* v = nullptr;
        if (a == "-h" || a == "--help") return false;
        else if (a == "-o" || a == "--output")    { if (!(v = next("--output")))  return false; opt.output = v; }
        else if (a == "--csv")                    { if (!(v = next("--csv")))     return false; opt.csv_path = v; }
        else if (a == "-n" || a == "--names")     { if (!(v = next("--names")))   return false; opt.names_path = v; }
        else if (a == "-r" || a == "--recursive") { opt.recursive = true; }
        else if (a == "-q" || a == "--quiet")     { opt.quiet = true; }
        else if (a == "--no-panel")               { opt.panel = false; }
        else if (a == "-s" || a == "--size")      { if (!(v = next("--size")))    return false; opt.size = std::atoi(v); }
        else if (a == "--stride")                 { if (!(v = next("--stride")))  return false; opt.stride = std::atoi(v); }
        else if (a == "--overlap")                { if (!(v = next("--overlap"))) return false; opt.overlap = std::strtof(v, nullptr); overlap_given = true; }
        else if (a == "--merge")                  { if (!(v = next("--merge")))   return false; opt.merge = v; }
        else if (a == "--match")                  { if (!(v = next("--match")))   return false; opt.match = v; }
        else if (a == "--match-thresh")           { if (!(v = next("--match-thresh"))) return false; opt.match_thresh = std::strtof(v, nullptr); }
        else if (a == "-b" || a == "--batch")     { if (!(v = next("--batch")))   return false; opt.batch = std::atoi(v); }
        else if (a == "--precision")              { if (!(v = next("--precision"))) return false; opt.precision = v; }
        else if (a == "--margin")                 { if (!(v = next("--margin")))  return false; opt.margin = std::atoi(v); }
        else if (a == "--pre-scale")              { if (!(v = next("--pre-scale"))) return false; opt.pre_scale = std::strtof(v, nullptr); }
        else if (a == "-w" || a == "--workers")   { if (!(v = next("--workers"))) return false; opt.workers = std::atoi(v); }
        else if (a == "-t" || a == "--threads")   { if (!(v = next("--threads"))) return false; opt.threads_per_worker = std::atoi(v); }
        else if (a == "-j" || a == "--cores")     { if (!(v = next("--cores")))   return false; opt.cores = std::atoi(v); }
        else if (a == "--gpu")                    { opt.gpu = true; }
        else if (a == "--conf")                   { if (!(v = next("--conf")))    return false; opt.conf = std::strtof(v, nullptr); }
        else if (a == "--iou")                    { if (!(v = next("--iou")))     return false; opt.nms_iou = std::strtof(v, nullptr); }
        else if (a == "--box")                    { if (!(v = next("--box")))     return false; opt.box = v; }
        else if (a == "--pad")                    { if (!(v = next("--pad")))     return false; opt.pad = v; }
        else if (a == "--in")                     { if (!(v = next("--in")))      return false; opt.in_blob = v; }
        else if (a == "--out")                    { if (!(v = next("--out")))     return false; opt.out_blob = v; }
        else if (!a.empty() && a[0] == '-')       { std::cerr << "Unknown option: " << a << "\n"; return false; }
        else positional.push_back(a);
    }
    if (opt.size != 0 && opt.size < 32) {
        std::cerr << "--size must be at least 32\n";
        return false;
    }
    if (opt.stride < 0) { std::cerr << "--stride must be positive\n"; return false; }
    if (overlap_given && !(opt.overlap >= 0.0f && opt.overlap < 1.0f)) { std::cerr << "--overlap must be in [0, 1)\n"; return false; }
    if (overlap_given && opt.stride > 0) { std::cerr << "Give either --overlap or --stride, not both\n"; return false; }
    if (opt.merge != "drop" && opt.merge != "nmm" && opt.merge != "nms") { std::cerr << "--merge must be drop, nmm or nms\n"; return false; }
    if (opt.match != "ios" && opt.match != "iou") { std::cerr << "--match must be ios or iou\n"; return false; }
    if (!(opt.match_thresh >= 0.0f && opt.match_thresh <= 1.0f)) { std::cerr << "--match-thresh must be in [0, 1]\n"; return false; }
    if (opt.batch < 1) { std::cerr << "--batch must be at least 1\n"; return false; }
    if (opt.precision != "fp32" && opt.precision != "mixed" && opt.precision != "fp16") {
        std::cerr << "--precision must be fp32, mixed or fp16\n";
        return false;
    }
    if (opt.margin < 0) { std::cerr << "--margin must be 0 or more\n"; return false; }
    if (!(opt.pre_scale > 0.0f && opt.pre_scale <= 1.0f)) { std::cerr << "--pre-scale must be in (0, 1]\n"; return false; }
    if (opt.box != "auto" && opt.box != "xyxy" && opt.box != "cxcywh") { std::cerr << "--box must be xyxy or cxcywh\n"; return false; }
    if (opt.pad != "auto" && opt.pad != "center" && opt.pad != "topleft") { std::cerr << "--pad must be center or topleft\n"; return false; }
    // Fixed order: <model.param> <model.bin> <image|dir> ...
    if (positional.size() < 3) {
        std::cerr << "Expected <model.param> <model.bin> and at least one image or directory\n";
        return false;
    }
    auto has_ext = [](const std::string& f, const char* ext) {
        std::string e = fs::path(f).extension().string();
        std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return e == ext;
    };
    if (!has_ext(positional[0], ".param")) {
        std::cerr << "First argument must be the model's .param file (got " << positional[0] << ")\n";
        return false;
    }
    if (!has_ext(positional[1], ".bin")) {
        std::cerr << "Second argument must be the model's .bin file (got " << positional[1] << ")\n";
        return false;
    }
    opt.param = positional[0];
    opt.bin = positional[1];
    opt.inputs.assign(positional.begin() + 2, positional.end());
    return true;
}

static bool check_model_files(const fs::path& param, const fs::path& bin) {
    std::error_code ec;
    if (!fs::is_regular_file(param, ec)) { std::cerr << "Model file not found: " << param << "\n"; return false; }
    if (!fs::is_regular_file(bin, ec))   { std::cerr << "Weights file not found: " << bin << "\n"; return false; }
    return true;
}

static bool is_image_file(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    static const char* exts[] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"};
    for (const char* e : exts) if (ext == e) return true;
    return false;
}

// Expand the command-line inputs into a list of image files.
static std::vector<fs::path> collect_images(const std::vector<std::string>& inputs, bool recursive) {
    std::vector<fs::path> files;
    for (const auto& in : inputs) {
        std::error_code ec;
        fs::path p(in);
        if (fs::is_directory(p, ec)) {
            std::vector<fs::path> found;
            auto add = [&](const fs::directory_entry& e) {
                if (e.is_regular_file(ec) && is_image_file(e.path())) found.push_back(e.path());
            };
            if (recursive) {
                for (const auto& e : fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied, ec)) add(e);
            } else {
                for (const auto& e : fs::directory_iterator(p, ec)) add(e);
            }
            std::sort(found.begin(), found.end());
            if (found.empty()) std::cerr << "Warning: no images found in " << p << "\n";
            files.insert(files.end(), found.begin(), found.end());
        } else if (fs::exists(p, ec)) {
            files.push_back(p);
        } else {
            std::cerr << "Warning: input not found, skipping: " << in << "\n";
        }
    }
    return files;
}

// Read class names: line N (1-based) is the name of class N-1. Surrounding
// whitespace and Windows line endings are stripped. Empty lines are kept, so
// line numbers stay aligned with class ids. A UTF-8 byte-order mark is ignored.
static bool load_class_names(const std::string& path, std::vector<std::string>& names) {
    std::ifstream f(path);
    if (!f) return false;
    names.clear();
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        if (first && line.size() >= 3 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        first = false;
        const auto b = line.find_first_not_of(" \t\r\n");
        const auto e = line.find_last_not_of(" \t\r\n");
        names.push_back(b == std::string::npos ? std::string() : line.substr(b, e - b + 1));
    }
    while (!names.empty() && names.back().empty()) names.pop_back();
    return true;
}

// What a metadata.yaml next to the .param can tell us. Exporters such as
// LibreYOLO write one with the class names, input size and letterbox placement.
struct ModelMetadata {
    std::vector<std::string> names;
    int imgsz = 0;
    std::string letterbox_pad;  // "center" / "topleft" (LibreYOLO)
    std::string model_family;   // e.g. "yolo9", "yolo9_e2e" (LibreYOLO)
    bool libreyolo = false;     // written by LibreYOLO (boxes are xyxy)
};

// Minimal reader for that file: flat "key: value" lines plus the `names`
// mapping (0: person / '0': person) and `imgsz` (640, [640, 640] or a list).
static ModelMetadata read_model_metadata(const fs::path& path) {
    ModelMetadata md;
    std::ifstream f(path);
    if (!f) return md;
    auto trim = [](std::string t) {
        const auto b = t.find_first_not_of(" \t\r");
        const auto e = t.find_last_not_of(" \t\r");
        return b == std::string::npos ? std::string() : t.substr(b, e - b + 1);
    };
    auto unquote = [](std::string t) {
        if (t.size() >= 2 && (t.front() == '\'' || t.front() == '"') && t.back() == t.front()) t = t.substr(1, t.size() - 2);
        return t;
    };
    std::map<int, std::string> by_id;
    std::string section, line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim(line).empty() || trim(line)[0] == '#') continue;
        const bool indented = line[0] == ' ' || line[0] == '\t' || line[0] == '-';
        const std::string t = trim(line);
        if (!indented) {
            const auto colon = t.find(':');
            section = colon == std::string::npos ? "" : unquote(trim(t.substr(0, colon)));
            const std::string rest = colon == std::string::npos ? "" : unquote(trim(t.substr(colon + 1)));
            if (section == "imgsz" && !rest.empty()) {  // imgsz: 640 or imgsz: [640, 640]
                const auto d = rest.find_first_of("0123456789");
                if (d != std::string::npos) md.imgsz = std::atoi(rest.c_str() + d);
            } else if (section == "letterbox_pad") {
                md.letterbox_pad = rest;
            } else if (section == "model_family") {
                md.model_family = rest;
            } else if (section == "libreyolo_version") {
                md.libreyolo = true;
            }
            continue;
        }
        if (section == "imgsz" && t[0] == '-' && md.imgsz == 0) {  // block list: "- 640"
            md.imgsz = std::atoi(trim(t.substr(1)).c_str());
        } else if (section == "names") {
            const auto colon = t.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = unquote(trim(t.substr(0, colon)));
            if (key.empty() || key.find_first_not_of("0123456789") != std::string::npos) continue;
            by_id[std::atoi(key.c_str())] = unquote(trim(t.substr(colon + 1)));
        }
    }
    if (!by_id.empty()) {
        md.names.assign(static_cast<size_t>(by_id.rbegin()->first) + 1, std::string());
        for (const auto& kv : by_id) md.names[kv.first] = kv.second;
    }
    return md;
}

static std::string class_label(const std::vector<std::string>& names, int id) {
    if (id >= 0 && static_cast<size_t>(id) < names.size() && !names[id].empty()) return names[id];
    return "class " + std::to_string(id);
}

static std::string csv_escape(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) { if (c == '"') out += '"'; out += c; }
    return out + "\"";
}

// ---------------------------------------------------------------------------
// Tiling
// ---------------------------------------------------------------------------

// Number of tile positions along one axis so that the last tile ends exactly
// at the image border, without duplicate tiles.
static int tile_count(int length, int size, int stride) {
    if (length <= size) return 1;
    return (length - size + stride - 1) / stride + 1;
}

// Tile grid over an image of at least size x size pixels: a row/column every
// `stride` pixels, the last one clamped to the border. Only coordinates are
// produced; tiles are read in place from the image.
static std::vector<Region> tile_grid(int img_w, int img_h, int size, int stride) {
    std::vector<Region> tiles;
    const int nx = tile_count(img_w, size, stride);
    const int ny = tile_count(img_h, size, stride);
    tiles.reserve(static_cast<size_t>(nx) * ny);
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            const int x = std::max(0, std::min(c * stride, img_w - size));
            const int y = std::max(0, std::min(r * stride, img_h - size));
            tiles.push_back({x, y, std::min(size, img_w), std::min(size, img_h)});
        }
    }
    return tiles;
}

// Class-aware NMS within one tile: classes don't suppress each other.
// Output order is deterministic (sorted by class id).
static std::vector<Detection> apply_class_aware_nms(const std::vector<Detection>& raw_dets,
                                                    float conf_threshold, float nms_iou_threshold) {
    std::vector<Detection> final_dets;
    if (raw_dets.empty()) return final_dets;

    std::map<int, std::vector<size_t>> class_indices;
    for (size_t i = 0; i < raw_dets.size(); ++i) class_indices[raw_dets[i].class_id].push_back(i);

    std::vector<const std::vector<size_t>*> groups;
    groups.reserve(class_indices.size());
    for (const auto& kv : class_indices) groups.push_back(&kv.second);

    std::vector<std::vector<Detection>> kept(groups.size());

    for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
        const auto& indices = *groups[g];
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        boxes.reserve(indices.size());
        scores.reserve(indices.size());
        for (size_t idx : indices) {
            const auto& b = raw_dets[idx].box;
            boxes.emplace_back(b.x, b.y, b.width, b.height);
            scores.push_back(raw_dets[idx].confidence);
        }
        std::vector<int> keep_indices;
        cv::dnn::NMSBoxes(boxes, scores, conf_threshold, nms_iou_threshold, keep_indices);
        kept[g].reserve(keep_indices.size());
        for (int k : keep_indices) kept[g].push_back(raw_dets[indices[k]]);
    }

    for (auto& v : kept) final_dets.insert(final_dets.end(), v.begin(), v.end());
    return final_dets;
}

struct ModelInfo {
    std::string in_blob;
    std::string out_blob;
    int size = 640;
    bool xyxy = false;     // output boxes are x1,y1,x2,y2 (else cx,cy,w,h)
    bool topleft = false;  // letterbox image in the top-left corner (else centred)
};

// View the head output as (features x anchors). ncnn gives [4 + nc, N] as
// h = 4 + nc, w = N; the transposed layout (anchors x features) is detected
// automatically, since there are always far more anchors than features.
struct HeadView {
    ncnn::Mat out;
    bool feature_rows = true;
    int n_feat = 0, n_anchor = 0;
    float at(int f, int a) const { return feature_rows ? out.row(f)[a] : out.row(a)[f]; }
};

static bool make_head_view(const ncnn::Mat& out_raw, HeadView& v) {
    v.out = out_raw;
    if (v.out.dims == 3 && v.out.c == 1) v.out = v.out.channel(0);
    if (v.out.dims != 2) {
        std::fprintf(stderr, "Unexpected output shape (dims=%d, w=%d, h=%d, c=%d); expected 2D (4+classes) x anchors\n",
                     v.out.dims, v.out.w, v.out.h, v.out.c);
        return false;
    }
    v.feature_rows = v.out.h <= v.out.w;
    v.n_feat = v.feature_rows ? v.out.h : v.out.w;
    v.n_anchor = v.feature_rows ? v.out.w : v.out.h;
    if (v.n_feat < 5) {
        std::fprintf(stderr, "Output has %d features per anchor; expected 4 box values + class scores\n", v.n_feat);
        return false;
    }
    return true;
}

// Corner boxes always satisfy x2 >= x1 and y2 >= y1. With centre boxes, many
// anchors have a centre further from the origin than the box is wide, so the
// same test fails somewhere among the thousands of anchors.
static bool looks_like_xyxy(const HeadView& v) {
    for (int a = 0; a < v.n_anchor; ++a) {
        if (v.at(2, a) < v.at(0, a) || v.at(3, a) < v.at(1, a)) return false;
    }
    return true;
}

// Decode a YOLOv9-style head: (4 + num_classes) x num_anchors. Rows are the
// box (x1,y1,x2,y2 or cx,cy,w,h, in letterboxed input pixels), then one
// sigmoid-activated score per class.
static bool decode_yolo(const ncnn::Mat& out_raw, bool xyxy, float conf, float scale, int pad_l, int pad_t,
                        const Region& r, std::vector<Detection>& dets) {
    HeadView v;
    if (!make_head_view(out_raw, v)) return false;
    const int n_cls = v.n_feat - 4;
    auto at = [&](int f, int a) { return v.at(f, a); };

    // Best class per anchor. In the usual (features x anchors) layout each class
    // is one contiguous row, so scan row by row (sequential memory, vectorizes)
    // instead of jumping a whole row per class for every anchor.
    std::vector<float> best_score(v.n_anchor);
    std::vector<int> best_cls(v.n_anchor, 0);
    if (v.feature_rows) {
        const float* row = v.out.row(4);
        std::copy(row, row + v.n_anchor, best_score.begin());
        for (int c = 1; c < n_cls; ++c) {
            row = v.out.row(4 + c);
            for (int a = 0; a < v.n_anchor; ++a) {
                if (row[a] > best_score[a]) { best_score[a] = row[a]; best_cls[a] = c; }
            }
        }
    } else {
        for (int a = 0; a < v.n_anchor; ++a) {
            const float* p = v.out.row(a) + 4;
            int best = 0;
            for (int c = 1; c < n_cls; ++c) if (p[c] > p[best]) best = c;
            best_score[a] = p[best];
            best_cls[a] = best;
        }
    }

    for (int a = 0; a < v.n_anchor; ++a) {
        if (best_score[a] < conf) continue;
        float bx1, by1, bx2, by2;
        if (xyxy) {
            bx1 = at(0, a); by1 = at(1, a); bx2 = at(2, a); by2 = at(3, a);
        } else {
            const float cx = at(0, a), cy = at(1, a), w = at(2, a), h = at(3, a);
            bx1 = cx - 0.5f * w; by1 = cy - 0.5f * h; bx2 = cx + 0.5f * w; by2 = cy + 0.5f * h;
        }
        // Undo the letterbox, clamp to the region, then shift to image coordinates
        float x1 = std::clamp((bx1 - pad_l) / scale, 0.0f, static_cast<float>(r.width));
        float y1 = std::clamp((by1 - pad_t) / scale, 0.0f, static_cast<float>(r.height));
        float x2 = std::clamp((bx2 - pad_l) / scale, 0.0f, static_cast<float>(r.width));
        float y2 = std::clamp((by2 - pad_t) / scale, 0.0f, static_cast<float>(r.height));
        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) continue;

        Detection d;
        d.box = cv::Rect2f(x1 + r.x, y1 + r.y, x2 - x1, y2 - y1);
        d.confidence = best_score[a];
        d.class_id = best_cls[a];
        dets.push_back(d);
    }
    return true;
}

// Letterbox one region of the image to size x size (gray 114 padding, centred or top-left),
// run YOLOv9 and return its detections (after per-region NMS) in image coordinates.
// Uses its own Extractor, so it is safe to call concurrently on the same Net.
// Per-worker memory pools, reused for every tile and image. By default all
// extractors share the network's one locked pool, so concurrent tiles would
// queue on its mutex; this is the setup ncnn's own benchmark uses.
struct WorkerPools {
    ncnn::UnlockedPoolAllocator blob;
    ncnn::PoolAllocator workspace;
    WorkerPools() {
        blob.set_size_compare_ratio(0.f);
        workspace.set_size_compare_ratio(0.f);
    }
};

// One region's network input and how it maps back to the image.
struct RegionInput {
    ncnn::Mat in;  // 3 x size x size, RGB, 0..1
    float scale = 1.0f;
    int pad_l = 0, pad_t = 0;
};

static void prepare_region(const ModelInfo& mi, const cv::Mat& bgr, const Region& r, RegionInput& t) {
    const int S = mi.size;
    t.scale = std::min(static_cast<float>(S) / r.width, static_cast<float>(S) / r.height);
    const int nw = std::min(S, std::max(1, static_cast<int>(r.width * t.scale)));
    const int nh = std::min(S, std::max(1, static_cast<int>(r.height * t.scale)));
    t.pad_l = mi.topleft ? 0 : (S - nw) / 2;
    t.pad_t = mi.topleft ? 0 : (S - nh) / 2;

    // Read the region straight from the BGR image (row stride = full image row), convert to RGB
    const unsigned char* src = bgr.ptr<unsigned char>(r.y) + static_cast<size_t>(r.x) * 3;
    ncnn::Mat resized = ncnn::Mat::from_pixels_resize(src, ncnn::Mat::PIXEL_BGR2RGB, r.width, r.height,
                                                      static_cast<int>(bgr.step[0]), nw, nh);
    ncnn::copy_make_border(resized, t.in, t.pad_t, S - nh - t.pad_t, t.pad_l, S - nw - t.pad_l,
                           ncnn::BORDER_CONSTANT, 114.0f);
    const float norm[3] = {1 / 255.0f, 1 / 255.0f, 1 / 255.0f};
    t.in.substract_mean_normalize(nullptr, norm);
}

// Decode one region's head output and suppress within the region: the head
// predicts many overlapping boxes per object.
static bool finish_region(const ncnn::Mat& raw, const ModelInfo& mi, const RegionInput& t, const Region& r,
                          float conf, float nms_iou, std::vector<Detection>& out) {
    std::vector<Detection> dets;
    if (!decode_yolo(raw, mi.xyxy, conf, t.scale, t.pad_l, t.pad_t, r, dets)) return false;
    std::vector<Detection> kept = apply_class_aware_nms(dets, conf, nms_iou);
    out.insert(out.end(), kept.begin(), kept.end());
    return true;
}

static bool detect_region(const ncnn::Net& net, const ModelInfo& mi, const cv::Mat& bgr,
                          const Region& r, float conf, float nms_iou, WorkerPools* pools,
                          std::vector<Detection>& out) {
    RegionInput t;
    prepare_region(mi, bgr, r, t);

    ncnn::Extractor ex = net.create_extractor();
    if (pools) {
        ex.set_blob_allocator(&pools->blob);
        ex.set_workspace_allocator(&pools->workspace);
    }
    if (ex.input(mi.in_blob.c_str(), t.in) != 0) {
        std::fprintf(stderr, "Cannot feed input blob '%s'\n", mi.in_blob.c_str());
        return false;
    }
    ncnn::Mat raw;
    if (ex.extract(mi.out_blob.c_str(), raw) != 0) {
        std::fprintf(stderr, "Inference failed on region (%d,%d %dx%d)\n", r.x, r.y, r.width, r.height);
        return false;
    }
    return finish_region(raw, mi, t, r, conf, nms_iou, out);
}

#if NCNN_VULKAN
// Run several regions in one Vulkan submission: every region's upload,
// network and download are recorded into one command buffer, which is
// submitted and waited on once. This saves a submit + fence wait per tile and
// lets the GPU run the tiles back to back. Each region gets its own blob
// allocator from the device's pool, so lightmode's early release of one
// network's intermediate blobs cannot hand memory to another network that is
// recorded in the same command buffer. `out[k]` receives region k's
// detections (after per-region NMS). Safe to call concurrently.
static bool detect_regions_gpu(const ncnn::Net& net, const ModelInfo& mi, const cv::Mat& bgr,
                               const Region* regions, int n, float conf, float nms_iou,
                               std::vector<Detection>* out) {
    const ncnn::VulkanDevice* vkdev = net.vulkan_device();
    std::vector<RegionInput> inputs(n);
    for (int k = 0; k < n; ++k) prepare_region(mi, bgr, regions[k], inputs[k]);

    std::vector<ncnn::VkAllocator*> blob_alloc(n, nullptr);
    ncnn::VkAllocator* staging_alloc = vkdev->acquire_staging_allocator();
    std::vector<ncnn::Mat> raw(n);
    int ret = 0;
    {
        ncnn::VkCompute cmd(vkdev);
        std::vector<ncnn::Extractor> exs;
        exs.reserve(n);
        std::vector<ncnn::VkMat> in_gpu(n), out_gpu(n);
        for (int k = 0; k < n && ret == 0; ++k) {
            blob_alloc[k] = vkdev->acquire_blob_allocator();
            ncnn::Option o = net.opt;
            o.blob_vkallocator = blob_alloc[k];
            o.workspace_vkallocator = blob_alloc[k];
            o.staging_vkallocator = staging_alloc;
            cmd.record_upload(inputs[k].in, in_gpu[k], o);

            exs.push_back(net.create_extractor());
            ncnn::Extractor& ex = exs.back();
            ex.set_blob_vkallocator(blob_alloc[k]);
            ex.set_workspace_vkallocator(blob_alloc[k]);
            ex.set_staging_vkallocator(staging_alloc);
            if (ex.input(mi.in_blob.c_str(), in_gpu[k]) != 0) {
                std::fprintf(stderr, "Cannot feed input blob '%s'\n", mi.in_blob.c_str());
                ret = -1;
                break;
            }
            if (ex.extract(mi.out_blob.c_str(), out_gpu[k], cmd) != 0) {
                ret = -1;
                break;
            }
            cmd.record_download(out_gpu[k], raw[k], o);
        }
        if (ret == 0) ret = cmd.submit_and_wait();
        // The extractors and GPU mats go out of scope here, before their allocators are returned
    }
    for (ncnn::VkAllocator* a : blob_alloc) if (a) vkdev->reclaim_blob_allocator(a);
    vkdev->reclaim_staging_allocator(staging_alloc);
    if (ret != 0) {
        std::fprintf(stderr, "Vulkan inference failed on a batch of %d region(s) from (%d,%d)\n", n,
                     regions[0].x, regions[0].y);
        return false;
    }

    for (int k = 0; k < n; ++k) {
        // As Extractor::extract(Mat) does: unpack and widen to fp32 if needed
        ncnn::Mat m = raw[k];
        if (m.elempack != 1) {
            ncnn::Mat unpacked;
            ncnn::convert_packing(m, unpacked, 1, net.opt);
            m = unpacked;
        }
        if (m.elembits() == 16) {
            ncnn::Mat fp32;
            ncnn::cast_float16_to_float32(m, fp32, net.opt);
            m = fp32;
        }
        if (m.empty() || !finish_region(m, mi, inputs[k], regions[k], conf, nms_iou, out[k])) return false;
    }
    return true;
}
#endif

// How the thread budget is spread over the tiles. ncnn's convolution layers
// fix their thread count when the model is loaded (weights are pre-arranged
// for it), so the split is chosen once at startup, not per image.
struct ThreadPlan {
    int workers = 1;   // tiles in flight at once (outer OpenMP)
    int threads = 1;   // ncnn threads per tile (inner OpenMP)
};

// Default: one tile per core with ncnn single-threaded. Tiling produces many
// equal tiles, and this scales almost linearly with no nested OpenMP teams and
// no idle spin-waiting; ncnn's per-layer threading scales worse on one small
// 640x640 tile. -w / -t override.
static ThreadPlan plan_threads(int cores, const Options& opt) {
    ThreadPlan p;
    p.workers = opt.workers > 0 ? opt.workers : cores;
    p.threads = opt.threads_per_worker > 0 ? opt.threads_per_worker : std::max(1, cores / p.workers);
#ifndef _OPENMP
    p.workers = 1;
#endif
    return p;
}

// The image the tiles are cut from: optionally downscaled (fewer tiles), and
// padded bottom/right with gray to at least one tile, so small images still
// give a valid full-size tile. Padding at bottom/right keeps coordinates
// unchanged. `inv_scale` maps work-image coordinates back to the original.
static cv::Mat make_work_image(const cv::Mat& bgr, int size, float pre_scale, float& inv_scale) {
    cv::Mat work = bgr;
    inv_scale = 1.0f;
    if (pre_scale > 0.0f && pre_scale < 1.0f) {
        cv::resize(bgr, work, cv::Size(), pre_scale, pre_scale, cv::INTER_AREA);
        inv_scale = static_cast<float>(bgr.cols) / work.cols;  // exact for the rounded size
    }
    if (work.cols < size || work.rows < size) {
        cv::Mat padded;
        cv::copyMakeBorder(work, padded, 0, std::max(0, size - work.rows), 0, std::max(0, size - work.cols),
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        work = padded;
    }
    return work;
}

// Final cross-tile merge for --merge nmm/nms, as in the SAHI library
// (GREEDYNMM / NMS with an IOS or IOU match metric). Objects cut by a tile
// edge show up as a full box from one tile plus a fragment from the
// neighbour; a fragment lies mostly inside the full box, so intersection over
// the smaller area (IOS) catches it where IoU does not. With NMM, matched
// boxes are merged into their union (two halves of one object become one box)
// and keep the best score; with NMS they are dropped. Per class, highest score
// first; output order is deterministic.
static std::vector<Detection> merge_detections(const std::vector<Detection>& dets, const Options& opt) {
    const bool use_ios = opt.match == "ios";
    const bool merge_boxes = opt.merge == "nmm";
    auto overlap = [&](const cv::Rect2f& a, const cv::Rect2f& b) {
        const float ix = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
        const float iy = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
        if (ix <= 0.0f || iy <= 0.0f) return 0.0f;
        const float inter = ix * iy, area_a = a.width * a.height, area_b = b.width * b.height;
        const float denom = use_ios ? std::min(area_a, area_b) : (area_a + area_b - inter);
        return denom > 0.0f ? inter / denom : 0.0f;
    };

    std::map<int, std::vector<size_t>> by_class;
    for (size_t i = 0; i < dets.size(); ++i) by_class[dets[i].class_id].push_back(i);
    std::vector<Detection> out;
    for (auto& kv : by_class) {
        std::vector<size_t>& order = kv.second;
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return dets[a].confidence > dets[b].confidence; });
        std::vector<char> used(order.size(), 0);
        for (size_t i = 0; i < order.size(); ++i) {
            if (used[i]) continue;
            Detection keep = dets[order[i]];
            const cv::Rect2f ref = keep.box;  // match against the original box, as SAHI does
            float x1 = ref.x, y1 = ref.y, x2 = ref.x + ref.width, y2 = ref.y + ref.height;
            for (size_t j = i + 1; j < order.size(); ++j) {
                if (used[j]) continue;
                const cv::Rect2f& b = dets[order[j]].box;
                if (overlap(ref, b) <= opt.match_thresh) continue;
                used[j] = 1;
                if (merge_boxes) {
                    x1 = std::min(x1, b.x); y1 = std::min(y1, b.y);
                    x2 = std::max(x2, b.x + b.width); y2 = std::max(y2, b.y + b.height);
                }
            }
            keep.box = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
            out.push_back(keep);
        }
    }
    return out;
}

// Detect on all tiles of one image and merge. Results go into per-tile slots
// and are concatenated in order, so the output does not depend on thread
// scheduling. `wide` (all cores in one extraction) is used when the image is a
// single tile and the tile plan would leave cores idle; it is null otherwise.
// On the GPU, tiles go in batches of up to `batch` per Vulkan submission, with
// `plan.workers` batches in flight at once.
static std::vector<Detection> run_tiled(const ncnn::Net& net, const ncnn::Net* wide, const ModelInfo& mi,
                                        const cv::Mat& work, const std::vector<Region>& tiles, float inv_scale,
                                        int img_w, int img_h, const ThreadPlan& plan, bool use_gpu, int batch,
                                        std::vector<std::unique_ptr<WorkerPools>>& pools, bool use_pools,
                                        const Options& opt, size_t& n_raw, int& failed, ThreadPlan& used,
                                        int& n_batches) {
    std::vector<std::vector<Detection>> per_tile(tiles.size());
    int n_failed = 0;
    const float margin = static_cast<float>(opt.margin);
    const bool drop_edges = opt.merge == "drop";
    n_batches = 0;

    // With --merge drop, objects touching an *interior* tile edge are dropped:
    // with 50% overlap the neighbouring tile sees them whole. Objects on a real
    // image edge are kept. With nmm/nms every detection is kept. Coordinates
    // stay in the work image.
    auto keep_tile_dets = [&](int i, const std::vector<Detection>& dets) {
        const Region& r = tiles[i];
        auto& out = per_tile[i];
        if (!drop_edges) {
            out = dets;
            return;
        }
        const bool left_interior = r.x > 0;
        const bool top_interior = r.y > 0;
        const bool right_interior = r.x + r.width < work.cols;
        const bool bottom_interior = r.y + r.height < work.rows;
        out.reserve(dets.size());
        for (const Detection& d : dets) {
            const float x0 = d.box.x - r.x, y0 = d.box.y - r.y;  // tile-local
            const float x1 = x0 + d.box.width, y1 = y0 + d.box.height;
            if (left_interior && x0 <= margin) continue;
            if (top_interior && y0 <= margin) continue;
            if (right_interior && x1 >= r.width - margin) continue;
            if (bottom_interior && y1 >= r.height - margin) continue;
            out.push_back(d);
        }
    };
    auto process = [&](const ncnn::Net& n, int i, WorkerPools* wp) {
        std::vector<Detection> dets;
        if (!detect_region(n, mi, work, tiles[i], opt.conf, opt.nms_iou, wp, dets)) return false;
        keep_tile_dets(i, dets);
        return true;
    };

    if (use_gpu) {
#if NCNN_VULKAN
        // Split the tiles into the fewest batches of at most `batch`, as even as possible
        const int n_tiles = static_cast<int>(tiles.size());
        n_batches = (n_tiles + batch - 1) / batch;
        std::vector<int> start(n_batches + 1, 0);
        for (int b = 0; b <= n_batches; ++b) start[b] = static_cast<int>(static_cast<long long>(n_tiles) * b / n_batches);
        const int n_workers = std::max(1, std::min(plan.workers, n_batches));
        used = {n_workers, plan.threads};
        (void)n_workers;

        #pragma omp parallel for num_threads(n_workers) schedule(dynamic, 1) reduction(+ : n_failed)
        for (int b = 0; b < n_batches; ++b) {
            const int s = start[b], n = start[b + 1] - start[b];
            std::vector<std::vector<Detection>> dets(n);
            if (!detect_regions_gpu(net, mi, work, &tiles[s], n, opt.conf, opt.nms_iou, dets.data())) {
                n_failed += n;
                continue;
            }
            for (int k = 0; k < n; ++k) keep_tile_dets(s + k, dets[k]);
        }
#endif
    } else if (tiles.size() == 1 && wide) {
        used = {1, wide->opt.num_threads};
        if (!process(*wide, 0, use_pools ? pools[0].get() : nullptr)) ++n_failed;
    } else {
        const int n_workers = std::max(1, std::min<int>(plan.workers, static_cast<int>(tiles.size())));
        used = {n_workers, plan.threads};
        (void)n_workers;  // unused without OpenMP

        #pragma omp parallel for num_threads(n_workers) schedule(dynamic, 1) reduction(+ : n_failed)
        for (int i = 0; i < static_cast<int>(tiles.size()); ++i) {
#ifdef _OPENMP
            WorkerPools* wp = use_pools ? pools[omp_get_thread_num()].get() : nullptr;
#else
            WorkerPools* wp = use_pools ? pools[0].get() : nullptr;
#endif
            if (!process(net, i, wp)) ++n_failed;
        }
    }
    failed = n_failed;

    // Back to original-image coordinates (undo the pre-scale), clipped to the
    // real image, i.e. without the gray padding.
    std::vector<Detection> all;
    const float max_x = static_cast<float>(img_w), max_y = static_cast<float>(img_h);
    for (auto& v : per_tile) {
        for (Detection d : v) {
            const float x0 = std::min(d.box.x * inv_scale, max_x);
            const float y0 = std::min(d.box.y * inv_scale, max_y);
            const float x1 = std::min((d.box.x + d.box.width) * inv_scale, max_x);
            const float y1 = std::min((d.box.y + d.box.height) * inv_scale, max_y);
            if (x1 - x0 < 1.0f || y1 - y0 < 1.0f) continue;
            d.box = cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
            all.push_back(d);
        }
    }
    n_raw = all.size();

    // drop: duplicates of objects seen whole by two overlapping tiles.
    // nmm/nms: also the fragments of objects cut by a tile edge.
    if (!drop_edges) return merge_detections(all, opt);
    return apply_class_aware_nms(all, opt.conf, opt.nms_iou);
}

// Stable, distinct BGR color per class: hues spaced by the golden ratio, so
// consecutive class ids land far apart on the color wheel.
static cv::Scalar class_color(int class_id) {
    const double hue = std::fmod(std::max(class_id, 0) * 0.618033988749895, 1.0);  // [0, 1)
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue * 180.0, 200, 240));  // OpenCV hue is 0..179
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(c[0], c[1], c[2]);
}

// Black text on light colors, white text on dark ones
static cv::Scalar text_color_for(const cv::Scalar& bg) {
    const double luma = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2];  // BGR
    return luma > 150.0 ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
}

// Draw boxes with "<class name> <score>" labels, one color per class
static void draw_detections(cv::Mat& bgr_image, const std::vector<Detection>& dets,
                            const std::vector<std::string>& names) {
    const int FONT = cv::FONT_HERSHEY_SIMPLEX;
    const double FONT_SCALE = 0.5;
    const int FONT_THICKNESS = 1;
    const int PAD = 3;

    for (const auto& det : dets) {
        cv::Rect box(static_cast<int>(std::round(det.box.x)), static_cast<int>(std::round(det.box.y)),
                     static_cast<int>(std::round(det.box.width)), static_cast<int>(std::round(det.box.height)));
        const cv::Scalar color = class_color(det.class_id);
        cv::rectangle(bgr_image, box, color, 2);

        char score[16];
        std::snprintf(score, sizeof(score), "%.2f", det.confidence);
        const std::string label = class_label(names, det.class_id) + " " + score;

        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS, &baseline);
        int bg_w = ts.width + 2 * PAD;
        int bg_h = ts.height + baseline + 2 * PAD;

        // Place the label above the box; if there's no room, put it just inside the top edge.
        int bg_x = std::clamp(box.x, 0, std::max(0, bgr_image.cols - bg_w));
        int bg_y = box.y - bg_h;
        if (bg_y < 0) bg_y = std::min(std::max(box.y, 0), std::max(0, bgr_image.rows - bg_h));

        cv::rectangle(bgr_image, cv::Rect(bg_x, bg_y, bg_w, bg_h), color, cv::FILLED);
        cv::putText(bgr_image, label, cv::Point(bg_x + PAD, bg_y + PAD + ts.height),
                    FONT, FONT_SCALE, text_color_for(color), FONT_THICKNESS, cv::LINE_AA);
    }
}

// Panel in the top-right corner listing every detection ("<class name> <score>",
// highest score first, with a swatch of the class color) on a darkened
// background. Text scales with the image, so it stays readable on large
// photos. If the list doesn't fit in the image height, the last line says how
// many more there are.
static void draw_detection_panel(cv::Mat& bgr_image, const std::vector<Detection>& dets,
                                 const std::vector<std::string>& names) {
    if (bgr_image.empty()) return;
    const double s = std::clamp(std::min(bgr_image.cols, bgr_image.rows) / 1000.0, 0.5, 2.5);
    const int FONT = cv::FONT_HERSHEY_SIMPLEX;
    const double FONT_SCALE = 0.6 * s;
    const int THICK = std::max(1, static_cast<int>(std::lround(s)));
    const int PAD = std::max(4, static_cast<int>(std::lround(8 * s)));     // panel padding
    const int MARGIN = std::max(4, static_cast<int>(std::lround(10 * s)));  // gap to the image edge
    const int GAP = std::max(2, static_cast<int>(std::lround(4 * s)));     // between lines

    int baseline = 0;
    const cv::Size ref = cv::getTextSize("Ag", FONT, FONT_SCALE, THICK, &baseline);
    const int text_h = ref.height + baseline;
    const int line_h = text_h + GAP;
    const int swatch = ref.height;

    std::vector<const Detection*> sorted;
    sorted.reserve(dets.size());
    for (const auto& d : dets) sorted.push_back(&d);
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const Detection* a, const Detection* b) { return a->confidence > b->confidence; });

    // Lines that fit: header + detections; the last slot becomes "+N more" if needed
    const int avail_h = bgr_image.rows - 2 * MARGIN - 2 * PAD + GAP;
    const int max_lines = std::max(1, avail_h / line_h);
    size_t shown = sorted.size();
    bool more = false;
    if (1 + shown > static_cast<size_t>(max_lines)) {
        shown = max_lines >= 2 ? static_cast<size_t>(max_lines - 2) : 0;
        more = true;
    }

    struct Line { std::string name, score; cv::Scalar color; bool swatch; };
    std::vector<Line> lines;
    lines.push_back({std::to_string(dets.size()) + (dets.size() == 1 ? " detection" : " detections"), "",
                     cv::Scalar(), false});
    for (size_t i = 0; i < shown; ++i) {
        char score[16];
        std::snprintf(score, sizeof(score), "%.2f", sorted[i]->confidence);
        lines.push_back({class_label(names, sorted[i]->class_id), score, class_color(sorted[i]->class_id), true});
    }
    if (more && max_lines >= 2) lines.push_back({"+" + std::to_string(sorted.size() - shown) + " more", "", cv::Scalar(), false});

    // Panel width: swatch + name + gap + right-aligned score
    const int col_gap = 2 * GAP + swatch / 2;
    int name_w = 0, score_w = 0;
    for (const auto& l : lines) {
        int b = 0;
        const int nw = cv::getTextSize(l.name, FONT, FONT_SCALE, THICK, &b).width + (l.swatch ? swatch + GAP * 2 : 0);
        name_w = std::max(name_w, nw);
        if (!l.score.empty()) score_w = std::max(score_w, cv::getTextSize(l.score, FONT, FONT_SCALE, THICK, &b).width);
    }
    const int panel_w = std::min(bgr_image.cols - 2 * MARGIN, 2 * PAD + name_w + (score_w ? col_gap + score_w : 0));
    const int panel_h = std::min(bgr_image.rows - 2 * MARGIN,
                                 2 * PAD + static_cast<int>(lines.size()) * line_h - GAP);
    if (panel_w <= 0 || panel_h <= 0) return;
    const cv::Rect panel(bgr_image.cols - MARGIN - panel_w, MARGIN, panel_w, panel_h);

    cv::Mat roi = bgr_image(panel);
    roi *= 0.35;  // darken what's underneath, keep it faintly visible

    const cv::Scalar WHITE(255, 255, 255), GRAY(200, 200, 200);
    for (size_t i = 0; i < lines.size(); ++i) {
        const Line& l = lines[i];
        const int top = panel.y + PAD + static_cast<int>(i) * line_h;
        const int text_y = top + ref.height;
        int x = panel.x + PAD;
        if (l.swatch) {
            cv::rectangle(bgr_image, cv::Rect(x, top, swatch, swatch), l.color, cv::FILLED);
            x += swatch + GAP * 2;
        }
        cv::putText(bgr_image, l.name, cv::Point(x, text_y), FONT, FONT_SCALE, l.swatch ? WHITE : GRAY, THICK,
                    cv::LINE_AA);
        if (!l.score.empty()) {
            int b = 0;
            const int sw = cv::getTextSize(l.score, FONT, FONT_SCALE, THICK, &b).width;
            cv::putText(bgr_image, l.score, cv::Point(panel.x + panel_w - PAD - sw, text_y), FONT, FONT_SCALE, WHITE,
                        THICK, cv::LINE_AA);
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 1;
    }

    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    const fs::path param_path(opt.param), bin_path(opt.bin);
    if (!check_model_files(param_path, bin_path)) return 1;

    // Class names, input size, box format and letterbox placement: command-line
    // options win; otherwise a metadata.yaml next to the .param; otherwise defaults.
    std::vector<std::string> class_names;
    const fs::path meta_path = param_path.parent_path() / "metadata.yaml";
    const ModelMetadata md = read_model_metadata(meta_path);
    const std::vector<std::string>& meta_names = md.names;
    const int meta_imgsz = md.imgsz;
    std::string names_source;
    if (!opt.names_path.empty()) {
        if (!load_class_names(opt.names_path, class_names)) {
            std::cerr << "Cannot read class names file: " << opt.names_path << "\n";
            return 1;
        }
        names_source = opt.names_path;
    } else if (!meta_names.empty()) {
        class_names = meta_names;
        names_source = meta_path.string();
    }
    if (opt.size == 0) opt.size = meta_imgsz >= 32 ? meta_imgsz : 640;

    std::vector<fs::path> images = collect_images(opt.inputs, opt.recursive);
    if (images.empty()) {
        std::cerr << "No input images.\n";
        return 1;
    }

    // Output naming: one image -> -o is a file; several -> -o is a directory.
    const bool single = images.size() == 1;
    fs::path out_file, out_dir;
    if (single) {
        out_file = opt.output.empty() ? fs::path("output.jpg") : fs::path(opt.output);
        if (fs::is_directory(out_file)) out_file /= images[0].stem().string() + "_det" + images[0].extension().string();
    } else {
        out_dir = opt.output.empty() ? fs::path("output") : fs::path(opt.output);
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        if (ec) {
            std::cerr << "Cannot create output directory " << out_dir << ": " << ec.message() << "\n";
            return 1;
        }
    }
    // Several inputs can share a file name (e.g. in different subdirectories with -r):
    // add _2, _3, ... so outputs never overwrite each other.
    std::map<std::string, int> used_names;
    auto output_for = [&](const fs::path& in) -> fs::path {
        if (single) return out_file;
        std::string base = in.stem().string() + "_det";
        std::string ext = in.extension().string();
        int& n = used_names[base + ext];
        std::string name = (++n == 1) ? base + ext : base + "_" + std::to_string(n) + ext;
        return out_dir / name;
    };

    // ---- Load the model once. One Net is shared by all workers: each tile gets
    //      its own Extractor, which ncnn allows concurrently. ----
    const int cores = opt.cores > 0 ? opt.cores : physical_cores();
    ThreadPlan plan = plan_threads(cores, opt);

    bool use_gpu = false;
    std::string device = "CPU";
    if (opt.gpu) {
#if NCNN_VULKAN
        if (ncnn::get_gpu_count() > 0) {
            use_gpu = true;
            device = std::string("Vulkan (") + ncnn::get_gpu_info(0).device_name() + ")";
        } else {
            std::cerr << "Warning: no Vulkan device found; using CPU\n";
        }
#else
        std::cerr << "Warning: built without Vulkan (configure with -DSAHI_VULKAN=ON); using CPU\n";
#endif
    }
    // GPU: a worker is a batch of tiles in flight. Two keep the GPU busy while
    // the CPU prepares and decodes the other batch; more mostly queue up.
    if (use_gpu) {
        if (opt.workers <= 0) plan.workers = 2;
#ifndef _OPENMP
        plan.workers = 1;
#endif
        if (opt.threads_per_worker <= 0) plan.threads = std::max(1, cores / plan.workers);
    }

    auto load_net = [&](ncnn::Net& n, int threads, bool concurrent) {
        n.opt.num_threads = threads;
        n.opt.lightmode = true;  // free intermediate blobs as soon as possible
        n.opt.use_vulkan_compute = use_gpu;
        if (use_gpu) {
            // ncnn's Vulkan path stores and computes in fp16 by default. Trained
            // YOLOv9 weights can push activations past fp16's range (65504), and the
            // resulting inf/NaN scores give no detections, so default to fp32.
            // Set before load_param: pipelines are chosen when the model loads.
            const bool fp16_storage = opt.precision != "fp32";
            const bool fp16_math = opt.precision == "fp16";
            n.opt.use_fp16_packed = fp16_storage;
            n.opt.use_fp16_storage = fp16_storage;
            n.opt.use_fp16_uniform = fp16_math;
            n.opt.use_fp16_arithmetic = fp16_math;
            n.opt.use_bf16_packed = false;
            n.opt.use_bf16_storage = false;
        }
        // With several tiles in flight, idle ncnn threads must not spin-wait
        // for work (default 20 ms): they would burn cores other tiles need.
        n.opt.openmp_blocktime = concurrent ? 0 : 20;
        if (n.load_param(param_path.string().c_str()) != 0) {
            std::cerr << "Failed to load " << param_path << "\n";
            return false;
        }
        if (n.load_model(bin_path.string().c_str()) != 0) {
            std::cerr << "Failed to load " << bin_path << "\n";
            return false;
        }
        return true;
    };

    ncnn::Net net;
    if (!load_net(net, plan.threads, plan.workers > 1)) return 1;

#ifdef _OPENMP
    // Nested OpenMP only when both levels have threads to use.
    omp_set_max_active_levels(plan.workers > 1 && plan.threads > 1 ? 2 : 1);
#endif

    // Images that fit in one tile get no tile parallelism; when the tile plan
    // leaves cores idle, those run on a second copy of the model loaded with
    // all cores. Loaded only when such an image first shows up.
    std::unique_ptr<ncnn::Net> wide_net;
    bool wide_tried = false;
    auto get_wide = [&]() -> const ncnn::Net* {
        if (use_gpu || plan.threads >= cores) return nullptr;
        if (!wide_tried) {
            wide_tried = true;
            auto n = std::make_unique<ncnn::Net>();
            if (load_net(*n, cores, false)) wide_net = std::move(n);
        }
        return wide_net.get();
    };

    // One memory pool pair per worker (CPU only; Vulkan uses its own allocators)
    const bool use_pools = !use_gpu;
    std::vector<std::unique_ptr<WorkerPools>> pools;
    for (int w = 0; w < std::max(1, plan.workers); ++w) pools.push_back(std::make_unique<WorkerPools>());

    ModelInfo mi;
    mi.size = opt.size;
    std::string pad_source = "default";
    if (opt.pad != "auto") {
        mi.topleft = opt.pad == "topleft";
        pad_source = "--pad";
    } else if (md.letterbox_pad == "topleft" || md.letterbox_pad == "center" || md.letterbox_pad == "centre") {
        mi.topleft = md.letterbox_pad == "topleft";
        pad_source = "metadata.yaml";
    }
    mi.in_blob = opt.in_blob;
    mi.out_blob = opt.out_blob;
    if (mi.in_blob.empty()) {
        if (net.input_names().empty()) { std::cerr << "Model has no input blob; pass --in\n"; return 1; }
        mi.in_blob = net.input_names()[0];
    }
    if (mi.out_blob.empty()) {
        if (net.output_names().empty()) { std::cerr << "Model has no output blob; pass --out\n"; return 1; }
        mi.out_blob = net.output_names()[0];
    }
    // Tile stride: --stride, else from --overlap, else 50% overlap for drop and
    // 20% (as in SAHI) for nmm/nms
    const float overlap = opt.overlap >= 0.0f ? opt.overlap : (opt.merge == "drop" ? 0.5f : 0.2f);
    const int stride = opt.stride > 0
                           ? opt.stride
                           : std::max(1, static_cast<int>(std::lround(mi.size * (1.0f - overlap))));

    // Check the blob names and output layout once, on a blank input, so a wrong
    // --in/--out or an unsupported model fails here instead of on every tile.
    // The same output tells us the box format when nothing else does.
    std::string box_source;
    {
        ncnn::Mat probe(mi.size, mi.size, 3);
        probe.fill(0.5f);
        ncnn::Extractor ex = net.create_extractor();
        ncnn::Mat out;
        if (ex.input(mi.in_blob.c_str(), probe) != 0 || ex.extract(mi.out_blob.c_str(), out) != 0) {
            std::cerr << "Cannot run the model with input '" << mi.in_blob << "' and output '" << mi.out_blob
                      << "'. Model inputs:";
            for (const char* n : net.input_names()) std::cerr << ' ' << n;
            std::cerr << " | outputs:";
            for (const char* n : net.output_names()) std::cerr << ' ' << n;
            std::cerr << "\nPass the right names with --in / --out.\n";
            return 1;
        }
        HeadView v;
        if (!make_head_view(out, v)) return 1;
        if (opt.box != "auto") {
            mi.xyxy = opt.box == "xyxy";
            box_source = "--box";
        } else if (md.libreyolo && md.model_family.rfind("yolo9", 0) == 0) {
            mi.xyxy = true;  // LibreYOLO's YOLOv9 head exports xyxy boxes
            box_source = "metadata.yaml";
        } else {
            mi.xyxy = looks_like_xyxy(v);
            box_source = "detected";
        }
    }

    const std::string plan_desc =
        use_gpu ? "batches of up to " + std::to_string(opt.batch) + " tile(s), " + std::to_string(plan.workers) +
                      " in flight, precision " + opt.precision
                : std::to_string(cores) + " cores: " + std::to_string(plan.workers) + " tile(s) in parallel x " +
                      std::to_string(plan.threads) + " thread(s)";
    std::string merge_desc;
    if (opt.merge == "drop") {
        merge_desc = "merge drop (edge margin " + std::to_string(opt.margin) + ", then NMS)";
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "merge %s (%s > %.2f)", opt.merge.c_str(), opt.match.c_str(), opt.match_thresh);
        merge_desc = buf;
    }

    const double init_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    std::cout << "Model: " << param_path.string() << " + " << bin_path.filename().string() << " (" << mi.in_blob << " -> " << mi.out_blob
              << ", input " << mi.size << "x" << mi.size << ", boxes " << (mi.xyxy ? "xyxy" : "cxcywh")
              << " (" << box_source << "), pad " << (mi.topleft ? "topleft" : "center") << " (" << pad_source
              << ")) | " << device << " | " << plan_desc
#ifndef _OPENMP
              << " [built without OpenMP: tiles run sequentially]"
#endif
              << "\n"
              << "Tiles: " << mi.size << "x" << mi.size << ", stride " << stride << " ("
              << static_cast<int>(std::lround(100.0 * (mi.size - std::min(stride, mi.size)) / mi.size))
              << "% overlap), " << merge_desc
              << (opt.pre_scale < 1.0f ? ", pre-scale " + std::to_string(opt.pre_scale).substr(0, 4) : std::string())
              << " | " << images.size() << " image(s)";
    if (!names_source.empty()) std::cout << " | " << class_names.size() << " class names from " << names_source;
    std::cout << " | init " << static_cast<int>(init_ms) << " ms\n";

    std::ofstream csv;
    if (!opt.csv_path.empty()) {
        csv.open(opt.csv_path);
        if (!csv) {
            std::cerr << "Cannot open CSV file: " << opt.csv_path << "\n";
            return 1;
        }
        csv << "image,class_id,class_name,score,x1,y1,x2,y2\n";
    }

    // ---- Process images; decode the next one in the background meanwhile ----
    size_t ok_images = 0, failed_images = 0, total_dets = 0, beyond_names = 0;
    double total_infer_ms = 0.0;
    auto load = [](const fs::path& p) { return cv::imread(p.string(), cv::IMREAD_COLOR); };
    std::future<cv::Mat> next = std::async(std::launch::async, load, images[0]);
    std::future<bool> pending_save;
    clock::duration ti_offset = clock::duration::zero();
    size_t unsaved = 0;

    for (size_t idx = 0; idx < images.size(); ++idx) {
        const fs::path& path = images[idx];
        cv::Mat bgr = next.get();
        if (idx + 1 < images.size()) next = std::async(std::launch::async, load, images[idx + 1]);

        std::cout << "[" << (idx + 1) << "/" << images.size() << "] " << path.string() << ": ";
        if (bgr.empty()) {
            std::cout << "failed to load, skipped\n";
            ++failed_images;
            continue;
        }

        size_t n_raw = 0;
        int failed = 0;
        ThreadPlan used;
        const auto ti = clock::now();
        float inv_scale = 1.0f;
        const cv::Mat work = make_work_image(bgr, mi.size, opt.pre_scale, inv_scale);
        const std::vector<Region> tiles = tile_grid(work.cols, work.rows, mi.size, stride);
        const size_t n_regions = tiles.size();
        const ncnn::Net* wide = nullptr;
        if (tiles.size() == 1) {
            const auto tw = clock::now();
            wide = get_wide();  // loaded on first use; not counted as inference time
            if (wide) ti_offset += clock::now() - tw;
        }
        int n_batches = 0;
        std::vector<Detection> merged = run_tiled(net, wide, mi, work, tiles, inv_scale, bgr.cols, bgr.rows, plan,
                                                  use_gpu, opt.batch, pools, use_pools, opt, n_raw, failed, used,
                                                  n_batches);
        const double infer_ms = std::chrono::duration<double, std::milli>(clock::now() - ti - ti_offset).count();
        ti_offset = clock::duration::zero();

        if (!class_names.empty()) {
            for (const auto& d : merged) {
                if (static_cast<size_t>(d.class_id) >= class_names.size()) ++beyond_names;
            }
        }

        // Draw and encode the output in the background while the next image is
        // processed; the previous save is collected first (one in flight at a time).
        if (pending_save.valid() && !pending_save.get()) ++unsaved;
        const fs::path out = output_for(path);
        pending_save = std::async(std::launch::async,
                                  [bgr, merged, out, &class_names, panel = opt.panel]() mutable {
                                      draw_detections(bgr, merged, class_names);
                                      if (panel) draw_detection_panel(bgr, merged, class_names);
                                      try {
                                          if (cv::imwrite(out.string(), bgr)) return true;
                                      } catch (const cv::Exception& e) {
                                          std::cerr << "imwrite error: " << e.what() << "\n";
                                      }
                                      std::cerr << "Could not save " << out.string() << "\n";
                                      return false;
                                  });

        if (csv.is_open()) {
            for (const auto& d : merged) {
                csv << csv_escape(path.string()) << ',' << d.class_id << ','
                    << csv_escape(class_label(class_names, d.class_id)) << ','
                    << d.confidence << ',' << d.box.x << ',' << d.box.y << ','
                    << (d.box.x + d.box.width) << ',' << (d.box.y + d.box.height) << '\n';
            }
        }

        char par[64];
        if (use_gpu) std::snprintf(par, sizeof(par), "%d batch(es), %d in flight", n_batches, used.workers);
        else std::snprintf(par, sizeof(par), "%d x %d thr", used.workers, used.threads);
        std::printf("%zu tiles (%s), %zu raw -> %zu dets, %.1f ms%s\n",
                    n_regions, par, n_raw, merged.size(), infer_ms,
                    failed ? (" | " + std::to_string(failed) + " region(s) failed").c_str() : "");

        // One line per detection: class name and confidence, highest first
        if (!opt.quiet) {
            std::vector<const Detection*> sorted;
            sorted.reserve(merged.size());
            for (const auto& d : merged) sorted.push_back(&d);
            std::stable_sort(sorted.begin(), sorted.end(),
                             [](const Detection* a, const Detection* b) { return a->confidence > b->confidence; });
            for (const Detection* d : sorted) {
                std::printf("    %-20s %.3f\n", class_label(class_names, d->class_id).c_str(), d->confidence);
            }
        }
        std::fflush(stdout);

        if (failed == static_cast<int>(n_regions)) ++failed_images; else ++ok_images;
        total_dets += merged.size();
        total_infer_ms += infer_ms;
    }

    if (pending_save.valid() && !pending_save.get()) ++unsaved;
    if (unsaved > 0) {
        failed_images += unsaved;
        ok_images -= std::min(ok_images, unsaved);
    }

    const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    std::printf("Done: %zu ok, %zu failed, %zu detections | inference %.1f s (%.1f ms/image) | total %.1f s\n",
                ok_images, failed_images, total_dets, total_infer_ms / 1000.0,
                total_infer_ms / images.size(), total_ms / 1000.0);
    if (beyond_names > 0) {
        std::cout << "Note: " << beyond_names << " detection(s) had a class id beyond the "
                  << class_names.size() << " names in " << names_source << " (labelled \"class <id>\")\n";
    }
    std::cout << "Output: " << (single ? out_file.string() : out_dir.string())
              << (opt.csv_path.empty() ? "" : " | CSV: " + opt.csv_path) << "\n";
    return failed_images == 0 ? 0 : 1;
}
