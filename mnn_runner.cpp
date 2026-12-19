// MNN engine (Express Module API): CUDA, Vulkan or CPU backend.
//
// A RuntimeManager picks the backend, Module::load opens the model, and the
// input is an NCHW VARP that the region detector writes into directly.
// onForward() handles shape changes and layout conversion internally, so there
// are no sessions, host tensors or explicit copies here.

#include "runner.hpp"

#include <algorithm>
#include <iostream>

#include <MNN/MNNForwardType.h>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>

using namespace MNN::Express;

namespace {

MNNForwardType forward_type(const std::string& b) {
    return b == "cuda" ? MNN_FORWARD_CUDA : b == "vulkan" ? MNN_FORWARD_VULKAN : MNN_FORWARD_CPU;
}

const char* forward_name(int t) {
    switch (t) {
        case MNN_FORWARD_CPU:
        case MNN_FORWARD_CPU_EXTENSION: return "CPU";
        case MNN_FORWARD_CUDA: return "CUDA";
        case MNN_FORWARD_VULKAN: return "Vulkan";
        default: return "other";
    }
}

class MnnRunner : public Runner {
public:
    std::shared_ptr<Executor::RuntimeManager> rt;
    std::shared_ptr<Module> net;
    VARP in, out;
    int size = 640;

    // New input of `batch` regions, run once on zeros: false if the model can't
    // take that shape (fixed batch 1, or a graph MNN can only shape at batch 1).
    bool try_batch(int batch) {
        in = _Input({batch, 3, size, size}, NCHW, halide_type_of<float>());
        std::fill_n(in->writeMap<float>(), static_cast<size_t>(batch) * 3 * size * size, 0.f);
        std::string err;
        if (!run(err)) return false;
        const std::vector<int64_t> s = output_shape();
        return s.size() == 3 && s[0] == batch;
    }

    float* input() override { return in->writeMap<float>(); }

    bool run(std::string& error) override {
        std::vector<VARP> outs = net->onForward({in});
        if (outs.empty() || outs[0].get() == nullptr || outs[0]->getInfo() == nullptr) {
            error = "onForward failed";
            return false;
        }
        out = outs[0];
        if (out->getInfo()->order == NC4HW4) out = _Convert(out, NCHW);
        if (out->readMap<float>() == nullptr) {  // waits for the GPU, copies to the host
            error = "copy from the backend failed";
            return false;
        }
        return true;
    }

    std::vector<int64_t> output_shape() const override {
        const std::vector<int>& d = out->getInfo()->dim;
        return std::vector<int64_t>(d.begin(), d.end());
    }
    const float* output() const override { return out->readMap<float>(); }
};

}  // namespace

const char* engine_name() { return "MNN"; }

std::vector<std::string> available_backends() {
    std::vector<std::string> b;
#if YOLOV9_WITH_CUDA
    b.push_back("cuda");
#endif
#if YOLOV9_WITH_VULKAN
    b.push_back("vulkan");
#endif
    b.push_back("cpu");
    return b;
}

std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error) {
    std::unique_ptr<MnnRunner> m(new MnnRunner);
    m->size = cfg.size;

    // 1. Backend: the requested one, or the first available GPU backend for "auto"
    const std::vector<std::string> order = cfg.backend == "auto" ? available_backends()
                                                                 : std::vector<std::string>{cfg.backend};
    for (const std::string& b : order) {
        MNN::ScheduleConfig sc;
        sc.type = forward_type(b);
        sc.backupType = MNN_FORWARD_CPU;  // ops a GPU backend lacks run on the CPU
        if (sc.type == MNN_FORWARD_CPU) sc.numThread = std::max(1, cfg.threads);  // GPU: a mode flag
        MNN::BackendConfig bc;  // copied by createRuntimeManager
        bc.precision = cfg.precision == "high" ? MNN::BackendConfig::Precision_High
                     : cfg.precision == "low"  ? MNN::BackendConfig::Precision_Low
                                               : MNN::BackendConfig::Precision_Normal;
        sc.backendConfig = &bc;
        std::shared_ptr<Executor::RuntimeManager> rt(Executor::RuntimeManager::createRuntimeManager(sc),
                                                     Executor::RuntimeManager::destroy);
        int used = MNN_FORWARD_CPU;  // MNN picks the CPU when the backend isn't usable here
        rt->getInfo(MNN::Interpreter::BACKENDS, &used);
        if (used == MNN_FORWARD_CPU_EXTENSION) used = MNN_FORWARD_CPU;
        if (used != sc.type) {
            if (cfg.backend == "auto") continue;  // try the next one
            std::cerr << "Warning: " << b << " backend not available here; MNN uses " << forward_name(used) << "\n";
        }
        m->rt = rt;
        info.backend = forward_name(used);
        if (used == MNN_FORWARD_CPU) info.backend += " (" + std::to_string(std::max(1, cfg.threads)) + " threads)";
        break;
    }
    if (!m->rt) {
        error = "MNN could not create a runtime";
        return nullptr;
    }

    // 2. Model: empty name lists mean "the model's own inputs/outputs"
    std::vector<std::string> ins, outs;
    if (!cfg.in_name.empty()) ins.push_back(cfg.in_name);
    if (!cfg.out_name.empty()) outs.push_back(cfg.out_name);
    m->net.reset(Module::load(ins, outs, cfg.model_path.c_str(), m->rt), Module::destroy);
    if (!m->net) {
        error = "MNN cannot load " + cfg.model_path;
        return nullptr;
    }
    const Module::Info* mi = m->net->getInfo();
    if (mi->inputNames.size() != 1) {
        error = "the model has " + std::to_string(mi->inputNames.size()) + " inputs; expected one";
        return nullptr;
    }
    if (mi->outputNames.size() != 1) {
        error = "the model has " + std::to_string(mi->outputNames.size()) + " outputs; expected one decoded "
                "output (batch, anchors, 4 + classes). Export the default ONNX (not a raw-heads layout), or "
                "pass the output name with --out.";
        return nullptr;
    }
    info.in_name = mi->inputNames[0];
    info.out_name = mi->outputNames[0];

    // 3. Batch: try the requested size; models without a dynamic batch stay at 1
    info.batch = std::max(1, cfg.batch);
    if (!m->try_batch(info.batch)) {
        info.batch = 1;
        if (!m->try_batch(1)) {
            std::string sh;
            if (m->out.get() != nullptr && m->out->getInfo() != nullptr)
                for (int v : m->out->getInfo()->dim) sh += (sh.empty() ? "" : ",") + std::to_string(v);
            error = sh.empty() ? "test run failed"
                               : "output has shape [" + sh + "], expected [batch, anchors, 4 + classes]";
            return nullptr;
        }
    }
    return m;
}
