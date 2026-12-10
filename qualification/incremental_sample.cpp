// Qualification-only teacher forcing at the public sampler of the ordinary decode path.
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
#define SAMPLE "_ZN6ninfer3ops6sampleERKNS_6TensorERS1_iPKNS0_14SamplingConfigES3_iRNS_11DeviceArenaEP11CUstream_sti"

extern "C" void real_sample(const Tensor&, Tensor&, std::int32_t, const ops::SamplingConfig*,
                            const Tensor&, std::int32_t, WorkspaceArena&, cudaStream_t, std::int32_t)
                            asm("__real_" SAMPLE);
extern "C" void probe_sample(const Tensor&, Tensor&, std::int32_t, const ops::SamplingConfig*,
                             const Tensor&, std::int32_t, WorkspaceArena&, cudaStream_t, std::int32_t)
                             asm("__wrap_" SAMPLE);

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

extern "C" void probe_sample(const Tensor& logits, Tensor& out, std::int32_t domain,
                             const ops::SamplingConfig* configs, const Tensor& positions,
                             std::int32_t purpose, WorkspaceArena& workspace,
                             cudaStream_t stream, std::int32_t offset) {
    real_sample(logits, out, domain, configs, positions, purpose, workspace, stream, offset);
    const char* seed = std::getenv("QUAL_INCREMENTAL_TOKENS");
    if (!seed || !std::filesystem::exists(seed)) return;
    if ((purpose != ops::kSamplePurposePrefill && purpose != ops::kSamplePurposeDecode) ||
        logits.ne[1] != 1 || out.ne[0] != 1 || positions.dtype != DType::I32 ||
        domain < 1 || domain > logits.ne[0] || (logits.dtype != DType::BF16 && logits.dtype != DType::FP32)) {
        throw std::runtime_error("unexpected incremental public sampler geometry");
    }
    static thread_local std::vector<std::int32_t> ids;
    static thread_local std::size_t row = 0;
    if (ids.empty()) {
        std::ifstream tokens(seed);
        for (std::int32_t id; tokens >> id;) {
            if (id < 0 || id >= domain) throw std::runtime_error("forced token outside the vocabulary");
            ids.push_back(id);
        }
    }
    if (row >= ids.size()) throw std::runtime_error("more sampler calls than forced ids");
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) throw std::runtime_error("disable CUDA graphs for the incremental probe");
    const int bytes = logits.dtype == DType::BF16 ? 2 : 4;
    std::vector<char> host(std::size_t(domain) * bytes);
    int sampled, position;
    ops::SamplingConfig config;
    check(cudaMemcpyAsync(&config, configs, sizeof(config), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host.data(), logits.data, host.size(), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&position, positions.data, sizeof(position), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&sampled, out.data, sizeof(sampled), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (config.temperature > 0 || config.presence_penalty != 0 || config.frequency_penalty != 0 ||
        config.token_mask != nullptr) throw std::runtime_error("expected unmasked greedy decoding without penalties");
    const auto directory = std::filesystem::path(seed).parent_path();
    std::ofstream dump(directory/"logits.bin", std::ios::binary | std::ios::app);
    std::ofstream meta(directory/"rows.jsonl", std::ios::app);
    dump.write(host.data(), host.size());
    meta << "{\"row\":" << row << ",\"purpose\":" << purpose << ",\"position\":" << position + offset
         << ",\"vocabulary\":" << domain << ",\"bytes\":" << bytes << ",\"sampled\":" << sampled
         << ",\"forced\":" << ids[row] << "}\n";
    if (!dump || !meta) throw std::runtime_error("failed to save incremental logits");
    // With temperature 0, no penalties, masks or logit bias, the original sample leaves
    // no request state used by future forwards. The host commits exactly this forced id.
    check(cudaMemcpyAsync(out.data, &ids[row], sizeof(ids[row]), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    ++row;
}
