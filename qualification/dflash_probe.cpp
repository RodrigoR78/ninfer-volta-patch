// Linked into the controlled replay executable only. At a caller-selected prompt frontier,
// run two proposal widths from the same anchor and capture the actual drafter operands.
#include "models/qwen4_exp/dflash2.h"
#include "models/qwen4_exp/executor.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;
namespace fs = std::filesystem;
namespace {
struct Marker {
    fs::path directory;
    int frontier;
    int anchor;
};

std::optional<Marker> marker() {
    const char* p = std::getenv("QUAL_DFLASH_MARKER");
    if (!p) return {};
    std::ifstream in(p);
    Marker m;
    if (!(in >> m.directory >> m.frontier >> m.anchor)) return {};
    return m;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void copy_to_host(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

void dump(const fs::path& path, const void* gpu, std::size_t bytes, cudaStream_t stream) {
    std::vector<char> buffer(bytes);
    copy_to_host(buffer.data(), gpu, bytes, stream);
    std::ofstream out(path, std::ios::binary);
    out.write(buffer.data(), buffer.size());
    if (!out) throw std::runtime_error("failed to save " + path.string());
}

thread_local fs::path logit_destination;
thread_local int trace_frontier = -1;
using Seqs = std::span<const std::uint32_t>;
using Ids = std::span<const std::int32_t>;
using Results = std::span<std::int32_t>;
using Extents = std::span<std::uint32_t>;
using Configs = std::span<const ops::SamplingConfig>;
}

#define MATERIALIZE "_ZNK6ninfer6models9qwen4_exp14DFlash2Drafter11materializeERKNS1_18DFlash2ContextCallERNS_11DeviceArenaEP11CUstream_st"
#define DRAFT "_ZN6ninfer6models9qwen4_exp8Executor5draftESt4spanIKjLm18446744073709551615EES3_IKiLm18446744073709551615EES3_IiLm18446744073709551615EES3_IjLm18446744073709551615EEjS3_IKNS_3ops14SamplingConfigELm18446744073709551615EES7_"
#define TOPK "_ZN6ninfer3ops14candidate_topkERKNS_6TensorEiRS1_S4_RNS_11DeviceArenaEP11CUstream_st"

extern "C" void real_context(const DFlash2Drafter*, const DFlash2ContextCall&, WorkspaceArena&, cudaStream_t) asm("__real_" MATERIALIZE);
extern "C" void probe_context(const DFlash2Drafter*, const DFlash2ContextCall&, WorkspaceArena&, cudaStream_t) asm("__wrap_" MATERIALIZE);
extern "C" void probe_context(const DFlash2Drafter* self, const DFlash2ContextCall& call,
                              WorkspaceArena& arena, cudaStream_t stream) {
    const auto m = marker();
    if (m && call.features.ne[2] == 1 && call.features.dtype == DType::BF16) {
        int start, count;
        copy_to_host(&start, call.positions.data, sizeof(start), stream);
        copy_to_host(&count, call.counts.data, sizeof(count), stream);
        const int lo = std::max(start, m->frontier - 4);
        const int hi = std::min(start + count, m->frontier);
        if (lo < hi) {
            const auto stride = call.features.nb[1];
            const std::size_t row_bytes = std::size_t(call.features.ne[0]) * 2;
            const auto dest = m->directory / "features.bf16";
            if (!fs::exists(dest)) std::ofstream(dest, std::ios::binary).close();
            std::fstream out(dest, std::ios::binary | std::ios::in | std::ios::out);
            for (int i = lo; i < hi; ++i) {
                std::vector<char> row(row_bytes);
                copy_to_host(row.data(), static_cast<const char*>(call.features.data) +
                             (i - start) * stride, row_bytes, stream);
                out.seekp((i - (m->frontier - 4)) * row_bytes);
                out.write(row.data(), row.size());
            }
            if (!out) throw std::runtime_error("failed to save DFlash features");
        }
    }
    real_context(self, call, arena, stream);
}

extern "C" void real_topk(const Tensor&, std::int32_t, Tensor&, Tensor&, WorkspaceArena&, cudaStream_t) asm("__real_" TOPK);
extern "C" void probe_topk(const Tensor&, std::int32_t, Tensor&, Tensor&, WorkspaceArena&, cudaStream_t) asm("__wrap_" TOPK);
extern "C" void probe_topk(const Tensor& logits, std::int32_t domain, Tensor& ids, Tensor& scores,
                           WorkspaceArena& arena, cudaStream_t stream) {
    if (!logit_destination.empty()) {
        if (logits.dtype != DType::BF16 || logits.ne[1] < 3)
            throw std::runtime_error("unexpected probe logit geometry");
        dump(logit_destination, logits.data, logits.nb[1] * 3, stream);
    }
    real_topk(logits, domain, ids, scores, arena, stream);
}

extern "C" std::uint32_t real_draft(Executor*, Seqs, Ids, Results, Extents, std::uint32_t, Configs, Ids) asm("__real_" DRAFT);
extern "C" std::uint32_t probe_draft(Executor*, Seqs, Ids, Results, Extents, std::uint32_t, Configs, Ids) asm("__wrap_" DRAFT);
extern "C" std::uint32_t probe_draft(Executor* self, Seqs seqs, Ids anchors, Results out,
                                     Extents extents, std::uint32_t steps, Configs configs, Ids lengths) {
    const auto m = marker();
    if (m && seqs.size() == 1 && lengths.size() == 1 && m->frontier == lengths[0] &&
        !fs::exists(m->directory / "proposals.json")) {
        const auto target = self->logits(1);
        if (self->draft_tokens() != 7 || target.dtype != DType::BF16)
            throw std::runtime_error("expected DFlash2 K7 and a BF16 target head");
        dump(m->directory / "target.bf16", target.data, target.ne[0] * 2, self->head_stream());
        std::ofstream record(m->directory / "proposals.json");
        record << "{\"frontier\":" << m->frontier << ",\"forced_anchor\":" << m->anchor
               << ",\"sampled_anchor\":" << anchors[0] << ",\"vocab\":" << target.ne[0]
               << ",\"widths\":{";
        std::array<int, 1> forced{m->anchor};
        for (int n : {3, 7}) {
            std::array<int, 7> proposed{};
            std::array<unsigned, 1> extent{};
            logit_destination = m->directory / ("logits-" + std::to_string(n) + ".bf16");
            real_draft(self, seqs, forced, proposed, extent, n, configs, lengths);
            logit_destination.clear();
            const auto probs = self->draft_probabilities();
            if (probs.size() < std::size_t(n)) throw std::runtime_error("missing draft confidence");
            if (n != 3) record << ',';
            record << '"' << n << "\":{\"ids\":[";
            for (int i = 0; i < n; ++i) record << (i ? "," : "") << proposed[i];
            record << "],\"confidence\":[";
            for (int i = 0; i < n; ++i) record << (i ? "," : "") << std::setprecision(9) << probs[i];
            record << "]}";
        }
        record << "}}\n";
        if (!record) throw std::runtime_error("failed to save forced-anchor proposals");
    }
    const auto ran = real_draft(self, seqs, anchors, out, extents, steps, configs, lengths);
    trace_frontier = -1;
    if (const char* path = std::getenv("QUAL_DFLASH_ROUNDS"); path && lengths.size() == 1) {
        trace_frontier = lengths[0];
        std::ofstream trace(path, std::ios::app);
        trace << "{\"event\":\"draft\",\"frontier\":" << trace_frontier
              << ",\"anchor\":" << anchors[0] << ",\"extent\":" << (extents.empty() ? ran : extents[0])
              << ",\"ids\":[";
        for (std::size_t i = 0; i < ran; ++i) trace << (i ? "," : "") << out[i];
        trace << "]}\n";
    }
    return ran;
}

#define VERIFY "_ZN6ninfer6models9qwen4_exp8Executor6verifyESt4spanIKjLm18446744073709551615EES3_IKiLm18446744073709551615EES5_"
extern "C" void real_verify(Executor*, Seqs, Ids, Seqs) asm("__real_" VERIFY);
extern "C" void probe_verify(Executor*, Seqs, Ids, Seqs) asm("__wrap_" VERIFY);
extern "C" void probe_verify(Executor* self, Seqs seqs, Ids tokens, Seqs widths) {
    if (const char* path = std::getenv("QUAL_DFLASH_ROUNDS"); path && trace_frontier >= 0) {
        std::ofstream trace(path, std::ios::app);
        trace << "{\"event\":\"verify\",\"frontier\":" << trace_frontier << ",\"columns\":"
              << tokens.size() << "}\n";
        trace_frontier = -1;
    }
    real_verify(self, seqs, tokens, widths);
}
