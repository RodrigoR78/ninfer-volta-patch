// Link only into the scoring executable. Sample the public, represented logits before the normal
// scoring Op reduces them. The on-disk records are position, domain, element bytes, then data.
#include "core/tensor.h"
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

using ninfer::Tensor;
extern "C" void scoring_op(const Tensor&, const Tensor&, std::int32_t, Tensor&, cudaStream_t);
extern "C" void capture_op(const Tensor& logits, const Tensor& ids, std::int32_t domain,
                           Tensor& output, cudaStream_t stream) {
    static std::int32_t first = 0;
    std::fprintf(stderr, "QUAL_HEAD %d\n", int(logits.ne[1]));
    const int bytes = logits.dtype == ninfer::DType::FP32 ? 4 : 2;
    for (const int position : {127, 2047, 4095, 8189}) {
        if (position < first || position >= first + logits.ne[1]) continue;
        const auto* row = static_cast<const char*>(logits.data) +
                          std::int64_t(position-first) * logits.nb[1];
        std::vector<char> host(std::size_t(domain) * bytes);
        if (cudaMemcpyAsync(host.data(), row, host.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("logit copy failed");
        const char* dest = std::getenv("QUALIFICATION_LOGITS");
        if (!dest) throw std::runtime_error("QUALIFICATION_LOGITS must name the output");
        std::ofstream file(dest, std::ios::binary | std::ios::app);
        std::array<std::int32_t,3> header{position,domain,bytes};
        file.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
        file.write(host.data(), host.size());
        if (!file) throw std::runtime_error("logit write failed");
    }
    if (const char* path = std::getenv("QUALIFICATION_TARGETS")) {
        std::vector<std::int32_t> targets(logits.ne[1]);
        if (cudaMemcpyAsync(targets.data(), ids.data, targets.size() * sizeof(targets[0]),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("target copy failed");
        std::ofstream file(path, std::ios::binary | std::ios::app);
        file.write(reinterpret_cast<const char*>(targets.data()), targets.size() * sizeof(targets[0]));
        if (!file) throw std::runtime_error("target write failed");
    }
    first += logits.ne[1];
    scoring_op(logits,ids,domain,output,stream);
}
