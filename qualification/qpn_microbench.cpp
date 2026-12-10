#include "artifact/reader.h"
#include "core/arena.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#ifdef NINFER_QUAL_QPN_PACKED
#include "artifact/permute_volta_qpn.h"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {
using namespace ninfer;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    void* data = nullptr;

    explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

std::uint16_t bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

artifact::ObjectHandle find_matrix(const artifact::Reader& reader, int rows, int columns) {
    const auto& objects = reader.directory().objects;
    for (std::size_t i = 0; i < objects.size(); ++i) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&objects[i]);
        if (tensor && tensor->shape.size() == 2 && tensor->shape[0] == unsigned(rows) &&
            tensor->shape[1] == unsigned(columns) && reader.geometry({i}).format == QType::NVFP4) {
            return {i};
        }
    }
    throw std::runtime_error("The requested 27B NVFP4 matrix is absent");
}

void benchmark(const artifact::Reader& reader, const char* label, bool gate) {
    const int n = gate ? 34816 : 5120;
    const int k = gate ? 5120 : 17408;
    const int output_rows = gate ? n / 2 : n;
    const auto object = find_matrix(reader, n, k);
    auto geometry = reader.geometry(object);
    const auto payload = reader.read_object(object);
    DeviceBuffer matrix(payload.size());
    check(cudaMemcpy(matrix.data, payload.data(), payload.size(), cudaMemcpyHostToDevice));
    auto* bytes = static_cast<std::byte*>(matrix.data);
#ifdef NINFER_QUAL_QPN_PACKED
    artifact::permute_volta_qpn(geometry, bytes, nullptr);
    geometry.layout = QuantLayout::VoltaQpn;
#endif
    float divisor;
    std::memcpy(&divisor, payload.data() + geometry.divisor_offset, sizeof(divisor));
    const WeightParent parent{geometry, bytes, divisor};
    const Weight weight = native_weight({geometry.shape, {{&parent, 0, geometry.elements}}}, 1);
    const auto policy = ops::LinearPolicy::A16Only;
    constexpr unsigned max_tokens = 8;
    DeviceBuffer input(std::size_t(k) * max_tokens * 2);
    DeviceBuffer output(std::size_t(output_rows) * max_tokens * 2);
    std::vector<std::uint16_t> host(std::size_t(k) * max_tokens);
    std::mt19937 rng(923);
    std::normal_distribution<float> normal;
    for (auto& value : host) {
        // Use BF16 values exactly representable in FP16 to isolate ordinary-path costs.
        value = bf16(std::round(normal(rng) * 512.0F) / 512.0F);
    }
    check(cudaMemcpy(input.data, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemset(output.data, 0, std::size_t(output_rows) * max_tokens * 2));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int tokens : {1, 3, 4, 8}) {
        // All allocation, transfers and weight permutation precede the CUDA timing events.
        WorkspaceArena arena(1u << 20);
        Tensor x(input.data, DType::BF16, {k, tokens});
        Tensor y(output.data, DType::BF16, {output_rows, tokens});
        auto issue = [&] {
            if (gate) {
                ops::linear_swiglu(x, weight, y, policy, arena, nullptr);
            } else {
                ops::linear_add(x, weight, y, policy, arena, nullptr);
            }
        };
        for (int i = 0; i < 4; ++i) { issue(); }
        check(cudaDeviceSynchronize());

        constexpr int iterations = 16;
        std::array<float, 5> times_us{};
        for (float& elapsed : times_us) {
            check(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) { issue(); }
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            elapsed = 1000.0F * ms / iterations;
        }
        std::sort(times_us.begin(), times_us.end());
        std::printf("{\"arm\":\"%s\",\"op\":\"%s\",\"t\":%d,\"id\":%zu,\"runs\":80,"
                    "\"us_min\":%.2f,\"us_median\":%.2f,\"us_max\":%.2f}\n",
                    label, gate ? "swiglu" : "down_add", tokens, object.index,
                    times_us.front(), times_us[2], times_us.back());
        std::fflush(stdout);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fputs("Usage: qpn_microbench MODEL ARM_LABEL\n", stderr);
        return 2;
    }
    // Labels become JSON string values, so accept only a portable identifier.
    const std::string label = argv[2];
    if (label.empty() || label.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz-_.") != std::string::npos) {
        std::fputs("Invalid arm label\n", stderr);
        return 2;
    }
    ninfer::artifact::Reader reader(argv[1]);
    benchmark(reader, argv[2], true);
    benchmark(reader, argv[2], false);
}
