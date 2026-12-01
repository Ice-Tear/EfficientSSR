#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

namespace {
constexpr int kCells = 512;
constexpr int kGroupSize = 8192;
constexpr int kGroups = 8;
constexpr int kThreads = 256;

// Four serial accumulators reproduce the original ATen 2.1.2 K26 reduction.
__global__ void pack_k26(const __half* encoded, const float* mask,
                         const float* xyz, float* packed, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int point = i / 16;
    int feature = i % 16;
    if (point >= count) return;

    float sums[4] = {};
    #pragma unroll
    for (int neighbor = 0; neighbor < 26; ++neighbor) {
        float value = __half2float(encoded[(point * 26 + neighbor) * 16 + feature]);
        value = __fmul_rn(__fmul_rn(value, mask[feature]), 1.0f / 26.0f);
        sums[neighbor % 4] = __fadd_rn(sums[neighbor % 4], value);
    }
    if (feature < 3) packed[point * 19 + feature] = xyz[point * 3 + feature];
    packed[point * 19 + 3 + feature] =
        __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
}

// One warp per point, with the original order for the 32-term EP reduction.
__global__ void ep32(const __half* hidden, const float* weight, float* out,
                     int count, float ratio) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int point = i / 32;
    int feature = i % 32;
    if (point >= count) return;

    float h = __half2float(hidden[i]);
    h = h < 0 ? 0 : h;
    float w = weight[feature];
    float sum = __fmul_rn(__fmul_rn(h, h), __fmul_rn(w, w));
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    }
    if (feature == 0) out[point] = __fmul_rn(ratio, sum);
}

// A negative bin marks an unvisited cell. Nonnegative float bits sort as ints.
__global__ void group_maximum(const float* scores, const int64_t* probes,
                              const int64_t* cells, float* bins, int* invalid, bool dense) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t point = probes[i];
    float value = scores[dense ? point : i];
    if (!isfinite(value) || value < 0) {
        atomicExch(invalid, 1);
        return;
    }
    int64_t bin = (i / kGroupSize) * kCells + cells[point];
    atomicMax(reinterpret_cast<int*>(bins) + bin, __float_as_int(value));
}

__global__ void update_ema(const float* bins, float* table) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    float previous = table[cell];
    for (int group = 0; group < kGroups; ++group) {
        float value = bins[group * kCells + cell];
        if (value >= 0) {
            previous = previous < 0 ? value :
                __fadd_rn(__fmul_rn(0.9f, previous), __fmul_rn(0.1f, value));
        }
    }
    table[cell] = previous;
}
}

at::Tensor pack_k26_cuda(const at::Tensor& encoded, const at::Tensor& mask,
                         const at::Tensor& xyz) {
    const c10::cuda::CUDAGuard guard(xyz.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({xyz.size(0), 19}, xyz.options());
    int count = xyz.size(0);
    pack_k26<<<(count * 16 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(encoded.data_ptr<at::Half>()),
        mask.data_ptr<float>(), xyz.data_ptr<float>(), out.data_ptr<float>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void ep32_cuda(const at::Tensor& hidden, const at::Tensor& weight, at::Tensor out, double ratio) {
    const c10::cuda::CUDAGuard guard(hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int count = hidden.size(0);
    ep32<<<(count * 32 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(hidden.data_ptr<at::Half>()), weight.data_ptr<float>(),
        out.data_ptr<float>(), count, static_cast<float>(ratio));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void reduce_grid_cuda(const at::Tensor& scores, const at::Tensor& probes, const at::Tensor& cells,
                      at::Tensor bins, at::Tensor table, at::Tensor invalid, bool dense) {
    const c10::cuda::CUDAGuard guard(scores.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    group_maximum<<<kGroups * kGroupSize / kThreads, kThreads, 0, stream>>>(
        scores.data_ptr<float>(), probes.data_ptr<int64_t>(), cells.data_ptr<int64_t>(),
        bins.data_ptr<float>(), invalid.data_ptr<int>(), dense);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    update_ema<<<kCells / kThreads, kThreads, 0, stream>>>(bins.data_ptr<float>(), table.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
