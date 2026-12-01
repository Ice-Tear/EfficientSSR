#include <torch/extension.h>

torch::Tensor pack_k26_cuda(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&);
void ep32_cuda(const torch::Tensor&, const torch::Tensor&, torch::Tensor, double);
void reduce_grid_cuda(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                      torch::Tensor, torch::Tensor, torch::Tensor, bool);

namespace {
void check(const torch::Tensor& tensor, at::ScalarType type, c10::Device device) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device && tensor.is_contiguous()
                    && tensor.scalar_type() == type,
                "Expected a contiguous tensor of the required type on the scoring device");
}

torch::Tensor pack_k26(const torch::Tensor& encoded, const torch::Tensor& mask,
                       const torch::Tensor& xyz) {
    check(xyz, at::kFloat, xyz.device());
    check(mask, at::kFloat, xyz.device());
    check(encoded, at::kHalf, xyz.device());
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3 && xyz.size(0) > 0
                    && encoded.dim() == 2 && encoded.size(0) == 26 * xyz.size(0)
                    && encoded.size(1) == 16 && mask.numel() == 16,
                "Expected NGP8 features for 26 neighbors per point");
    return pack_k26_cuda(encoded, mask, xyz);
}

void ep32(const torch::Tensor& hidden, const torch::Tensor& weight,
          torch::Tensor out, double ratio) {
    check(hidden, at::kHalf, hidden.device());
    check(weight, at::kFloat, hidden.device());
    check(out, at::kFloat, hidden.device());
    TORCH_CHECK(hidden.dim() == 2 && hidden.size(1) == 32 && hidden.size(0) > 0
                    && weight.numel() == 32 && out.dim() == 1
                    && out.numel() == hidden.size(0),
                "Expected a scalar readout of 32 hidden features");
    ep32_cuda(hidden, weight, out, ratio);
}

void reduce_grid(const torch::Tensor& scores, const torch::Tensor& probes,
                 const torch::Tensor& cells, torch::Tensor bins, torch::Tensor table,
                 torch::Tensor invalid, bool dense) {
    check(scores, at::kFloat, scores.device());
    check(probes, at::kLong, scores.device());
    check(cells, at::kLong, scores.device());
    check(bins, at::kFloat, scores.device());
    check(table, at::kFloat, scores.device());
    check(invalid, at::kInt, scores.device());
    TORCH_CHECK(probes.numel() == 65536 && scores.numel() == (dense ? cells.numel() : 65536)
                    && bins.numel() == 8 * 512 && table.numel() == 512 && invalid.numel() == 1,
                "Expected eight probe groups and one 512-cell uncertainty grid");
    reduce_grid_cuda(scores, probes, cells, bins, table, invalid, dense);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("pack_k26", &pack_k26);
    module.def("ep32", &ep32);
    module.def("reduce_grid", &reduce_grid);
}
