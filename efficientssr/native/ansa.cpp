#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> geometry_cuda(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
std::vector<torch::Tensor> geometry_backward_cuda(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
torch::Tensor weighted_cuda(torch::Tensor,torch::Tensor,torch::Tensor);
torch::Tensor weighted_backward_cuda(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
void check(torch::Tensor t){TORCH_CHECK(t.is_cuda() && t.is_contiguous(),"contiguous CUDA input required");}
std::vector<torch::Tensor> geometry(torch::Tensor x,torch::Tensor r,torch::Tensor a,torch::Tensor interval){
 for(auto t:{x,r,a,interval})check(t);
 TORCH_CHECK(x.dim()==2 && x.size(1)==3 && r.dim()==3 && r.size(0)==x.size(0) && r.size(2)==3 && a.numel()==x.size(0) && interval.numel()==3,"geometry shapes");
 TORCH_CHECK(x.scalar_type()==r.scalar_type() && x.scalar_type()==a.scalar_type() && x.scalar_type()==interval.scalar_type(),"same dtype required");
 return geometry_cuda(x,r,a,interval);
}
std::vector<torch::Tensor> geometry_backward(torch::Tensor x,torch::Tensor r,torch::Tensor a,torch::Tensor interval,torch::Tensor gn,torch::Tensor gh){
 for(auto t:{x,r,a,interval,gn,gh})check(t);return geometry_backward_cuda(x,r,a,interval,gn,gh);
}
torch::Tensor weighted(torch::Tensor enc,torch::Tensor mask,torch::Tensor w){
 for(auto t:{enc,mask,w})check(t);
 TORCH_CHECK(enc.dim()==2 && w.dim()==2 && enc.size(0)==w.numel() && enc.size(1)==mask.numel(),"weighted shapes");
 TORCH_CHECK((enc.scalar_type()==torch::kHalf || enc.scalar_type()==torch::kFloat) && mask.scalar_type()==torch::kFloat && w.scalar_type()==torch::kFloat,"Native half/float features, float mask and weights");
 return weighted_cuda(enc,mask,w);
}
torch::Tensor weighted_backward(torch::Tensor g,torch::Tensor enc,torch::Tensor mask,torch::Tensor w){
 TORCH_CHECK(g.is_cuda() && g.dim()==3 && g.scalar_type()==torch::kFloat,"float CUDA gradient");
 for(auto t:{enc,mask,w})check(t);return weighted_backward_cuda(g,enc,mask,w);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("geometry",&geometry);m.def("geometry_backward",&geometry_backward);m.def("weighted",&weighted);m.def("weighted_backward",&weighted_backward);}
