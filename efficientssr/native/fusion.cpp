#include <torch/extension.h>
#include <pybind11/numpy.h>
#include <vector>
torch::Tensor neighbors_cuda(torch::Tensor,torch::Tensor);
torch::Tensor weighted_cuda(torch::Tensor,torch::Tensor);
void response_cuda(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);
void check(torch::Tensor x){TORCH_CHECK(x.is_cuda() && x.is_contiguous(),"CUDA contiguous input required");TORCH_CHECK(!x.requires_grad(),"sampling-only: requires_grad inputs are forbidden");}
torch::Tensor neighbors(torch::Tensor x,torch::Tensor offsets){
 check(x);check(offsets);TORCH_CHECK(x.scalar_type()==torch::kFloat32 && offsets.scalar_type()==torch::kFloat32,"float32 required");
 TORCH_CHECK(x.dim()==2 && x.size(1)==3 && offsets.numel()==78,"K26 XYZ required");return neighbors_cuda(x,offsets);
}
torch::Tensor weighted(torch::Tensor x,torch::Tensor mask){
 check(x);check(mask);TORCH_CHECK(x.scalar_type()==torch::kFloat16 && mask.scalar_type()==torch::kFloat32,"native half features and float32 mask required");
 TORCH_CHECK(x.dim()==2 && x.size(1)==16 && mask.numel()==16 && x.size(0)%26==0,"K26 NGP8 required");return weighted_cuda(x,mask);
}
void response(torch::Tensor h,torch::Tensor w,torch::Tensor r,torch::Tensor inverse,torch::Tensor z,torch::Tensor stats,int64_t start){
 for(auto x:{h,w,r,inverse,z,stats})check(x);
 TORCH_CHECK(h.scalar_type()==torch::kFloat32 && w.scalar_type()==torch::kFloat32 && r.scalar_type()==torch::kFloat32,"float32 response inputs required");
 TORCH_CHECK(inverse.scalar_type()==torch::kInt64 && z.scalar_type()==torch::kFloat64 && stats.scalar_type()==torch::kFloat64,"index/stat types");
 TORCH_CHECK(h.dim()==2 && h.size(1)==32 && w.numel()==32 && r.numel()==h.size(0),"readout32 required");
 TORCH_CHECK(start>=0 && start+h.size(0)<=inverse.numel() && z.numel()==32*inverse.numel() && stats.numel()==2*inverse.numel(),"output shape");
 response_cuda(h,w,r,inverse,z,stats,start);
}
pybind11::tuple stable_members(pybind11::array_t<int64_t,pybind11::array::c_style> cells){
 TORCH_CHECK(cells.ndim()==1,"one-dimensional CPU cells required");
 pybind11::array_t<int64_t> pop(512),order(cells.size());
 auto p=pop.mutable_data();auto o=order.mutable_data();auto c=cells.data();
 std::fill(p,p+512,0);for(int64_t i=0;i<cells.size();++i){TORCH_CHECK(c[i]>=0 && c[i]<512,"cell range");++p[c[i]];}
 int64_t cursor[512],start=0;for(int i=0;i<512;++i){cursor[i]=start;start+=p[i];}
 for(int64_t i=0;i<cells.size();++i)o[cursor[c[i]]++]=i;
 return pybind11::make_tuple(pop,order);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("neighbors",&neighbors);m.def("weighted",&weighted);m.def("response",&response);m.def("stable_members",&stable_members);}
