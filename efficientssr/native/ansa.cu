#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
template<typename T> __global__ void geo(const T* x,const T* r,const T* a,const T* inter,T* normalized,T* h,int64_t B,int64_t K){
 int64_t j=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*K)return;int64_t b=j/K;
 T off[3];for(int d=0;d<3;++d){off[d]=(r[j*3+d]*a[b])*inter[d];T v=x[b*3+d]+off[d];v=v<T(-1)?T(-1):(v>T(1)?T(1):v);normalized[j*3+d]=T(.5)*(v+T(1));}
 // PyTorch CUDA length-three reduction pairs lanes 0 and 2, then lane 1.
 T squared=(off[0]*off[0]+off[2]*off[2])+off[1]*off[1];h[j]=T(1)/(sqrt(squared)+T(1e-15));
}
template<typename T> __global__ void geob(const T* x,const T* r,const T* a,const T* inter,const T* gn,const T* gh,T* offgrad,T* xgrad,int64_t B,int64_t K){
 int64_t j=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*K)return;int64_t b=j/K;
 T off[3];for(int d=0;d<3;++d)off[d]=(r[j*3+d]*a[b])*inter[d];
 T dist=sqrt((off[0]*off[0]+off[2]*off[2])+off[1]*off[1]);T h=T(1)/(dist+T(1e-15));
 T gd=-(gh[j]*h*h)/dist;
 for(int d=0;d<3;++d){T v=x[b*3+d]+off[d];T gx=(v>=T(-1) && v<=T(1))?gn[j*3+d]*T(.5):T(0);xgrad[j*3+d]=gx;offgrad[j*3+d]=gx+gd*off[d];}
}
std::vector<torch::Tensor> geometry_cuda(torch::Tensor x,torch::Tensor r,torch::Tensor a,torch::Tensor inter){
 auto n=torch::empty_like(r),h=torch::empty({r.size(0),r.size(1)},r.options());
 AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"geometry",[&]{geo<scalar_t><<<(h.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<scalar_t>(),r.data_ptr<scalar_t>(),a.data_ptr<scalar_t>(),inter.data_ptr<scalar_t>(),n.data_ptr<scalar_t>(),h.data_ptr<scalar_t>(),r.size(0),r.size(1));});
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {n,h};
}
std::vector<torch::Tensor> geometry_backward_cuda(torch::Tensor x,torch::Tensor r,torch::Tensor a,torch::Tensor inter,torch::Tensor gn,torch::Tensor gh){
 auto go=torch::empty_like(r),gx=torch::empty_like(r);int64_t N=r.size(0)*r.size(1);
 AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"geometry_backward",[&]{geob<scalar_t><<<(N+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<scalar_t>(),r.data_ptr<scalar_t>(),a.data_ptr<scalar_t>(),inter.data_ptr<scalar_t>(),gn.data_ptr<scalar_t>(),gh.data_ptr<scalar_t>(),go.data_ptr<scalar_t>(),gx.data_ptr<scalar_t>(),r.size(0),r.size(1));});
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {go,gx};
}
template<typename T> __global__ void weightf(const T* enc,const float* mask,const float* w,float* out,int64_t N,int64_t F){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=N*F)return;float v=float(enc[i])*mask[i%F];out[i]=v*w[i/F];
}
template<typename T> __global__ void weightb(const float* g,const float* mask,const float* w,T* out,int64_t N,int64_t K,int64_t F,int64_t s0,int64_t s1,int64_t s2){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=N*F)return;int64_t row=i/F,c=i%F,b=row/K,k=row%K;
 float v=g[b*s0+k*s1+c*s2]*w[row];out[i]=T(v*mask[c]);
}
torch::Tensor weighted_cuda(torch::Tensor enc,torch::Tensor mask,torch::Tensor w){
 auto out=torch::empty({w.size(0),w.size(1),enc.size(1)},mask.options());int blocks=(enc.numel()+255)/256;
 if(enc.scalar_type()==torch::kHalf)weightf<at::Half><<<blocks,256,0,at::cuda::getCurrentCUDAStream()>>>(enc.data_ptr<at::Half>(),mask.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),enc.size(0),enc.size(1));
 else weightf<float><<<blocks,256,0,at::cuda::getCurrentCUDAStream()>>>(enc.data_ptr<float>(),mask.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),enc.size(0),enc.size(1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
torch::Tensor weighted_backward_cuda(torch::Tensor g,torch::Tensor enc,torch::Tensor mask,torch::Tensor w){
 auto out=torch::empty_like(enc);int blocks=(enc.numel()+255)/256;
 if(enc.scalar_type()==torch::kHalf)weightb<at::Half><<<blocks,256,0,at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),mask.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<at::Half>(),enc.size(0),w.size(1),enc.size(1),g.stride(0),g.stride(1),g.stride(2));
 else weightb<float><<<blocks,256,0,at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),mask.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),enc.size(0),w.size(1),enc.size(1),g.stride(0),g.stride(1),g.stride(2));
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
