#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__global__ void neighbor_kernel(const float* x,const float* offsets,float* out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*78)return;
 float v=x[(i/78)*3+i%3]+offsets[i%78];v=fminf(fmaxf(v,-1.f),1.f);
 out[i]=.5f*(v+1.f);
}
torch::Tensor neighbors_cuda(torch::Tensor x,torch::Tensor offsets){
 auto out=torch::empty({x.size(0)*26,3},x.options());
 neighbor_kernel<<<(out.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),offsets.data_ptr<float>(),out.data_ptr<float>(),x.size(0));
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
__global__ void weighted_kernel(const __half* x,const float* mask,float* out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float v=__half2float(x[i])*mask[i%16];out[i]=v*(float)(1./26.);
}
torch::Tensor weighted_cuda(torch::Tensor x,torch::Tensor mask){
 auto out=torch::empty(x.sizes(),x.options().dtype(torch::kFloat32));
 weighted_kernel<<<(x.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),mask.data_ptr<float>(),out.data_ptr<float>(),x.numel());
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
__global__ void response_kernel(const float* h,const float* w,const float* r,const int64_t* inverse,double* z,double* stats,int64_t start,int64_t n){
 int lane=threadIdx.x%32;int64_t p=((int64_t)blockIdx.x*blockDim.x+threadIdx.x)/32;if(p>=n)return;
 int64_t dest=inverse[start+p];
 // Exactly the original two float32 multiplications, followed by exact double conversion.
 float a=(float)0.6546536707079771*h[p*32+lane];float b=a*w[lane];
 double v=(double)b;z[dest*32+lane]=v;double q=v*v;
 // NumPy's contiguous length-32 pairwise sum: eight accumulators, then balanced sum.
 double q8=__shfl_sync(0xffffffff,q,(lane+8)%32);
 double q16=__shfl_sync(0xffffffff,q,(lane+16)%32);
 double q24=__shfl_sync(0xffffffff,q,(lane+24)%32);
 double s=((q+q8)+q16)+q24;
 double s1=__shfl_sync(0xffffffff,s,lane^1);s=s+s1;
 double s2=__shfl_sync(0xffffffff,s,lane^2);s=s+s2;
 double s4=__shfl_sync(0xffffffff,s,lane^4);s=s+s4;
 if(lane==0){stats[dest*2]=(double)r[p];stats[dest*2+1]=s;}
}
void response_cuda(torch::Tensor h,torch::Tensor w,torch::Tensor r,torch::Tensor inverse,torch::Tensor z,torch::Tensor stats,int64_t start){
 response_kernel<<<(h.size(0)*32+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(h.data_ptr<float>(),w.data_ptr<float>(),r.data_ptr<float>(),inverse.data_ptr<int64_t>(),z.data_ptr<double>(),stats.data_ptr<double>(),start,h.size(0));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
