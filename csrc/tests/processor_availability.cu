// Bounded GPU protocol stress: concurrent publishers and competing word claimers.
// Runs only when explicitly launched in an approved allocation.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "../include/flashmoe/infra/processor_availability.cuh"
namespace av=flashmoe::availability;
__device__ unsigned long long timer_ns(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__global__ void exercise(unsigned* words,unsigned* ack,unsigned* seen,unsigned* errors,unsigned n,unsigned rounds,unsigned long long budget){
  const unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
  const auto start=timer_ns();
  if(idx<32){
    // All 32 lanes deliberately compete on every word. exchange ensures each
    // published bit is owned by at most one lane; counts verify no loss/duplicate.
    unsigned mine=0;
    while(true){
      for(unsigned w=0;w<(n+31)/32;++w){
        unsigned bits=av::claim_word(words,w);
        while(bits){unsigned bit=__ffs(bits)-1,p=w*32+bit;bits&=bits-1;
          if(p>=n){atomicAdd(errors,1U);continue;}
          const unsigned old=atomicAdd(seen+p,1U);
          if(old>=rounds)atomicAdd(errors,1U);
          cuda::atomic_ref<unsigned,cuda::thread_scope_device> a{ack[p]};a.store(old+1,cuda::memory_order_release);++mine;
        }
      }
      unsigned sum=__reduce_add_sync(0xffffffff,mine);
      if(sum>=n*rounds)break;
      if(__any_sync(0xffffffff,timer_ns()-start>budget)){if(idx==0)atomicAdd(errors,1U);break;}
    }
  }else if(idx-32<n){
    const unsigned p=idx-32;
    for(unsigned r=0;r<rounds;++r){
      av::publish(words,p);
      cuda::atomic_ref<unsigned,cuda::thread_scope_device> a{ack[p]};
      while(a.load(cuda::memory_order_acquire)<r+1){if(timer_ns()-start>budget){atomicAdd(errors,1U);return;}}
    }
  }
}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){
  cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0));
  for(unsigned n:{1U,31U,32U,33U,215U,1025U,2049U}){
    // <=9 blocks, far below the pilot A100's SM count. The timeout prevents a
    // broken implementation spinning indefinitely; srun also has a step limit.
    unsigned *words,*ack,*seen,*errors;const unsigned rounds=1000;
    ck(cudaMalloc(&words,((n+31)/32)*sizeof(unsigned)));ck(cudaMalloc(&ack,n*sizeof(unsigned)));
    ck(cudaMalloc(&seen,n*sizeof(unsigned)));ck(cudaMalloc(&errors,sizeof(unsigned)));
    ck(cudaMemset(words,0,((n+31)/32)*sizeof(unsigned)));ck(cudaMemset(ack,0,n*sizeof(unsigned)));ck(cudaMemset(seen,0,n*sizeof(unsigned)));ck(cudaMemset(errors,0,sizeof(unsigned)));
    exercise<<<(n+32+255)/256,256>>>(words,ack,seen,errors,n,rounds,10000000000ULL);
    ck(cudaDeviceSynchronize());unsigned failures;ck(cudaMemcpy(&failures,errors,sizeof(unsigned),cudaMemcpyDeviceToHost));std::vector<unsigned> counts(n),pending((n+31)/32);
    ck(cudaMemcpy(counts.data(),seen,n*sizeof(unsigned),cudaMemcpyDeviceToHost));ck(cudaMemcpy(pending.data(),words,pending.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for(auto c:counts)failures+=(c!=rounds);for(auto w:pending)failures+=(w!=0);
    cudaFree(words);cudaFree(ack);cudaFree(seen);cudaFree(errors);
    std::printf("processors=%u rounds=%u failures=%u\n",n,rounds,failures);if(failures)return 1;
  }
  return 0;
}
