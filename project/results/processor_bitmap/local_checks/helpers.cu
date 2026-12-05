#define FLASHMOE_SELECTION_PROFILE 1
#ifndef FLASHMOE_PROCESSOR_BITMAP
#define FLASHMOE_PROCESSOR_BITMAP 1
#endif
#include "bitmap_experiment_host.cuh"
void check_helpers(bitmap_experiment::Profile& p,cudaStream_t stream){
  p.probe([](){},[](const std::string&){},stream);
}
__global__ void check_device(unsigned* storage){
  flashmoe::availability::publish(storage,threadIdx.x);
#if FLASHMOE_PROCESSOR_BITMAP
  if(threadIdx.x==0)flashmoe::availability::claim_word(storage,0);
#else
  if(threadIdx.x==0)flashmoe::availability::claim_one(storage,0);
#endif
}
