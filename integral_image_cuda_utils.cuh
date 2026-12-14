#ifndef INTEGRAL_IMAGE_CUDA_UTILS_CUH
#define INTEGRAL_IMAGE_CUDA_UTILS_CUH
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 256
#endif
#ifndef EXCLUSIVE_SCAN_THREADS
#define EXCLUSIVE_SCAN_THREADS 32
#endif
#ifndef TRANSPOSE_TILE_DIM
#define TRANSPOSE_TILE_DIM 32
#endif

#pragma once

#include <cstdint>

#ifdef __CUDACC__
__global__ void esclusive_blelloch_scan(const uint32_t* __restrict__ r_block_sums,
                                        const uint32_t* __restrict__ g_block_sums,
                                        const uint32_t* __restrict__ b_block_sums,
                                        uint32_t* __restrict__ r_block_offsets,
                                        uint32_t* __restrict__ g_block_offsets,
                                        uint32_t* __restrict__ b_block_offsets,
                                        int num_blocks_x);
#endif

#endif //INTEGRAL_IMAGE_CUDA_UTILS_CUH
