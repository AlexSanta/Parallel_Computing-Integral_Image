#ifndef SOA_INTEGRAL_IMAGE_CUDA_CUH
#define SOA_INTEGRAL_IMAGE_CUDA_CUH

#pragma once

#include <cstdint>
#include "soa_integral_image.h"

#ifdef __CUDACC__
__global__ void from_STB_to_SoA_par(const uint8_t* d_rgb_image, uint32_t* d_r, uint32_t* d_g, uint32_t* d_b,
                                    int numPixels, int channels);

__global__ void soa_inclusive_blelloch_scan(uint32_t* d_r, uint32_t* d_g, uint32_t* d_b,
                                            uint32_t* __restrict__ r_block_sums,
                                            uint32_t* __restrict__ g_block_sums,
                                            uint32_t* __restrict__ b_block_sums,
                                            int num_blocks_x,
                                            int width);

__global__ void soa_final_propagation(uint32_t* d_r,
                                      uint32_t* d_g,
                                      uint32_t* d_b,
                                      const uint32_t* __restrict__ r_block_offsets,
                                      const uint32_t* __restrict__ g_block_offsets,
                                      const uint32_t* __restrict__ b_block_offsets,
                                      int num_blocks_x,
                                      int width);

__global__ void soa_image_transposition(const uint32_t* __restrict__ d_r,
                                        const uint32_t* __restrict__ d_g,
                                        const uint32_t* __restrict__ d_b,
                                        uint32_t* __restrict__ d_r_transp,
                                        uint32_t* __restrict__ d_g_transp,
                                        uint32_t* __restrict__ d_b_transp,
                                        int inp_width,
                                        int inp_height);

#endif

ImageIntegral compute_SoA_integral_image_par(const STBImage &stb);

#endif //SOA_INTEGRAL_IMAGE_CUDA_CUH
