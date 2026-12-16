#ifndef AOS_INTEGRAL_IMAGE_CUDA_CUH
#define AOS_INTEGRAL_IMAGE_CUDA_CUH

#pragma once

#include <cstdint>
#include "aos_integral_image.h"

#ifdef __CUDACC__
__global__ void from_STB_to_AoS_par(const uint8_t* d_rgb_image, PixelIntegral* d_aos_image,
                                    int numPixels, int channels);

__global__ void aos_inclusive_blelloch_scan(PixelIntegral* d_aos_image,
                                            uint32_t* __restrict__ r_block_sums,
                                            uint32_t* __restrict__ g_block_sums,
                                            uint32_t* __restrict__ b_block_sums,
                                            int num_blocks_x,
                                            int width);

__global__ void aos_final_propagation(PixelIntegral* d_aos_image,
                                      const uint32_t* __restrict__ r_block_offsets,
                                      const uint32_t* __restrict__ g_block_offsets,
                                      const uint32_t* __restrict__ b_block_offsets,
                                      int num_blocks_x, int width);

__global__ void aos_image_transposition(const PixelIntegral* d_aos_image, PixelIntegral* d_aos_transp_image,
                                        int inp_width, int inp_height);

#endif

std::vector<PixelIntegral> compute_AoS_integral_image_par(const STBImage &stb);

#endif
