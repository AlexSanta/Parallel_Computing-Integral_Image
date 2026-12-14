#ifndef AOS_INTEGRAL_IMAGE_SEQ_H
#define AOS_INTEGRAL_IMAGE_SEQ_H

#pragma once

#include "STBImage.h"
#include <vector>

struct Pixel {
    uint8_t r, g, b;
};

struct PixelIntegral
{
    uint32_t r, g, b;
};

std::vector<Pixel> from_STB_to_AoS_seq(const STBImage &stb);

std::vector<PixelIntegral> compute_AoS_integral_image_seq(const std::vector<Pixel> &input_img, int width,
                                                          int height);

void process_AoS_image_seq(const std::string& inputPath);
void process_AoS_image_par(const std::string& inputPath);

void aos_test(const std::string& inputPath);
#endif
