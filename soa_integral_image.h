#ifndef SOA_INTEGRAL_IMAGE_H
#define SOA_INTEGRAL_IMAGE_H

#pragma once
#include <vector>

#include "STBImage.h"

struct Image{
    std::vector<uint8_t> r;
    std::vector<uint8_t> g;
    std::vector<uint8_t> b;
};

struct ImageIntegral{
    std::vector<uint32_t> r;
    std::vector<uint32_t> g;
    std::vector<uint32_t> b;
};

Image from_STB_to_SoA_sequential(const STBImage &stb);

ImageIntegral compute_SoA_integral_image_sequential(const Image &input_img, int width, int height);

void process_SoA_image_seq(const std::string& inputPath);
void process_SoA_image_par(const std::string& inputPath);

void soa_test(const std::string& inputPath);

#endif
