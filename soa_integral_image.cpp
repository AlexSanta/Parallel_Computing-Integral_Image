#include "soa_integral_image.h"
#include "soa_integral_image_cuda.cuh"

#include <iostream>

Image from_STB_to_SoA_seq(const STBImage &stb){
    int numPixels = stb.width * stb.height;
    Image soa;
    soa.r.resize(numPixels);
    soa.g.resize(numPixels);
    soa.b.resize(numPixels);

    for(int p=0; p<numPixels; p++) {
        int i = p*stb.channels;
        soa.r[p] = stb.rgb_image[i];
        soa.g[p] = stb.rgb_image[i + 1];
        soa.b[p] = stb.rgb_image[i + 2];
    }

    return soa;
}

ImageIntegral compute_SoA_integral_image_seq(const Image &input_img, int width, int height){
    int numPixels = width * height;
    ImageIntegral integral_img;
    integral_img.r.resize(numPixels);
    integral_img.g.resize(numPixels);
    integral_img.b.resize(numPixels);

    for (int y=0; y<height; y++)
        for (int x=0; x<width; x++){

            int p = y * width + x;

            integral_img.r[p] = input_img.r[p];
            integral_img.g[p] = input_img.g[p];
            integral_img.b[p] = input_img.b[p];

            if (x>0 && y>0)
            {
                integral_img.r[p] += integral_img.r[p-1] + integral_img.r[p-width] - integral_img.r[p-width-1];
                integral_img.g[p] += integral_img.g[p-1] + integral_img.g[p-width] - integral_img.g[p-width-1];
                integral_img.b[p] += integral_img.b[p-1] + integral_img.b[p-width] - integral_img.b[p-width-1];
            }
            else if (x==0 && y>0)
            {
                integral_img.r[p] += integral_img.r[p-width];
                integral_img.g[p] += integral_img.g[p-width];
                integral_img.b[p] += integral_img.b[p-width];
            }
            else if (x>0 && y==0)
            {
                integral_img.r[p] += integral_img.r[p-1];
                integral_img.g[p] += integral_img.g[p-1];
                integral_img.b[p] += integral_img.b[p-1];
            }
        }
    return integral_img;
}

void process_SoA_image_seq(const std::string& inputPath){
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image "<< inputPath << " loaded for SoA sequential computation" << std::endl;

    clock_t before = clock();
    auto soa_img = from_STB_to_SoA_seq(img);
    auto soa_integral_img = compute_SoA_integral_image_seq(soa_img, img.width, img.height);
    clock_t after = clock();

    double secs = (after - before) / (double) CLOCKS_PER_SEC;
    double milliSecs = secs * 1000;
    std::cout << "Computation done. Execution time: " << milliSecs <<" ms" <<std::endl;
}

void process_SoA_image_par(const std::string& inputPath){
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image "<< inputPath << " loaded for SoA parallel computation" << std::endl;

    clock_t before = clock();
    auto soa_integral_img = compute_SoA_integral_image_par(img);
    clock_t after = clock();

    double secs = (after - before) / (double) CLOCKS_PER_SEC;
    double milliSecs = secs * 1000;
    std::cout << "Computation done. Execution time: " << milliSecs <<" ms" <<std::endl;
}

void soa_test(const std::string& inputPath) {
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image " << inputPath << " loaded for SoA test" << std::endl;

    auto soa_img = from_STB_to_SoA_seq(img);
    auto soa_integral_img_seq = compute_SoA_integral_image_seq(soa_img, img.width, img.height);

    auto soa_integral_img_par = compute_SoA_integral_image_par(img);

    bool is_equal =
        (soa_integral_img_seq.r.size() == soa_integral_img_par.r.size()) &&
        (soa_integral_img_seq.g.size() == soa_integral_img_par.g.size()) &&
        (soa_integral_img_seq.b.size() == soa_integral_img_par.b.size()) &&
        std::equal(soa_integral_img_seq.r.begin(), soa_integral_img_seq.r.end(), soa_integral_img_par.r.begin()) &&
        std::equal(soa_integral_img_seq.g.begin(), soa_integral_img_seq.g.end(), soa_integral_img_par.g.begin()) &&
        std::equal(soa_integral_img_seq.b.begin(), soa_integral_img_seq.b.end(), soa_integral_img_par.b.begin());

    std::cout << std::boolalpha << is_equal << std::endl;
}