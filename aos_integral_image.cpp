#include "aos_integral_image.h"
#include "aos_integral_image_cuda.cuh"

#include <iostream>
#include <time.h>

std::vector<Pixel> from_STB_to_AoS_seq(const STBImage &stb){
    int numPixels = stb.width * stb.height;
    std::vector<Pixel> aos(numPixels);
    for(int p=0; p<numPixels; p++) {
        int i = p*stb.channels;
        aos[p].r = stb.rgb_image[i];
        aos[p].g = stb.rgb_image[i + 1];
        aos[p].b = stb.rgb_image[i + 2];
    }
    return aos;
}

std::vector<PixelIntegral> compute_AoS_integral_image_seq(const std::vector<Pixel> &input_img, int width,
                                                                 int height){
    std::vector<PixelIntegral> integral_img(width*height);

    for (int y=0; y<height; y++)
        for (int x=0; x<width; x++){

            int p = y*width+x;

            integral_img[p].r = input_img[p].r;
            integral_img[p].g = input_img[p].g;
            integral_img[p].b = input_img[p].b;

            if (x>0 && y>0)
            {
                integral_img[p].r += integral_img[p-1].r + integral_img[p-width].r - integral_img[p-width-1].r;
                integral_img[p].g += integral_img[p-1].g + integral_img[p-width].g - integral_img[p-width-1].g;
                integral_img[p].b += integral_img[p-1].b + integral_img[p-width].b - integral_img[p-width-1].b;
            }
            else if (x==0 && y>0)
            {
                integral_img[p].r += integral_img[p-width].r;
                integral_img[p].g += integral_img[p-width].g;
                integral_img[p].b += integral_img[p-width].b;
            }
            else if (x>0 && y==0)
            {
                integral_img[p].r += integral_img[p-1].r;
                integral_img[p].g += integral_img[p-1].g;
                integral_img[p].b += integral_img[p-1].b;
            }
        }
    return integral_img;
}

void process_AoS_image_seq(const std::string& inputPath){
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image "<< inputPath << " loaded for AoS sequential computation" << std::endl;

    clock_t before = clock();
    auto aos_img = from_STB_to_AoS_seq(img);
    auto aos_integral_img = compute_AoS_integral_image_seq(aos_img, img.width, img.height);
    clock_t after = clock();

    double secs = (after - before) / (double) CLOCKS_PER_SEC;
    double milliSecs = secs * 1000;
    std::cout << "Computation done. Execution time: " << milliSecs <<" ms" <<std::endl;
}

void process_AoS_image_par(const std::string& inputPath){
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image "<< inputPath << " loaded for AoS parallel computation" << std::endl;

    clock_t before = clock();
    auto integral_img = compute_AoS_integral_image_par(img);
    clock_t after = clock();

    double secs = (after - before) / (double) CLOCKS_PER_SEC;
    double milliSecs = secs * 1000;
    std::cout << "Computation done. Execution time: " << milliSecs <<" ms" <<std::endl;
}

void aos_test(const std::string& inputPath){
    STBImage img;
    bool isRead = img.loadImage(inputPath);
    if (!isRead) {
        std::cerr << "ERROR: Failed to load image: " << inputPath << std::endl;
        return;
    }
    std::cout << "Image "<< inputPath << " loaded for AoS test" << std::endl;

    auto aos_img = from_STB_to_AoS_seq(img);
    auto aos_integral_img_seq = compute_AoS_integral_image_seq(aos_img, img.width, img.height);

    auto aos_integral_img_par = compute_AoS_integral_image_par(img);

    bool is_equal = (aos_integral_img_seq.size() == aos_integral_img_par.size()) &&
                    std::equal(
                        aos_integral_img_seq.begin(),
                        aos_integral_img_seq.end(),
                        aos_integral_img_par.begin(),
                        [](const PixelIntegral& a, const PixelIntegral& b) {
                            return a.r == b.r && a.g == b.g && a.b == b.b;
                        }
                    );

    std::cout << std::boolalpha << is_equal << std::endl;

}