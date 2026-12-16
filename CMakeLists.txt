cmake_minimum_required(VERSION 3.18)
project(Progetto_Integral_Image LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

set(CMAKE_CUDA_ARCHITECTURES 86)

add_executable(Progetto_Integral_Image main.cpp STBImage.cpp STBImage.h aos_integral_image.cpp aos_integral_image.h soa_integral_image.cpp soa_integral_image.h aos_integral_image_cuda.cu aos_integral_image_cuda.cuh
               integral_image_cuda_utils.cu integral_image_cuda_utils.cuh soa_integral_image_cuda.cu soa_integral_image_cuda.cuh)
