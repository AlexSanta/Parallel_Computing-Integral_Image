#include "aos_integral_image_cuda.cuh"
#include "integral_image_cuda_utils.cuh"

__global__ void from_STB_to_AoS_par(const uint8_t* d_rgb_image, PixelIntegral* d_aos_image,
                                    const int numPixels, const int channels){

    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if(p < numPixels)
    {
        int i = p*channels;
        d_aos_image[p].r = static_cast<uint32_t>(d_rgb_image[i]);
        d_aos_image[p].g = static_cast<uint32_t>(d_rgb_image[i+1]);
        d_aos_image[p].b = static_cast<uint32_t>(d_rgb_image[i+2]);
    }
}

__global__ void aos_inclusive_blelloch_scan(PixelIntegral* d_aos_image,
                                            uint32_t* __restrict__ r_block_sums,
                                            uint32_t* __restrict__ g_block_sums,
                                            uint32_t* __restrict__ b_block_sums,
                                            const int num_blocks_x,
                                            const int width){

    constexpr int BLOCK_SIZE = THREADS_PER_BLOCK;
    __shared__ PixelIntegral aos_block_image[2*BLOCK_SIZE];
    __shared__ uint32_t totalRedSum, totalGreenSum, totalBlueSum;

    int ix = threadIdx.x;
    int ix_block = ix + BLOCK_SIZE;
    int column = BLOCK_SIZE * 2 * blockIdx.x + ix;
    int row = blockIdx.y;
    int p = row * width + column;
    int p_block = row * width + column + BLOCK_SIZE;

    aos_block_image[ix].r = 0;
    aos_block_image[ix_block].r = 0;
    aos_block_image[ix].g = 0;
    aos_block_image[ix_block].g = 0;
    aos_block_image[ix].b = 0;
    aos_block_image[ix_block].b = 0;

    if (column < width){
        aos_block_image[ix].r = d_aos_image[p].r;
        aos_block_image[ix].g = d_aos_image[p].g;
        aos_block_image[ix].b = d_aos_image[p].b;
    }
    if (column + BLOCK_SIZE < width){
        aos_block_image[ix_block].r = d_aos_image[p_block].r;
        aos_block_image[ix_block].g = d_aos_image[p_block].g;
        aos_block_image[ix_block].b = d_aos_image[p_block].b;
    }

    for(int stride=1; stride<=BLOCK_SIZE; stride*=2){
        __syncthreads();

        int index = (ix + 1) * stride * 2 - 1;

        if(index < 2*BLOCK_SIZE){
            aos_block_image[index].r += aos_block_image[index-stride].r;
            aos_block_image[index].g += aos_block_image[index-stride].g;
            aos_block_image[index].b += aos_block_image[index-stride].b;
        }
    }

    if(ix == 0){
        int last_block_elem = 2 * BLOCK_SIZE - 1;

        totalRedSum = aos_block_image[last_block_elem].r;
        totalGreenSum = aos_block_image[last_block_elem].g;
        totalBlueSum = aos_block_image[last_block_elem].b;

        int block_idx = row * num_blocks_x + blockIdx.x;
        r_block_sums[block_idx] = totalRedSum;
        g_block_sums[block_idx] = totalGreenSum;
        b_block_sums[block_idx] = totalBlueSum;

        aos_block_image[last_block_elem].r = 0;
        aos_block_image[last_block_elem].g = 0;
        aos_block_image[last_block_elem].b = 0;
    }

    for(int stride=BLOCK_SIZE; stride>0; stride/=2){
        __syncthreads();

        int index = (ix + 1) * stride * 2 - 1;

        if(index < 2*BLOCK_SIZE){
            uint32_t tr = aos_block_image[index-stride].r;
            aos_block_image[index-stride].r = aos_block_image[index].r;
            aos_block_image[index].r += tr;
            uint32_t tg = aos_block_image[index-stride].g;
            aos_block_image[index-stride].g = aos_block_image[index].g;
            aos_block_image[index].g += tg;
            uint32_t tb = aos_block_image[index-stride].b;
            aos_block_image[index-stride].b = aos_block_image[index].b;
            aos_block_image[index].b += tb;
        }
    }

    __syncthreads();

    if(column < width){
        d_aos_image[p].r = aos_block_image[ix+1].r;
        d_aos_image[p].g = aos_block_image[ix+1].g;
        d_aos_image[p].b = aos_block_image[ix+1].b;
    }
    if(column + BLOCK_SIZE < width && ix<BLOCK_SIZE-1){
        d_aos_image[p_block].r = aos_block_image[ix_block+1].r;
        d_aos_image[p_block].g = aos_block_image[ix_block+1].g;
        d_aos_image[p_block].b = aos_block_image[ix_block+1].b;
    }

    if(column + BLOCK_SIZE < width && ix==BLOCK_SIZE-1)
    {
        d_aos_image[p_block].r = totalRedSum;
        d_aos_image[p_block].g = totalGreenSum;
        d_aos_image[p_block].b = totalBlueSum;
    }

}


__global__ void aos_final_propagation(PixelIntegral* d_aos_image,
                                      const uint32_t* __restrict__ r_block_offsets,
                                      const uint32_t* __restrict__ g_block_offsets,
                                      const uint32_t* __restrict__ b_block_offsets,
                                      const int num_blocks_x, const int width){

    constexpr int BLOCK_SIZE = THREADS_PER_BLOCK;
    int row = blockIdx.y;
    int column = BLOCK_SIZE * 2 * blockIdx.x + threadIdx.x;
    int idx = row * width + column;
    int idx_block = idx + BLOCK_SIZE;
    int offset_idx = row * num_blocks_x + blockIdx.x;

    if(column < width){
        d_aos_image[idx].r += r_block_offsets[offset_idx];
        d_aos_image[idx].g += g_block_offsets[offset_idx];
        d_aos_image[idx].b += b_block_offsets[offset_idx];
    }
    if(column + BLOCK_SIZE < width){
        d_aos_image[idx_block].r += r_block_offsets[offset_idx];
        d_aos_image[idx_block].g += g_block_offsets[offset_idx];
        d_aos_image[idx_block].b += b_block_offsets[offset_idx];
    }
}

__global__ void aos_image_transposition(const PixelIntegral* d_aos_image, PixelIntegral* d_aos_transp_image,
                                        const int inp_width, const int inp_height){

    constexpr int TILE_DIM = TRANSPOSE_TILE_DIM;
    __shared__ PixelIntegral tile[TILE_DIM * TILE_DIM];

    int ix = threadIdx.x;
    int iy = threadIdx.y;
    int row = blockIdx.y * blockDim.y + iy;
    int column = blockIdx.x * blockDim.x + ix;

    if(row < inp_height && column < inp_width)
        tile[iy * TILE_DIM + ix] = d_aos_image[row * inp_width + column];

    __syncthreads();

    int transp_row = blockIdx.x * TILE_DIM + iy;
    int transp_col = blockIdx.y * TILE_DIM + ix;

    if (transp_row < inp_width && transp_col < inp_height)
        d_aos_transp_image[transp_row * inp_height + transp_col] = tile[ix * TILE_DIM + iy];

}


__host__ std::vector<PixelIntegral> compute_AoS_integral_image_par(const STBImage &stb){
    int numPixels = stb.width * stb.height;
    size_t rgb_image_bytes = numPixels * stb.channels * sizeof(uint8_t);
    uint8_t* d_rgb_image;
    cudaMalloc(&d_rgb_image, rgb_image_bytes);
    cudaMemcpy(d_rgb_image, stb.rgb_image, rgb_image_bytes, cudaMemcpyHostToDevice);

    PixelIntegral* d_aos_image;
    size_t aos_image_bytes = numPixels * sizeof(PixelIntegral);
    cudaMalloc(&d_aos_image, aos_image_bytes);

    dim3 dimGrid((numPixels + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    dim3 dimBlock(THREADS_PER_BLOCK);
    from_STB_to_AoS_par<<<dimGrid, dimBlock>>>(d_rgb_image, d_aos_image, numPixels, stb.channels);


    uint32_t* r_block_sums;
    uint32_t* g_block_sums;
    uint32_t* b_block_sums;
    const int elements_per_block = 2 * THREADS_PER_BLOCK;
    int num_blocks_x = (stb.width + elements_per_block - 1) / elements_per_block;
    size_t block_sums_bytes = num_blocks_x * sizeof(uint32_t) * stb.height;
    cudaMalloc(&r_block_sums, block_sums_bytes);
    cudaMalloc(&g_block_sums, block_sums_bytes);
    cudaMalloc(&b_block_sums, block_sums_bytes);

    dim3 dimGrid2(num_blocks_x, stb.height);
    aos_inclusive_blelloch_scan<<<dimGrid2, dimBlock>>>(d_aos_image, r_block_sums, g_block_sums, b_block_sums,
                                                        num_blocks_x, stb.width);

    uint32_t* r_block_offsets = nullptr;
    uint32_t* g_block_offsets = nullptr;
    uint32_t* b_block_offsets = nullptr;
    dim3 dimGrid3(1, stb.height);
    dim3 dimBlock3(EXCLUSIVE_SCAN_THREADS);
    if (num_blocks_x > 1){
        cudaMalloc(&r_block_offsets, block_sums_bytes);
        cudaMalloc(&g_block_offsets, block_sums_bytes);
        cudaMalloc(&b_block_offsets, block_sums_bytes);
        esclusive_blelloch_scan<<<dimGrid3, dimBlock3>>>(r_block_sums, g_block_sums, b_block_sums,
                                                         r_block_offsets, g_block_offsets, b_block_offsets,
                                                         num_blocks_x);
        aos_final_propagation<<<dimGrid2, dimBlock>>>(d_aos_image, r_block_offsets, g_block_offsets,
                                                      b_block_offsets, num_blocks_x, stb.width);
    }

    PixelIntegral* d_aos_transp_image;
    cudaMalloc(&d_aos_transp_image, aos_image_bytes);
    const int elements_per_block_dim = TRANSPOSE_TILE_DIM;
    int num_blocks_transp_x = (stb.width + elements_per_block_dim - 1) / elements_per_block_dim;
    int num_blocks_transp_y = (stb.height + elements_per_block_dim - 1) / elements_per_block_dim;
    dim3 dimGridTransp(num_blocks_transp_x, num_blocks_transp_y);
    dim3 dimBlockTransp(elements_per_block_dim, elements_per_block_dim);
    aos_image_transposition<<<dimGridTransp,dimBlockTransp>>>(d_aos_image, d_aos_transp_image,
                                                              stb.width, stb.height);


    cudaFree(r_block_sums);
    cudaFree(g_block_sums);
    cudaFree(b_block_sums);
    num_blocks_x = (stb.height + elements_per_block - 1) / elements_per_block;
    block_sums_bytes = num_blocks_x * sizeof(uint32_t) * stb.width;
    cudaMalloc(&r_block_sums, block_sums_bytes);
    cudaMalloc(&g_block_sums, block_sums_bytes);
    cudaMalloc(&b_block_sums, block_sums_bytes);

    dimGrid2 = dim3(num_blocks_x, stb.width);
    aos_inclusive_blelloch_scan<<<dimGrid2, dimBlock>>>(d_aos_transp_image, r_block_sums, g_block_sums, b_block_sums,
                                                        num_blocks_x, stb.height);

    if (num_blocks_x > 1)
    {
        if (r_block_offsets!=nullptr) cudaFree(r_block_offsets);
        cudaMalloc(&r_block_offsets, block_sums_bytes);
        if (g_block_offsets!=nullptr) cudaFree(g_block_offsets);
        cudaMalloc(&g_block_offsets, block_sums_bytes);
        if (b_block_offsets!=nullptr) cudaFree(b_block_offsets);
        cudaMalloc(&b_block_offsets, block_sums_bytes);

        dimGrid3 = dim3(1, stb.width);
        esclusive_blelloch_scan<<<dimGrid3, dimBlock3>>>(r_block_sums, g_block_sums, b_block_sums,
                                                         r_block_offsets, g_block_offsets, b_block_offsets,
                                                         num_blocks_x);
        aos_final_propagation<<<dimGrid2, dimBlock>>>(d_aos_transp_image, r_block_offsets, g_block_offsets,
                                                      b_block_offsets, num_blocks_x, stb.height);
    }

    num_blocks_transp_x = (stb.height + elements_per_block_dim - 1) / elements_per_block_dim;
    num_blocks_transp_y = (stb.width + elements_per_block_dim - 1) / elements_per_block_dim;
    dimGridTransp = dim3(num_blocks_transp_x, num_blocks_transp_y);
    aos_image_transposition<<<dimGridTransp,dimBlockTransp>>>(d_aos_transp_image, d_aos_image,
                                                              stb.height, stb.width);

    cudaFree(r_block_sums);
    cudaFree(g_block_sums);
    cudaFree(b_block_sums);
    if (r_block_offsets != nullptr) cudaFree(r_block_offsets);
    if (r_block_offsets != nullptr) cudaFree(g_block_offsets);
    if (r_block_offsets != nullptr) cudaFree(b_block_offsets);
    cudaFree(d_aos_transp_image);

    std::vector<PixelIntegral> h_aos_image(numPixels);
    cudaMemcpy(h_aos_image.data(), d_aos_image, aos_image_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_aos_image);

    return h_aos_image;
}