#include "soa_integral_image_cuda.cuh"
#include "integral_image_cuda_utils.cuh"

__global__ void from_STB_to_SoA_par(const uint8_t* d_rgb_image, uint32_t* d_r, uint32_t* d_g, uint32_t* d_b,
                                    const int numPixels, const int channels){

    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if(p < numPixels)
    {
        int i = p*channels;
        d_r[p] = static_cast<uint32_t>(d_rgb_image[i]);
        d_g[p] = static_cast<uint32_t>(d_rgb_image[i+1]);
        d_b[p] = static_cast<uint32_t>(d_rgb_image[i+2]);
    }
}

__global__ void soa_inclusive_blelloch_scan(uint32_t* d_r, uint32_t* d_g, uint32_t* d_b,
                                            uint32_t* __restrict__ r_block_sums,
                                            uint32_t* __restrict__ g_block_sums,
                                            uint32_t* __restrict__ b_block_sums,
                                            const int num_blocks_x,
                                            const int width){

    constexpr int BLOCK_SIZE = THREADS_PER_BLOCK;
    __shared__ uint32_t r_block[2 * BLOCK_SIZE];
    __shared__ uint32_t g_block[2 * BLOCK_SIZE];
    __shared__ uint32_t b_block[2 * BLOCK_SIZE];
    __shared__ uint32_t totalRedSum, totalGreenSum, totalBlueSum;

    int ix = threadIdx.x;
    int ix_block = ix + BLOCK_SIZE;
    int column = BLOCK_SIZE * 2 * blockIdx.x + ix;
    int row = blockIdx.y;
    int p = row * width + column;
    int p_block = row * width + column + BLOCK_SIZE;

    r_block[ix] = 0;
    g_block[ix] = 0;
    b_block[ix] = 0;
    r_block[ix_block] = 0;
    g_block[ix_block] = 0;
    b_block[ix_block] = 0;

    if (column < width) {
        r_block[ix] = d_r[p];
        g_block[ix] = d_g[p];
        b_block[ix] = d_b[p];
    }
    if (column + BLOCK_SIZE < width) {
        r_block[ix_block] = d_r[p_block];
        g_block[ix_block] = d_g[p_block];
        b_block[ix_block] = d_b[p_block];
    }

    for (int stride = 1; stride <= BLOCK_SIZE; stride *= 2) {
        __syncthreads();
        int index = (ix + 1) * stride * 2 - 1;
        if (index < 2 * BLOCK_SIZE) {
            r_block[index] += r_block[index - stride];
            g_block[index] += g_block[index - stride];
            b_block[index] += b_block[index - stride];
        }
    }

    if (ix == 0) {
        int last_block_elem = 2 * BLOCK_SIZE - 1;

        totalRedSum   = r_block[last_block_elem];
        totalGreenSum = g_block[last_block_elem];
        totalBlueSum  = b_block[last_block_elem];

        int block_idx = row * num_blocks_x + blockIdx.x;
        r_block_sums[block_idx] = totalRedSum;
        g_block_sums[block_idx] = totalGreenSum;
        b_block_sums[block_idx] = totalBlueSum;

        r_block[last_block_elem] = 0;
        g_block[last_block_elem] = 0;
        b_block[last_block_elem] = 0;
    }

    for (int stride = BLOCK_SIZE; stride > 0; stride /= 2) {
        __syncthreads();
        int index = (ix + 1) * stride * 2 - 1;
        if (index < 2 * BLOCK_SIZE) {
            uint32_t tr = r_block[index - stride];
            r_block[index - stride] = r_block[index];
            r_block[index] += tr;

            uint32_t tg = g_block[index - stride];
            g_block[index - stride] = g_block[index];
            g_block[index] += tg;

            uint32_t tb = b_block[index - stride];
            b_block[index - stride] = b_block[index];
            b_block[index] += tb;
        }
    }

    __syncthreads();

    if (column < width) {
        d_r[p] = r_block[ix + 1];
        d_g[p] = g_block[ix + 1];
        d_b[p] = b_block[ix + 1];
    }
    if (column + BLOCK_SIZE < width && ix < BLOCK_SIZE - 1) {
        d_r[p_block] = r_block[ix_block + 1];
        d_g[p_block] = g_block[ix_block + 1];
        d_b[p_block] = b_block[ix_block + 1];
    }
    if (column + BLOCK_SIZE < width && ix == BLOCK_SIZE - 1) {
        d_r[p_block] = totalRedSum;
        d_g[p_block] = totalGreenSum;
        d_b[p_block] = totalBlueSum;
    }
}


__global__ void soa_final_propagation(uint32_t* d_r,
                                      uint32_t* d_g,
                                      uint32_t* d_b,
                                      const uint32_t* __restrict__ r_block_offsets,
                                      const uint32_t* __restrict__ g_block_offsets,
                                      const uint32_t* __restrict__ b_block_offsets,
                                      const int num_blocks_x,
                                      const int width){

    constexpr int BLOCK_SIZE = THREADS_PER_BLOCK;
    int row = blockIdx.y;
    int column = BLOCK_SIZE * 2 * blockIdx.x + threadIdx.x;
    int idx = row * width + column;
    int idx_block = idx + BLOCK_SIZE;
    int offset_idx = row * num_blocks_x + blockIdx.x;

    if (column < width) {
        d_r[idx] += r_block_offsets[offset_idx];
        d_g[idx] += g_block_offsets[offset_idx];
        d_b[idx] += b_block_offsets[offset_idx];
    }
    if (column + BLOCK_SIZE < width) {
        d_r[idx_block] += r_block_offsets[offset_idx];
        d_g[idx_block] += g_block_offsets[offset_idx];
        d_b[idx_block] += b_block_offsets[offset_idx];
    }
}

__global__ void soa_image_transposition(const uint32_t* __restrict__ d_r,
                                        const uint32_t* __restrict__ d_g,
                                        const uint32_t* __restrict__ d_b,
                                        uint32_t* __restrict__ d_r_transp,
                                        uint32_t* __restrict__ d_g_transp,
                                        uint32_t* __restrict__ d_b_transp,
                                        const int inp_width,
                                        const int inp_height){

    constexpr int TILE_DIM = TRANSPOSE_TILE_DIM;
    __shared__ uint32_t tile_r[TILE_DIM * TILE_DIM];
    __shared__ uint32_t tile_g[TILE_DIM * TILE_DIM];
    __shared__ uint32_t tile_b[TILE_DIM * TILE_DIM];

    int ix = threadIdx.x;
    int iy = threadIdx.y;
    int row = blockIdx.y * blockDim.y + iy;
    int column = blockIdx.x * blockDim.x + ix;

    if (row < inp_height && column < inp_width) {
        int idx = row * inp_width + column;
        tile_r[iy * TILE_DIM + ix] = d_r[idx];
        tile_g[iy * TILE_DIM + ix] = d_g[idx];
        tile_b[iy * TILE_DIM + ix] = d_b[idx];
    }

    __syncthreads();

    int transp_row = blockIdx.x * TILE_DIM + iy;
    int transp_col = blockIdx.y * TILE_DIM + ix;

    if (transp_row < inp_width && transp_col < inp_height) {
        int transp_idx = transp_row * inp_height + transp_col;
        d_r_transp[transp_idx] = tile_r[ix * TILE_DIM + iy];
        d_g_transp[transp_idx] = tile_g[ix * TILE_DIM + iy];
        d_b_transp[transp_idx] = tile_b[ix * TILE_DIM + iy];
    }
}


__host__ ImageIntegral compute_SoA_integral_image_par(const STBImage &stb){
    int numPixels = stb.width * stb.height;
    size_t rgb_image_bytes = numPixels * stb.channels * sizeof(uint8_t);
    uint8_t* d_rgb_image;
    cudaMalloc(&d_rgb_image, rgb_image_bytes);
    cudaMemcpy(d_rgb_image, stb.rgb_image, rgb_image_bytes, cudaMemcpyHostToDevice);

    size_t channel_bytes = numPixels * sizeof(uint32_t);
    uint32_t* d_r;
    uint32_t* d_g;
    uint32_t* d_b;
    cudaMalloc(&d_r, channel_bytes);
    cudaMalloc(&d_g, channel_bytes);
    cudaMalloc(&d_b, channel_bytes);

    dim3 dimGrid((numPixels + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    dim3 dimBlock(THREADS_PER_BLOCK);
    from_STB_to_SoA_par<<<dimGrid, dimBlock>>>(d_rgb_image, d_r, d_g, d_b, numPixels, stb.channels);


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
    soa_inclusive_blelloch_scan<<<dimGrid2, dimBlock>>>(d_r, d_g, d_b, r_block_sums, g_block_sums, b_block_sums,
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
        soa_final_propagation<<<dimGrid2, dimBlock>>>(d_r, d_g, d_b, r_block_offsets, g_block_offsets,
                                                      b_block_offsets, num_blocks_x, stb.width);
    }

    uint32_t* d_r_transp;
    uint32_t* d_g_transp;
    uint32_t* d_b_transp;
    cudaMalloc(&d_r_transp, channel_bytes);
    cudaMalloc(&d_g_transp, channel_bytes);
    cudaMalloc(&d_b_transp, channel_bytes);
    const int elements_per_block_dim = TRANSPOSE_TILE_DIM;
    int num_blocks_transp_x = (stb.width + elements_per_block_dim - 1) / elements_per_block_dim;
    int num_blocks_transp_y = (stb.height + elements_per_block_dim - 1) / elements_per_block_dim;
    dim3 dimGridTransp(num_blocks_transp_x, num_blocks_transp_y);
    dim3 dimBlockTransp(elements_per_block_dim, elements_per_block_dim);
    soa_image_transposition<<<dimGridTransp,dimBlockTransp>>>(d_r, d_g, d_b, d_r_transp, d_g_transp, d_b_transp,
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
    soa_inclusive_blelloch_scan<<<dimGrid2, dimBlock>>>(d_r_transp, d_g_transp, d_b_transp,
                                                        r_block_sums, g_block_sums, b_block_sums,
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
        soa_final_propagation<<<dimGrid2, dimBlock>>>(d_r_transp, d_g_transp, d_b_transp,
                                                      r_block_offsets, g_block_offsets,
                                                      b_block_offsets, num_blocks_x, stb.height);
    }

    num_blocks_transp_x = (stb.height + elements_per_block_dim - 1) / elements_per_block_dim;
    num_blocks_transp_y = (stb.width + elements_per_block_dim - 1) / elements_per_block_dim;
    dimGridTransp = dim3(num_blocks_transp_x, num_blocks_transp_y);
    soa_image_transposition<<<dimGridTransp,dimBlockTransp>>>(d_r_transp, d_g_transp, d_b_transp,
                                                         d_r, d_g, d_b,
                                                          stb.height, stb.width);

    cudaFree(r_block_sums);
    cudaFree(g_block_sums);
    cudaFree(b_block_sums);
    if (r_block_offsets != nullptr) cudaFree(r_block_offsets);
    if (r_block_offsets != nullptr) cudaFree(g_block_offsets);
    if (r_block_offsets != nullptr) cudaFree(b_block_offsets);
    cudaFree(d_r_transp);
    cudaFree(d_g_transp);
    cudaFree(d_b_transp);

    ImageIntegral h_soa_image;
    h_soa_image.r.resize(numPixels);
    h_soa_image.g.resize(numPixels);
    h_soa_image.b.resize(numPixels);

    cudaMemcpy(h_soa_image.r.data(), d_r, channel_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_soa_image.g.data(), d_g, channel_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_soa_image.b.data(), d_b, channel_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_r);
    cudaFree(d_g);
    cudaFree(d_b);

    return h_soa_image;
}
