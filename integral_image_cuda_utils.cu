#include "integral_image_cuda_utils.cuh"

__global__ void esclusive_blelloch_scan(const uint32_t* __restrict__ r_block_sums,
                                        const uint32_t* __restrict__ g_block_sums,
                                        const uint32_t* __restrict__ b_block_sums,
                                        uint32_t* __restrict__ r_block_offsets,
                                        uint32_t* __restrict__ g_block_offsets,
                                        uint32_t* __restrict__ b_block_offsets,
                                        const int num_blocks_x){

    constexpr int BLOCK_SIZE = EXCLUSIVE_SCAN_THREADS;
    __shared__ uint32_t r_block[2*BLOCK_SIZE];
    __shared__ uint32_t g_block[2*BLOCK_SIZE];
    __shared__ uint32_t b_block[2*BLOCK_SIZE];

    int ix = threadIdx.x;
    int ix_block = ix + BLOCK_SIZE;
    int column = BLOCK_SIZE * 2 * blockIdx.x + ix;
    int row = blockIdx.y;
    int elem = row * num_blocks_x + column;
    int elem_block = elem + BLOCK_SIZE;

    r_block[ix] = 0;
    r_block[ix_block] = 0;
    g_block[ix] = 0;
    g_block[ix_block] = 0;
    b_block[ix] = 0;
    b_block[ix_block] = 0;

    if (column < num_blocks_x){
        r_block[ix] = r_block_sums[elem];
        g_block[ix] = g_block_sums[elem];
        b_block[ix] = b_block_sums[elem];
    }
    if (column + BLOCK_SIZE < num_blocks_x){
        r_block[ix_block] = r_block_sums[elem_block];
        g_block[ix_block] = g_block_sums[elem_block];
        b_block[ix_block] = b_block_sums[elem_block];
    }

    for(int stride=1; stride<=BLOCK_SIZE; stride*=2){
        __syncthreads();

        int index = (ix + 1) * stride * 2 - 1;

        if(index < 2*BLOCK_SIZE){
            r_block[index] += r_block[index-stride];
            g_block[index] += g_block[index-stride];
            b_block[index] += b_block[index-stride];
        }
    }

    if(ix == 0){
        int last_block_elem = 2 * BLOCK_SIZE - 1;
        r_block[last_block_elem] = 0;
        g_block[last_block_elem] = 0;
        b_block[last_block_elem] = 0;
    }

    for(int stride=BLOCK_SIZE; stride>0; stride/=2){
        __syncthreads();

        int index = (ix + 1) * stride * 2 - 1;

        if(index < 2*BLOCK_SIZE){
            uint32_t tr = r_block[index-stride];
            r_block[index-stride] = r_block[index];
            r_block[index] += tr;
            uint32_t tg = g_block[index-stride];
            g_block[index-stride] = g_block[index];
            g_block[index] += tg;
            uint32_t tb = b_block[index-stride];
            b_block[index-stride] = b_block[index];
            b_block[index] += tb;
        }
    }

    __syncthreads();

    if(column < num_blocks_x){
        r_block_offsets[elem] = r_block[ix];
        g_block_offsets[elem] = g_block[ix];
        b_block_offsets[elem] = b_block[ix];
    }
    if(column + BLOCK_SIZE < num_blocks_x){
        r_block_offsets[elem_block] = r_block[ix_block];
        g_block_offsets[elem_block] = g_block[ix_block];
        b_block_offsets[elem_block] = b_block[ix_block];
    }
}