#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cassert>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cublas_v2.h"
#include <mma.h>
using namespace nvcuda;

__device__ __forceinline__ int swizzle_half(int row, int col){
    const int g = sizeof(int4) / sizeof(half);
    int tmprow = row % (64 / g);
    int tmpcol = col / g;
    int scol = (tmprow ^ tmpcol) * g;
    return scol;
}

__device__ __forceinline__ int swizzle_float(int row, int col) {
    const int g = sizeof(int4) / sizeof(float);

    int tmprow = row % (32 / g);
    int tmpcol = col / g;
    int scol = (tmprow ^ tmpcol) * g;
    return scol;
}

__device__ __forceinline__ int swap12(int x) {
    int mask = ((x >> 1) ^ (x >> 2)) & 1;
    return x ^ ((mask << 1) | (mask << 2));
}

__device__ __forceinline__ int swap01(int x) {
    int mask = ((x >> 0) ^ (x >> 1)) & 1;
    return x ^ ((mask << 0) | (mask << 1));
}

__device__ __forceinline__ void load_a_frag(half *A, half *a_frag, int tile_m, int tile_k){
    int idx = threadIdx.x;
    const int mask2 = (1 << 2) - 1;

    const int rowBias = (idx & (1 << 2)) << 1;
    const int hlflag = (idx & (1 << 4)) >> 2;
    int row, col;

    // load A
    row = hlflag + (idx & mask2);
    row = swap01(row);
    row += rowBias;

    for(int k = 0; k < 2; ++k){
        col = k * 8;

        int srow = row;
        int scol = swizzle_half(tile_m * 16 + row, tile_k * 16 + col);

        *((int4 *)&a_frag[col]) = *((int4 *)(&A[srow * 64 + scol]));
    }
}

__device__ __forceinline__ void load_b_frag(half *B, half *b_frag, int tile_n, int tile_k){
    int idx = threadIdx.x;
    const int mask2 = (1 << 2) - 1;

    const int colBias = (idx & (1 << 3));
    int hlflag = (idx & (1 << 4)) >> 2;
    int row, col;

    // load B
    row = hlflag + (idx & mask2);
    row = swap12(row);
    row += colBias;

    for(int k = 0; k < 2; ++k){
        col = k * 8;

        int srow = row;
        int scol = swizzle_half(tile_n * 16 + row, tile_k * 16 + col);

        *((int4 *)&b_frag[col]) = *((int4 *)(&B[srow * 64 + scol]));
    }
}

__device__ __forceinline__ void store_c_frag(float *C, float *c_frag, int tile_m, int tile_n){
    int idx = threadIdx.x;
    int logical_row, logical_col;

    int row_bias1 = (idx & 1) << 1;
    int row_bias2 = (idx & (1 << 4)) >> 2;
    int row_bias3 = (idx & (1 << 2)) << 1;
    logical_row = row_bias1 + row_bias2 + row_bias3;

    int col_bias1 = (idx & 2) << 1;
    int col_bias3 = (idx & (1 << 3));
    logical_col = col_bias1 + col_bias3;

    for(int m = 0; m < 2; ++m){
        int tmprow = 16 * tile_m + logical_row + m;
        int tmpcol = 16 * tile_n + logical_col;

        int physical_row = tmprow * 2 + tmpcol / 32;
        int physical_col = tmpcol % 32;

        int physical_col_swizzled = swizzle_float(physical_row, physical_col);
        if(idx == 1){
            printf("%d %d\n", tmprow, tmpcol);
        }

        *((int4*)&C[physical_row * 32 + physical_col_swizzled]) = *((int4*)&c_frag[m * 4]);
    }
}


__device__ __forceinline__ void mma_m16n16k16(half *a_frag, half *b_frag, float *c_frag){
    // mma
    for(int k = 0; k < 16; k += 4){
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11}, "
            "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
            : "=f"(c_frag[0]), "=f"(c_frag[1]), "=f"(c_frag[4]), "=f"(c_frag[5]), "=f"(c_frag[2]), "=f"(c_frag[3]), "=f"(c_frag[6]), "=f"(c_frag[7])
            : "r"(*((int*)&a_frag[k])), "r"(*((int*)&a_frag[k + 2])),
            "r"(*((int*)&b_frag[k])), "r"(*((int*)&b_frag[k + 2])),
            "f"(c_frag[0]), "f"(c_frag[1]), "f"(c_frag[4]), "f"(c_frag[5]), "f"(c_frag[2]), "f"(c_frag[3]), "f"(c_frag[6]), "f"(c_frag[7])
        );
    }
}

__global__ void k1(half *A, half *B, float *C){
    __shared__ half a[64 * 64];
    __shared__ half b[64 * 64];
    __shared__ float c[64 * 64];
    const int g = sizeof(int4) / sizeof(half);

    int idx = threadIdx.x;

    
    // load A
    for(int i = idx; i < 64 * 64 / g; i += 32){
        int grow = i / (64 / g);
        int gcol = i % (64 / g) * g;

        int srow = grow;
        int scol = swizzle_half(grow, gcol);

        *((int4*)(&a[srow * 64 + scol])) = *((int4*)(&A[grow * 64 + gcol]));
    }

    // load B
    for(int i = idx; i < 64 * 64 / g; i += 32){
        int grow = i / (64 / g);
        int gcol = i % (64 / g) * g;

        int srow = grow;
        int scol = swizzle_half(grow, gcol);

        *((int4*)(&b[srow * 64 + scol])) = *((int4*)(&B[grow * 64 + gcol]));
    }

    __syncthreads();

    half a_frag[16];
    half b_frag[16];
    float c_frag[8] = {0.0f};
    load_a_frag(a, a_frag, 0, 0);
    load_b_frag(b, b_frag, 0, 0);
    mma_m16n16k16(a_frag, b_frag, c_frag);
    store_c_frag(c, c_frag, 0, 0);
}

int main(){
    half *A; // 64*64, row major
    half *B; // 64*64, col major
    float *C; // 64*64, row major

    A = (half*)malloc(64 * 64 * sizeof(half));
    B = (half*)malloc(64 * 64 * sizeof(half));
    C = (float*)malloc(64 * 64 * sizeof(float));

    for(int i = 0; i < 16; ++i){
        for(int j = 0; j < 16; ++j){
            A[i * 64 + j] = __float2half(static_cast<float>(i * 16 + j));
            B[i * 64 + j] = __float2half(static_cast<float>(i * 16 + j));
            C[i * 64 + j] = __float2half(0.0f);
        }
    }

    half *d_A, *d_B;
    float *d_C;
    cudaMalloc((void**)&d_A, 64 * 64 * sizeof(half));
    cudaMalloc((void**)&d_B, 64 * 64 * sizeof(half));
    cudaMalloc((void**)&d_C, 64 * 64 * sizeof(float));

    cudaMemcpy(d_A, A, 64 * 64 * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, 64 * 64 * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemset(d_C, 0, 64 * 64 * sizeof(float));

    k1<<<1,32>>>(d_A, d_B, d_C);

    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        printf("kernel failed: %s\n", cudaGetErrorString(e));
    }
    cudaDeviceReset();
    return 0;
}