#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cassert>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cublas_v2.h"
#include <mma.h>
using namespace nvcuda;

__device__ __forceinline__ int swizzle_float(int row, int col) {
    const int g = sizeof(int4) / sizeof(float);

    int tmprow = row % (32 / g);
    int tmpcol = col / g;
    int scol = (tmprow ^ tmpcol) * g;
    return scol;
}

__global__ void k1() {
    __shared__ int a[32 * 32];
    int idx = threadIdx.x;
    int4 tmp;

    int row_bias1 = (idx & 1) << 1;
    int row_bias2 = (idx & (1 << 4)) >> 2;
    int row_bias3 = (idx & (1 << 2)) << 1;
    int logical_row = row_bias1 + row_bias2 + row_bias3;

    int col_bias1 = (idx & 2) << 1;
    int col_bias3 = (idx & (1 << 3));
    int logical_col = col_bias1 + col_bias3;

    int tmprow = logical_row;
    int tmpcol = logical_col;

    int physical_row = tmprow * 2 + tmpcol / 32;
    int physical_col = tmpcol % 32;

    int physical_col_swizzled = swizzle_float(tmprow, physical_col);

    tmp = *((int4*)&a[physical_row * 32 + physical_col]);

    for(int i = 0; i < 32; i++){
        if(idx == i){
            // printf("thread %d: %d, %d, %d, %d\n", idx, tmp.x, tmp.y, tmp.z, tmp.w);
            printf("thread %d: %d, %d\n", idx, physical_row, physical_col);
        }
        __syncthreads();
    }
    __syncthreads();
}

int main(){
    k1<<<1,32>>>();
    cudaDeviceSynchronize();
    return 0;
}