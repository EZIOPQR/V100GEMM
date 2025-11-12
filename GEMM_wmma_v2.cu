// nvcc -arch=sm_70 GEMM_wmma.cu -o GEMM_wmma
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cassert>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cublas_v2.h"
#include <mma.h>

#define RANDOMINPUT true

using namespace nvcuda;
#define WARP_SIZE 32

#define TILE_PER_BLOCK_Y 4
#define TILE_PER_BLOCK_X 4
#define TILE_PER_WARP_Y 1
#define TILE_PER_WARP_X 2
#define WARP_PER_BLOCK_Y (TILE_PER_BLOCK_Y / TILE_PER_WARP_Y)
#define WARP_PER_BLOCK_X (TILE_PER_BLOCK_X / TILE_PER_WARP_X)

#define COMPUTE_WARP_NUM (WARP_PER_BLOCK_Y * WARP_PER_BLOCK_X)

#define MTileSize (TILE_PER_BLOCK_Y * 16)
#define NTileSize (TILE_PER_BLOCK_X * 16)
#define KTileSize 64



__device__ __forceinline__ int swizzle_half(int row, int col){
    const int g = sizeof(int4) / sizeof(half);
    int tmprow = row % (64 / g);
    int tmpcol = col / g;
    int scol = (tmprow ^ tmpcol) * g;
    return scol;
}

__device__ __forceinline__ int swizzle_float(int row, int col) {
    int tmprow = row % 8;
    int tmpcol = col / 4;
    int scol = (tmprow ^ tmpcol) * 4;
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
    __syncwarp();
    int idx = threadIdx.x % 32;
    const int mask2 = (1 << 2) - 1;

    const int rowBias = (idx & (1 << 2)) << 1;
    const int hlflag = (idx & (1 << 4)) >> 2;
    int row, col;

    // load A
    row = hlflag + (idx & mask2);
    row = swap01(row);
    row += rowBias;

#pragma unroll
    for(int k = 0; k < 2; ++k){
        col = k * 8;

        int srow = tile_m * 16 + row;
        int scol = swizzle_half(srow, tile_k * 16 + col);

        *((int4 *)&a_frag[col]) = *((int4 *)(&A[srow * 64 + scol]));
    }
}

__device__ __forceinline__ void load_b_frag(half *B, half *b_frag, int tile_n, int tile_k){
    __syncwarp();
    int idx = threadIdx.x % 32;
    const int mask2 = (1 << 2) - 1;

    const int colBias = (idx & (1 << 3));
    int hlflag = (idx & (1 << 4)) >> 2;
    int row, col;

    // load B
    row = hlflag + (idx & mask2);
    row = swap12(row);
    row += colBias;

#pragma unroll
    for(int k = 0; k < 2; ++k){
        col = k * 8;

        int srow = tile_n * 16 + row;
        int scol = swizzle_half(srow, tile_k * 16 + col);

        *((int4 *)&b_frag[col]) = *((int4 *)(&B[srow * 64 + scol]));
    }
}

__device__ __forceinline__ void store_c_frag(int4 *C, float *c_frag, int tile_m, int tile_n){
    __syncwarp();
    int idx = threadIdx.x % 32;
    int logical_row, logical_col;

    int row_bias1 = (idx & 1) << 1;
    int row_bias2 = (idx & (1 << 4)) >> 2;
    int row_bias3 = (idx & (1 << 2)) << 1;
    logical_row = row_bias1 + row_bias2 + row_bias3;

    int col_bias1 = (idx & 2) << 1;
    int col_bias3 = (idx & (1 << 3));
    logical_col = col_bias1 + col_bias3;

#pragma unroll
    for(int m = 0; m < 2; ++m){
        int tmprow = 16 * tile_m + logical_row + m;
        int tmpcol = 16 * tile_n + logical_col;

        int physical_row = tmprow * 2 + tmpcol / 32;
        int physical_col = tmpcol % 32;

        int physical_col_swizzled = swizzle_float(tmprow, physical_col); 

        physical_col_swizzled = (physical_col_swizzled + ((tmprow & 2) << 3)) & 31;
        C[(physical_row * 32 + physical_col_swizzled) / 4] = *((int4*)&c_frag[m * 4]);          

        // if(blockIdx.x == 0 && blockIdx.y == 0){
        //     if(threadIdx.x == 0){
        //         printf("m = %d\n", m);
        //     }
        //     __syncthreads();
        //     for(int i = 0; i < 32; ++i){
        //         if(threadIdx.x == i){
        //             printf("threadIdx: %d, bank: %d, row: %d\n", threadIdx.x, physical_col_swizzled, physical_row);
        //         }
        //         __syncthreads();
        //     }
        // }
    }
    return;
}


__device__ __forceinline__ void mma_m16n16k16(half *a_frag, half *b_frag, float *c_frag){
    __syncwarp();
    // mma
#pragma unroll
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

__global__ void MM_kernel(int M, int N, int K, half *A, half *B, float *C){
    int idx = threadIdx.x;
    int warpIdx = idx / WARP_SIZE;
    int y, x;
    y = warpIdx / WARP_PER_BLOCK_X;
    x = warpIdx % WARP_PER_BLOCK_X;

    int row = blockIdx.y * MTileSize;
    int col = blockIdx.x * NTileSize;
    
    __shared__ __align__(128) int4 ATile_128[2 * MTileSize * (KTileSize) * sizeof(half) / sizeof(int4)];
    __shared__ __align__(128) int4 BTile_128[2 * NTileSize * (KTileSize) * sizeof(half) / sizeof(int4)];
    __shared__ __align__(128) int4 CTile_128[MTileSize * (NTileSize) * sizeof(float) / sizeof(int4)];
    half *ATile_16 = (half*)ATile_128;
    half *BTile_16 = (half*)BTile_128;
    float *CTile_32 = (float*)CTile_128;

    const int ld_a_num = MTileSize * KTileSize * sizeof(half) / sizeof(int4) / WARP_SIZE;
    const int ld_b_num = NTileSize * KTileSize * sizeof(half) / sizeof(int4) / WARP_SIZE;
    int4 ld_a_reg[ld_a_num];
    int4 ld_b_reg[ld_b_num];

    int computeIdx = 0;
    int loadIdx = computeIdx ^ 1;

    // preload A and B tiles
    // load A tile
#pragma unroll
    for(int i = idx; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM){
        int m = i / (KTileSize * sizeof(half) / sizeof(int4));
        int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

        int r = row + m;
        int c = 0 + k2;
        // *((int4*)&ATile[computeIdx][m][k2]) = *((int4*)&A[r * K + c]);
        ATile_128[(computeIdx * (MTileSize * (KTileSize)) + (m * (KTileSize) + swizzle_half(m, k2))) >> 3] = *((int4*)&A[r * K + c]);
    }

    // load B tile
#pragma unroll
    for(int i = idx; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM){
        int n = i / (KTileSize * sizeof(half) / sizeof(int4));
        int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

        int r = col + n;
        int c = 0 + k2;
        // *((int4*)&BTile[computeIdx][n][k2]) = *((int4*)&B[r * K + c]);
        BTile_128[(computeIdx * (NTileSize * (KTileSize)) + (n * (KTileSize) + swizzle_half(n, k2))) >> 3] = *((int4*)&B[r * K + c]);
    }
    __syncthreads();

    __align__(16) half a_frag[TILE_PER_WARP_Y][16];
    __align__(16) half b_frag[TILE_PER_WARP_X][16];
    __align__(16) float c_frag[TILE_PER_WARP_Y][TILE_PER_WARP_X][8];

    
#pragma unroll
    for(int i = 0; i < TILE_PER_WARP_Y; ++i){
#pragma unroll
        for(int j = 0; j < TILE_PER_WARP_X; ++j){
#pragma unroll
            for(int k = 0; k < 8; ++k){
                c_frag[i][j][k] = 0.0f;
            }
        }
    }
    __syncthreads();

    for(int k = 0; k < K; k += KTileSize){
        if(k + KTileSize < K){
            #pragma unroll
            for(int i = idx, t = 0; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM, ++t){
                int m = i / (KTileSize * sizeof(half) / sizeof(int4));
                int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

                int r = row + m;
                int c = k + KTileSize + k2;

                ld_a_reg[t] = *((int4*)&A[r * K + c]);
            }

            #pragma unroll
            for(int i = idx, t = 0; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM, ++t){
                int n = i / (KTileSize * sizeof(half) / sizeof(int4));
                int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

                int r = col + n;
                int c = k + KTileSize + k2;
                
                ld_b_reg[t] = *((int4*)&B[r * K + c]);
            }
//             // load A tile
// #pragma unroll
//             for(int i = idx; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM){
//                 int m = i / (KTileSize * sizeof(half) / sizeof(int4));
//                 int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

//                 int r = row + m;
//                 int c = k + KTileSize + k2;
//                 // *((int4*)&ATile[loadIdx][m][k2]) = *((int4*)&A[r * K + c]);
//                 ATile_128[(loadIdx * (MTileSize * (KTileSize)) + (m * (KTileSize) + swizzle_half(m, k2))) >> 3] = *((int4*)&A[r * K + c]);
//             }

//             // load B tile
// #pragma unroll
//             for(int i = idx; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM){
//                 int n = i / (KTileSize * sizeof(half) / sizeof(int4));
//                 int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

//                 int r = col + n;
//                 int c = k + KTileSize + k2;
//                 // *((int4*)&BTile[loadIdx][n][k2]) = *((int4*)&B[r * K + c]);
//                 BTile_128[(loadIdx * (NTileSize * (KTileSize)) + (n * (KTileSize) + swizzle_half(n, k2))) >> 3] = *((int4*)&B[r * K + c]);
//             }

        }


#pragma unroll
        for(int kk = 0; kk < KTileSize; kk += 16){
#pragma unroll
            for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
                load_a_frag(&ATile_16[computeIdx * (MTileSize * KTileSize)], a_frag[y2], y * TILE_PER_WARP_Y + y2, kk / 16);
            }
#pragma unroll
            for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
                load_b_frag(&BTile_16[computeIdx * (NTileSize * KTileSize)], b_frag[x2], x * TILE_PER_WARP_X + x2, kk / 16);
            }

            __syncwarp();

#pragma unroll
            for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
#pragma unroll
                for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
                    mma_m16n16k16(a_frag[y2], b_frag[x2], c_frag[y2][x2]);
                }
            }
            __syncwarp();
        }

        if(k + KTileSize < K){
            #pragma unroll
            for(int i = idx, t = 0; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM, ++t){
                int m = i / (KTileSize * sizeof(half) / sizeof(int4));
                int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

                ATile_128[(loadIdx * (MTileSize * (KTileSize)) + (m * (KTileSize) + swizzle_half(m, k2))) >> 3] = ld_a_reg[t];
            }

            #pragma unroll
            for(int i = idx, t = 0; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * COMPUTE_WARP_NUM, ++t){
                int n = i / (KTileSize * sizeof(half) / sizeof(int4));
                int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));
                
                BTile_128[(loadIdx * (NTileSize * (KTileSize)) + (n * (KTileSize) + swizzle_half(n, k2))) >> 3] = ld_b_reg[t];
            }
        }

        computeIdx ^= 1;
        loadIdx ^= 1;
        __syncthreads();    
    }

    // store C tile
#pragma unroll
    for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
#pragma unroll
        for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
            store_c_frag(CTile_128, c_frag[y2][x2], y * TILE_PER_WARP_Y + y2, x * TILE_PER_WARP_X + x2);
        }
    }

    __syncthreads();
    
    // 写回全局内存
#pragma unroll
    for(int i = idx; i < MTileSize * NTileSize / 4; i += WARP_SIZE * COMPUTE_WARP_NUM){
        int m = i / (NTileSize / 4);
        int n = i % (NTileSize / 4) * 4;

        int r = row + m;
        int c = col + n;
        
        int physical_m = m * 2 + n / 32;
        int physical_n = swizzle_float(m, n % 32);
        physical_n =  (physical_n + ((m & 2) << 3)) & 31;
        *((int4*)&C[r * N + c]) = CTile_128[(physical_m * 32 + physical_n) / 4];
    }
    // if(threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0){
    //     for(int i = 0; i < 16; ++i){
    //         for(int j = 0; j < 64; ++j){
    //             printf("%.2f\t", CTile_32[i * 64 + j]);
    //         }
    //         printf("\n");
    //     }
    // }
    __syncthreads();
}

void MM(int M, int N, int K, half *A, half *B, float *C) {
    dim3 blockDim(WARP_SIZE * COMPUTE_WARP_NUM);
    dim3 gridDim(N / NTileSize, M / MTileSize);
    MM_kernel<<<gridDim, blockDim>>>(M, N, K, A, B, C);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("kernel launch err: %s\n", cudaGetErrorString(err)); }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("kernel runtime err: %s\n", cudaGetErrorString(err)); }
}

int main(){
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Max shared memory per block: %d bytes\n", (int)prop.sharedMemPerBlock);
    printf("Max shared memory per SM: %d bytes\n", (int)prop.sharedMemPerMultiprocessor);
    assert(MTileSize % 16 == 0 && NTileSize % 16 == 0 && KTileSize % 16 == 0);

    half *A, *B;
    float *C;
    int M = 8192, N = 8192, K = 8192;
    // calculate shared memory per block
    size_t sharedMemPerBlock_ATile = MTileSize * (KTileSize) * sizeof(half) * 2;
    size_t sharedMemPerBlock_BTile = NTileSize * (KTileSize) * sizeof(half) * 2;
    size_t sharedMemPerBlock_CTile = MTileSize * (NTileSize) * sizeof(float);
    size_t sharedMemPerBlock = sharedMemPerBlock_ATile + sharedMemPerBlock_BTile + sharedMemPerBlock_CTile;
    printf("Shared memory per block: %zu bytes\n", sharedMemPerBlock);
    printf("Atile size: %zu bytes\nBtile size: %zu bytes\nCtile size: %zu bytes\n", sharedMemPerBlock_ATile, sharedMemPerBlock_BTile, sharedMemPerBlock_CTile);

    A = (half*)malloc(M * K * sizeof(half));
    B = (half*)malloc(K * N * sizeof(half));
    C = (float*)malloc(M * N * sizeof(float));
    if(!RANDOMINPUT){
        freopen("matrixA.txt", "r", stdin);
    }
    if(!RANDOMINPUT){
        for(int i = 0; i < M; ++i){
            for(int j = 0; j < K; ++j){
                float tmp;
                if(!RANDOMINPUT){
                    scanf("%f", &tmp);
                }else{
                    tmp = static_cast <float> (rand()) / (static_cast <float> (RAND_MAX/2)) - 1.0f;
                }
                A[i * K + j] = __float2half(tmp);
            }
        }
        if(!RANDOMINPUT){
            freopen("matrixB.txt", "r", stdin);
        }
        for(int i = 0; i < K; ++i){
            for(int j = 0; j < N; ++j){
                float tmp;
                if(!RANDOMINPUT){
                    scanf("%f", &tmp);
                }else{
                    tmp = static_cast <float> (rand()) / (static_cast <float> (RAND_MAX/2)) - 1.0f;
                }
                B[j * K + i] = __float2half(tmp);
            }
        }
    }

    half *d_A, *d_B;
    float *d_C;
    cudaError_t stat1, stat2, stat3;
    stat1 = cudaMalloc((void**)&d_A, M * K * sizeof(half));
    stat2 = cudaMalloc((void**)&d_B, K * N * sizeof(half));
    stat3 = cudaMalloc((void**)&d_C, M * N * sizeof(float));
    if(stat1 != cudaSuccess || stat2 != cudaSuccess || stat3 != cudaSuccess){
        printf("cudaMalloc failed\n");
        return -1;
    }
    if(!RANDOMINPUT){
        cudaMemset(d_C, 0, M * N * sizeof(float));
        cudaMemcpy(d_A, A, M * K * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B, K * N * sizeof(half), cudaMemcpyHostToDevice);
    }
    
    // record start time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    MM(M, N, K, d_A, d_B, d_C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time for GEMM: %f ms\n", milliseconds);
    long long operations = 2 * (long long)M * (long long)N * (long long)K;
    double gflops = (double)operations / (milliseconds / 1000.0) / 1.0e9;
    printf("GEMM GFLOPS: %f \n", gflops);


    cudaMemcpy(C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    if(!RANDOMINPUT){
        freopen("matrixC_test.txt", "w", stdout);
        for(int i = 0; i < M; ++i){
            for(int j = 0; j < N; ++j){
                printf("%.2f\t", C[i * N + j]);
            }
            printf("\n");
        }
    }
    return 0;
}