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
#define TILE_PER_WARP_Y 2
#define TILE_PER_WARP_X 1
#define WARP_PER_BLOCK_Y (TILE_PER_BLOCK_Y / TILE_PER_WARP_Y)
#define WARP_PER_BLOCK_X (TILE_PER_BLOCK_X / TILE_PER_WARP_X)

#define COMPUTE_WARP_NUM (WARP_PER_BLOCK_Y * WARP_PER_BLOCK_X)
#define LOAD_WARP_NUM 8

const int MTileSize = TILE_PER_BLOCK_Y * 16;
const int NTileSize = TILE_PER_BLOCK_X * 16;
const int KTileSize = 64;
const int KTileSizeSkew = 16;
const int CSkew = 8;

__global__ void MM_kernel(int M, int N, int K, half *A, half *B, float *C){
    int idx = threadIdx.x;
    int warpIdx = idx / WARP_SIZE;
    bool isLoadWarp;
    int y, x;
    if(warpIdx >= COMPUTE_WARP_NUM){
        idx -= COMPUTE_WARP_NUM * WARP_SIZE;
        y = x = 0;
        isLoadWarp = true;
    }else{
        y = warpIdx / WARP_PER_BLOCK_X;
        x = warpIdx % WARP_PER_BLOCK_X;
        isLoadWarp = false;
    }

    int row = blockIdx.y * MTileSize;
    int col = blockIdx.x * NTileSize;
    
    __shared__ __align__(128) int4 ATile_128[2 * MTileSize * (KTileSize + KTileSizeSkew) * sizeof(half) / sizeof(int4)];
    __shared__ __align__(128) int4 BTile_128[2 * NTileSize * (KTileSize + KTileSizeSkew) * sizeof(half) / sizeof(int4)];
    __shared__ __align__(128) int4 CTile_128[MTileSize * (NTileSize + CSkew) * sizeof(float) / sizeof(int4)];
    half *ATile_16 = (half*)ATile_128;
    half *BTile_16 = (half*)BTile_128;
    float *CTile_32 = (float*)CTile_128;

    int computeIdx = 0;
    int loadIdx = computeIdx ^ 1;

    // preload A and B tiles
    if(isLoadWarp){
        // load A tile
#pragma unroll
        for(int i = idx; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * (LOAD_WARP_NUM)){
            int m = i / (KTileSize * sizeof(half) / sizeof(int4));
            int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

            int r = row + m;
            int c = 0 + k2;
            // *((int4*)&ATile[computeIdx][m][k2]) = *((int4*)&A[r * K + c]);
            ATile_128[(computeIdx * (MTileSize * (KTileSize + KTileSizeSkew)) + (m * (KTileSize + KTileSizeSkew) + k2)) >> 3] = *((int4*)&A[r * K + c]);
        }

        // load B tile
#pragma unroll
        for(int i = idx; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * (LOAD_WARP_NUM)){
            int n = i / (KTileSize * sizeof(half) / sizeof(int4));
            int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

            int r = col + n;
            int c = 0 + k2;
            // *((int4*)&BTile[computeIdx][n][k2]) = *((int4*)&B[r * K + c]);
            BTile_128[(computeIdx * (NTileSize * (KTileSize + KTileSizeSkew)) + (n * (KTileSize + KTileSizeSkew) + k2)) >> 3] = *((int4*)&B[r * K + c]);
        }
    }

    __syncthreads();

    if(isLoadWarp){
#pragma unroll
        for(int k = 0; k < K; k += KTileSize){
            if(k + KTileSize < K){
                // load A tile
#pragma unroll
                for(int i = idx; i < MTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * LOAD_WARP_NUM){
                    int m = i / (KTileSize * sizeof(half) / sizeof(int4));
                    int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

                    int r = row + m;
                    int c = k + KTileSize + k2;
                    // *((int4*)&ATile[loadIdx][m][k2]) = *((int4*)&A[r * K + c]);
                    ATile_128[(loadIdx * (MTileSize * (KTileSize + KTileSizeSkew)) + (m * (KTileSize + KTileSizeSkew) + k2)) >> 3] = *((int4*)&A[r * K + c]);
                }

                // load B tile
#pragma unroll
                for(int i = idx; i < NTileSize * KTileSize * sizeof(half) / sizeof(int4); i += WARP_SIZE * LOAD_WARP_NUM){
                    int n = i / (KTileSize * sizeof(half) / sizeof(int4));
                    int k2 = (i % (KTileSize * sizeof(half) / sizeof(int4))) * (sizeof(int4) / sizeof(half));

                    int r = col + n;
                    int c = k + KTileSize + k2;
                    // *((int4*)&BTile[loadIdx][n][k2]) = *((int4*)&B[r * K + c]);
                    BTile_128[(loadIdx * (NTileSize * (KTileSize + KTileSizeSkew)) + (n * (KTileSize + KTileSizeSkew) + k2)) >> 3] = *((int4*)&B[r * K + c]);
                }
            }
            computeIdx ^= 1;
            loadIdx ^= 1;
            __syncthreads();
        }
    }else{
        int loadRegIdx = 0;
        int computeRegIdx = loadRegIdx ^ 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2][TILE_PER_WARP_Y];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[2][TILE_PER_WARP_X];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[TILE_PER_WARP_Y][TILE_PER_WARP_X];
#pragma unroll
        for(int i = 0; i < TILE_PER_WARP_Y; ++i){
#pragma unroll
            for(int j = 0; j < TILE_PER_WARP_X; ++j){
                wmma::fill_fragment(c_frag[i][j], 0.0f);
            }
        }

        // 第一次reg加载
#pragma unroll
        for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
            // wmma::load_matrix_sync(a_frag[y2], &ATile[computeIdx][y * TILE_PER_WARP_Y * 16 + y2 * 16][kk], KTileSize + KTileSizeSkew);
            wmma::load_matrix_sync(a_frag[loadRegIdx][y2], &ATile_16[computeIdx * (MTileSize * (KTileSize + KTileSizeSkew)) + (y * TILE_PER_WARP_Y * 16 + y2 * 16) * (KTileSize + KTileSizeSkew) + 0], KTileSize + KTileSizeSkew);
        }
#pragma unroll
        for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
            // wmma::load_matrix_sync(b_frag[x2], &BTile[computeIdx][x * TILE_PER_WARP_X * 16 + x2 * 16][kk], KTileSize + KTileSizeSkew);
            wmma::load_matrix_sync(b_frag[loadRegIdx][x2], &BTile_16[computeIdx * (NTileSize * (KTileSize + KTileSizeSkew)) + (x * TILE_PER_WARP_X * 16 + x2 * 16) * (KTileSize + KTileSizeSkew) + 0], KTileSize + KTileSizeSkew);
        }
        loadRegIdx ^= 1;
        computeRegIdx ^= 1;

#pragma unroll
        for(int k = 0; k < K; k += KTileSize){
#pragma unroll
            for(int kk = 0; kk < KTileSize; kk += 16){
#pragma unroll
                for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
#pragma unroll
                    for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
                        wmma::mma_sync(c_frag[y2][x2], a_frag[computeRegIdx][y2], b_frag[computeRegIdx][x2], c_frag[y2][x2]);
                    }
                }

                // 下一个tile加载到reg
                if(kk + 16 < KTileSize){
#pragma unroll
                    for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
                        // wmma::load_matrix_sync(a_frag[y2], &ATile[computeIdx][y * TILE_PER_WARP_Y * 16 + y2 * 16][kk], KTileSize + KTileSizeSkew);
                        wmma::load_matrix_sync(a_frag[loadRegIdx][y2], &ATile_16[computeIdx * (MTileSize * (KTileSize + KTileSizeSkew)) + (y * TILE_PER_WARP_Y * 16 + y2 * 16) * (KTileSize + KTileSizeSkew) + kk + 16], KTileSize + KTileSizeSkew);
                    }
#pragma unroll
                    for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
                        // wmma::load_matrix_sync(b_frag[x2], &BTile[computeIdx][x * TILE_PER_WARP_X * 16 + x2 * 16][kk], KTileSize + KTileSizeSkew);
                        wmma::load_matrix_sync(b_frag[loadRegIdx][x2], &BTile_16[computeIdx * (NTileSize * (KTileSize + KTileSizeSkew)) + (x * TILE_PER_WARP_X * 16 + x2 * 16) * (KTileSize + KTileSizeSkew) + kk + 16], KTileSize + KTileSizeSkew);
                    }
                }

#pragma unroll
                for(int y2 = 0; y2 < TILE_PER_WARP_Y; ++y2){
#pragma unroll
                    for(int x2 = 0; x2 < TILE_PER_WARP_X; ++x2){
                        wmma::mma_sync(c_frag[y2][x2], a_frag[computeRegIdx][y2], b_frag[computeRegIdx][x2], c_frag[y2][x2]);
                    }
                }
                loadRegIdx ^= 1;
                computeRegIdx ^= 1;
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
                // wmma::store_matrix_sync(&CTile[y * TILE_PER_WARP_Y * 16 + y2 * 16][x * TILE_PER_WARP_X * 16 + x2 * 16], c_frag[y2][x2], NTileSize + CSkew, wmma::mem_row_major);
                wmma::store_matrix_sync((float*)&CTile_32[(y * TILE_PER_WARP_Y * 16 + y2 * 16) * (NTileSize + CSkew) + (x * TILE_PER_WARP_X * 16 + x2 * 16)], c_frag[y2][x2], NTileSize + CSkew, wmma::mem_row_major);
            }
        }
    }

    __syncthreads();
    
    // 写回全局内存
    if(isLoadWarp){
#pragma unroll
        for(int i = idx; i < MTileSize * NTileSize * sizeof(float) / sizeof(int4); i += WARP_SIZE * (LOAD_WARP_NUM)){
            int m = i / (NTileSize * sizeof(float) / sizeof(int4));
            int n = (i % (NTileSize * sizeof(float) / sizeof(int4))) * (sizeof(int4) / sizeof(float));

            int r = row + m;
            int c = col + n;
            // *((int4*)&C[r * N + c]) = *((int4*)&CTile[m][n]);
            *((int4*)&C[r * N + c]) = *((int4*)&CTile_32[m * (NTileSize + CSkew) + n]);
        }
    }
    __syncthreads();
}

void MM(int M, int N, int K, half *A, half *B, float *C) {
    dim3 blockDim(WARP_SIZE * COMPUTE_WARP_NUM + WARP_SIZE * LOAD_WARP_NUM);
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
    size_t sharedMemPerBlock_ATile = MTileSize * (KTileSize + KTileSizeSkew) * sizeof(half) * 2;
    size_t sharedMemPerBlock_BTile = NTileSize * (KTileSize + KTileSizeSkew) * sizeof(half) * 2;
    size_t sharedMemPerBlock_CTile = MTileSize * (NTileSize + CSkew) * sizeof(float);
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
                printf("%.2f ", C[i * N + j]);
            }
            printf("\n");
        }
    }
    return 0;
}