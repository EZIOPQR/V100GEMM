//nvcc -lcublas GEMM_cuBlas.cu -o GEMM_cuBlas
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "cublas_v2.h"
#define M 16384
#define N 16384
#define K 16384
#define IDX2F(i,j,ld) ((((j)-1)*(ld))+((i)-1))

int main (void){
    cudaError_t cudaStat;
    cublasStatus_t stat;
    cublasHandle_t handle;
    int i, j;
    half* devPtrA, *devPtrB;
    float *devPtrC;
    half* a = 0, *b = 0;
    float *c = 0;
    a = (half *)malloc (M * K * sizeof (*a));
    if (!a) {
        printf ("host memory allocation failed A");
        return EXIT_FAILURE;
    }
    b = (half *)malloc (N * K * sizeof (*b));
    if (!b) {
        printf ("host memory allocation failed B");
        return EXIT_FAILURE;
    }
    c = (float *)malloc (M * N * sizeof (*c));
    if (!c) {
        printf ("host memory allocation failed C");
        return EXIT_FAILURE;
    }

    // freopen("matrixA.txt", "r", stdin);
    // for (i = 1; i <= M; i++) {
    //     for (j = 1; j <= K; j++) {
    //         float tmp;
    //         scanf("%f", &tmp);
    //         a[IDX2F(i,j,M)] = __float2half(tmp);
    //     }
    // }
    // freopen("matrixB.txt", "r", stdin);
    // for(i = 1; i <= K; i++) {
    //     for(j = 1; j <= N; j++) {
    //         float tmp;
    //         scanf("%f", &tmp);
    //         b[IDX2F(i,j,K)] = __float2half(tmp);
    //     }
    // }


    cudaStat = cudaMalloc ((void**)&devPtrA, M*K*sizeof(*a));
    if (cudaStat != cudaSuccess) {
        printf ("device memory allocation failed A");
        free (a);
        return EXIT_FAILURE;
    }
    cudaStat = cudaMalloc ((void**)&devPtrB, N*K*sizeof(*b));
    if (cudaStat != cudaSuccess) {
        printf ("device memory allocation failed B");
        free (b);
        return EXIT_FAILURE;
    }
    cudaStat = cudaMalloc ((void**)&devPtrC, M*N*sizeof(*c));
    if (cudaStat != cudaSuccess) {
        printf ("device memory allocation failed C");
        free (c);
        return EXIT_FAILURE;
    }


    stat = cublasCreate(&handle);
    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf ("CUBLAS initialization failed\n");
        free (a);
        free (b);
        free (c);
        cudaFree (devPtrA);
        cudaFree (devPtrB);
        cudaFree (devPtrC);
        return EXIT_FAILURE;
    }
    cublasStatus_t stat1 = cublasSetMatrix (M, K, sizeof(*a), a, M, devPtrA, M);
    cublasStatus_t stat2 = cublasSetMatrix (K, N, sizeof(*b), b, K, devPtrB, K);
    cublasStatus_t stat3 = cublasSetMatrix (M, N, sizeof(*c), c, M, devPtrC, M);
    if (stat1 != CUBLAS_STATUS_SUCCESS || stat2 != CUBLAS_STATUS_SUCCESS || stat3 != CUBLAS_STATUS_SUCCESS) {
        printf ("data download failed");
        free (a);
        free (b);
        free (c);
        cudaFree (devPtrA);
        cudaFree (devPtrB);
        cudaFree (devPtrC);
        cublasDestroy(handle);
        return EXIT_FAILURE;
    }

    float alpha = 1.0, beta = 0.0;
    // record start time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stat = cublasGemmEx (handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, 
                        &alpha, devPtrA, CUDA_R_16F, M, devPtrB, CUDA_R_16F, K, 
                        &beta, devPtrC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time for CUBLAS SGEMM: %f ms\n", milliseconds);
    long long operations = 2 * (long long)M * (long long)N * (long long)K;
    double gflops = (double)operations / (milliseconds / 1000.0) / 1.0e9;
    printf("CUBLAS SGEMM GFLOPS: %f \n", gflops);

    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf ("kernel execution failed");
        free (a);
        free (b);
        free (c);
        cudaFree (devPtrA);
        cudaFree (devPtrB);
        cudaFree (devPtrC);
        cublasDestroy(handle);
        return EXIT_FAILURE;
    }

    stat = cublasGetMatrix (M, N, sizeof(*c), devPtrC, M, c, M);
    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf ("data upload failed");
        free (a);
        free (b);
        free (c);
        cudaFree (devPtrA);
        cudaFree (devPtrB);
        cudaFree (devPtrC);
        cublasDestroy(handle);
        return EXIT_FAILURE;
    }
    // freopen("matrixC.txt", "w", stdout);
    // for (i = 1; i <= M; i++) {
    //     for (j = 1; j <= N; j++) {
    //         printf ("%.2f ", c[IDX2F(i,j,M)]);
    //     }
    //     printf ("\n");
    // }

    cudaFree (devPtrA);
    cudaFree (devPtrB);
    cudaFree (devPtrC);
    cublasDestroy(handle);
    free(a);
    free(b);
    free(c);
    return EXIT_SUCCESS;
}