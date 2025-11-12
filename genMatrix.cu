#include <iostream>
using namespace std;
int main(){
    int M = 64, N = 64, K = 64;
    cin>>M>>N>>K;
    float *A = new float[M*K];
    float *B = new float[K*N];

    // initialize matrices A and B with values between -1 and 1
    for(int i = 0; i < M*K; i++){
        A[i] = static_cast <float> (rand()) / (static_cast <float> (RAND_MAX/2)) - 1.0f;
    }
    for(int i = 0; i < K*N; i++){
        B[i] = static_cast <float> (rand()) / (static_cast <float> (RAND_MAX/2)) - 1.0f;
    }

    freopen("matrixA.txt", "w", stdout);
    for(int i = 0; i < M; i++){
        for(int j = 0; j < K; j++){
            cout << A[i*K + j] << " ";
        }
        cout << endl;
    }

    freopen("matrixB.txt", "w", stdout);
    for(int i = 0; i < K; i++){
        for(int j = 0; j < N; j++){
            cout << B[i*N + j] << " ";
        }
        cout << endl;
    }


    delete[] A;
    delete[] B;

    return 0;
}