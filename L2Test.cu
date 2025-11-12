#include <iostream>
using namespace std;
int main(){
    int device_id = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    size_t size = min(int(prop.l2CacheSize * 0.75), prop.persistingL2CacheMaxSize);
    cout<<prop.persistingL2CacheMaxSize<<endl;
}