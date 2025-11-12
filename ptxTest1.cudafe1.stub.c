#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wcast-qual"
#define __NV_CUBIN_HANDLE_STORAGE__ static
#if !defined(__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#endif
#include "crt/host_runtime.h"
#include "ptxTest1.fatbin.c"
extern void __device_stub__Z2k1P6__halfS0_Pf(half *, half *, float *);
static void __nv_cudaEntityRegisterCallback(void **);
static void __sti____cudaRegisterAll(void) __attribute__((__constructor__));
void __device_stub__Z2k1P6__halfS0_Pf(half *__par0, half *__par1, float *__par2){__cudaLaunchPrologue(3);__cudaSetupArgSimple(__par0, 0UL);__cudaSetupArgSimple(__par1, 8UL);__cudaSetupArgSimple(__par2, 16UL);__cudaLaunch(((char *)((void ( *)(half *, half *, float *))k1)));}
# 138 "ptxTest1.cu"
void k1( half *__cuda_0,half *__cuda_1,float *__cuda_2)
# 138 "ptxTest1.cu"
{__device_stub__Z2k1P6__halfS0_Pf( __cuda_0,__cuda_1,__cuda_2);
# 208 "ptxTest1.cu"
}
# 1 "ptxTest1.cudafe1.stub.c"
static void __nv_cudaEntityRegisterCallback( void **__T17) {  __nv_dummy_param_ref(__T17); __nv_save_fatbinhandle_for_managed_rt(__T17); __cudaRegisterEntry(__T17, ((void ( *)(half *, half *, float *))k1), _Z2k1P6__halfS0_Pf, (-1)); }
static void __sti____cudaRegisterAll(void) {  __cudaRegisterBinary(__nv_cudaEntityRegisterCallback);  }

#pragma GCC diagnostic pop
