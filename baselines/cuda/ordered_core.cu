// Ordered FP32 FMA projection kernels with explicit output rounding.
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

__device__ __forceinline__ uint32_t outbits(float x,int fmt){
    uint32_t b=__float_as_uint(x);
    if(fmt==0)return b;
    if(fmt==1)return (uint32_t)__half_as_ushort(__float2half_rn(x));
    if((b&0x7f800000u)==0x7f800000u){
        uint32_t h=b>>16;
        if(b&0x007fffffu)h|=0x0040u;
        return h;
    }
    return (b+0x7fffu+((b>>16)&1u))>>16;
}

__device__ __forceinline__ float decode(uint32_t b,int fmt){
    if(fmt==0)return __uint_as_float(b);
    if(fmt==1)return __half2float(__ushort_as_half((unsigned short)b));
    return __uint_as_float(b<<16);
}

__device__ __forceinline__ float dot32(const float* a,const float* b,int i,int j,int k,int n){
    float s=0.0f;
    #pragma unroll 1
    for(int l=0;l<k;l++)s=__fmaf_rn(a[i*k+l],b[l*n+j],s);
    return s;
}

extern "C" __global__ void gemm32(const float* a,const float* b,float* c,int m,int k,int n){
    int i=blockIdx.y*16+threadIdx.y,j=blockIdx.x*16+threadIdx.x;
    if(i<m&&j<n)c[i*n+j]=dot32(a,b,i,j,k,n);
}

template<int MODE> __device__ void opt_tiled_body(const float* a,const float* b,
    const float* clean,const float* bias,float* c,float* encoded,uint32_t* bits,
    const int* total_failed,int m,int k,int n,int fmt,int threshold){
    if(MODE==3&&total_failed[0]<threshold)return;
    __shared__ float ax[32][32];
    __shared__ float bw[32][64];
    int tid=threadIdx.y*32+threadIdx.x;
    int ib=blockIdx.y*32,jb=blockIdx.x*64;
    float acc[8][2];
    #pragma unroll
    for(int q=0;q<8;q++){acc[q][0]=0.f;acc[q][1]=0.f;}
    bool full=ib+31<m&&jb+63<n;
    for(int kb=0;kb<k;kb+=32){
        for(int z=tid;z<32*32;z+=128){
            int row=z/32,col=z%32;
            ax[row][col]=(ib+row<m&&kb+col<k)?a[(ib+row)*k+kb+col]:0.f;
        }
        for(int z=tid;z<32*64;z+=128){
            int row=z/64,col=z%64;
            bw[row][col]=(kb+row<k&&jb+col<n)?b[(kb+row)*n+jb+col]:0.f;
        }
        __syncthreads();
        int end=min(32,k-kb);
        if(full&&end==32){
            #pragma unroll 4
            for(int l=0;l<32;l++){
                float w0=bw[l][threadIdx.x],w1=bw[l][threadIdx.x+32];
                #pragma unroll
                for(int q=0;q<8;q++){
                    float xv=ax[threadIdx.y+4*q][l];
                    acc[q][0]=__fmaf_rn(xv,w0,acc[q][0]);
                    acc[q][1]=__fmaf_rn(xv,w1,acc[q][1]);
                }
            }
        }else{
            #pragma unroll 1
            for(int l=0;l<end;l++){
                float w0=bw[l][threadIdx.x],w1=bw[l][threadIdx.x+32];
                #pragma unroll
                for(int q=0;q<8;q++)if(ib+threadIdx.y+4*q<m){
                    float xv=ax[threadIdx.y+4*q][l];
                    if(jb+threadIdx.x<n)acc[q][0]=__fmaf_rn(xv,w0,acc[q][0]);
                    if(jb+threadIdx.x+32<n)acc[q][1]=__fmaf_rn(xv,w1,acc[q][1]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int q=0;q<8;q++){
        #pragma unroll
        for(int vcol=0;vcol<2;vcol++){
            int i=ib+threadIdx.y+4*q,j=jb+threadIdx.x+32*vcol;
            if(i<m&&j<n){
                int idx=i*n+j;
                if(MODE==0)c[idx]=acc[q][vcol];
                if(MODE==1){
                    c[idx]=acc[q][vcol];float v=__fadd_rn(clean[idx],acc[q][vcol]);
                    encoded[idx]=fmt?decode(outbits(v,fmt),fmt):v;
                }
                if(MODE==2||MODE==3)bits[idx]=outbits(__fadd_rn(acc[q][vcol],bias[j]),fmt);
            }
        }
    }
}

extern "C" __global__ void opt_gemm(const float* a,const float* b,float* c,int m,int k,int n){
    opt_tiled_body<0>(a,b,0,0,c,0,0,0,m,k,n,0,0);
}

extern "C" __global__ void opt_encode_flat(const float* a,const float* b,const float* clean,float* c,float* encoded,int m,int k,int n,int fmt){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<m*n){
        float z=dot32(a,b,idx/n,idx%n,k,n);c[idx]=z;
        float v=__fadd_rn(clean[idx],z);encoded[idx]=fmt?decode(outbits(v,fmt),fmt):v;
    }
}

extern "C" __global__ void opt_reference(const float* x,const float* w,const float* bias,uint32_t* out,int m,int k,int n,int fmt){
    opt_tiled_body<2>(x,w,0,bias,0,0,out,0,m,k,n,fmt,0);
}
