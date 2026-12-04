// Native-QKV output commitment, format qkv-blake2s-tree-v1.
// Standard unkeyed BLAKE2s-256 compression: RFC 7693, sections 2 and 3.
// https://www.rfc-editor.org/rfc/rfc7693.html
//
// Reads the exact storage bytes of a contiguous native BF16 tensor without
// changing QKV. A commitment alone establishes neither correct inference nor
// fresh computational work; PoW consensus is outside this consumer's scope.
// The host must bind model/task/shape/dtype/nonce separately to the root digest.
//
// ABI (all counts/indices are unsigned, buffers must not overlap):
// qc_blake2s_leaves(input:uint8*, out:uint8*, nbytes:uint64, nleaves:uint32)
// qc_blake2s_parents(children:uint8*, out:uint8*, child_count:uint32,
//                    level:uint32, nbytes:uint64)
// Suggested launch: 128 threads, 1D grid, optionally capped; grid-stride loops.
// Each thread hashes one independent message. No atomics/barriers/host counters.
// Each output digest is exactly 32 bytes, in standard BLAKE2s byte order.
//
// Canonical leaf message, exactly 288 bytes:
// [0:8]    ASCII "QKV-LF1\0" (including the terminating zero)
// [8:16]   uint64 little-endian total input length in bytes
// [16:24]  uint64 little-endian leaf index
// [24:28]  uint32 little-endian actual input bytes in this leaf (0..256)
// [28:32]  uint32 little-endian 256
// [32:288] raw input bytes [256*i:min(256*(i+1),nbytes)], then zero padding
// nleaves must equal max(1,ceil(nbytes/256)); empty input has one zero-data leaf.
// Fixed tail padding is part of the message, unlike BLAKE2's compression padding.
//
// Canonical parent message, exactly 96 bytes:
// [0:8]    ASCII "QKV-PN1\0"
// [8:12]   uint32 little-endian level (first parent level is 1; leaves level 0)
// [12:16]  uint32 little-endian real child count (1 or 2)
// [16:24]  uint64 little-endian parent index at this level
// [24:32]  uint64 little-endian total input length in bytes
// [32:64]  child digest 2*i
// [64:96]  child digest 2*i+1, or 32 zero bytes when that child is absent
// Output count is ceil(child_count/2). Use distinct ping-pong level buffers.
// Stop when one digest remains; a single leaf is already the tree root.
// This binary tree uses sequential BLAKE2s hashes, rather than BLAKE2's optional
// tree-parameter mode.
//
// Invalid launch dimensions/counts leave output uninitialized. Host
// validation is mandatory, including output capacity, levels, input lifetime,
// contiguity and same-stream/event ordering after the native QKV producer.

typedef unsigned char qc_u8;
typedef unsigned int qc_u32;
typedef unsigned long long qc_u64;
static_assert(sizeof(qc_u8)==1 && sizeof(qc_u32)==4 && sizeof(qc_u64)==8,
              "qkv-blake2s-tree-v1 requires 8/32/64-bit unsigned types");

__device__ __forceinline__ qc_u32 qc_rotr(qc_u32 x,int n){
    return (x>>n)|(x<<(32-n));
}

__device__ __forceinline__ void qc_g(qc_u32& a,qc_u32& b,qc_u32& c,
                                    qc_u32& d,qc_u32 x,qc_u32 y){
    a=a+b+x;d=qc_rotr(d^a,16);
    c=c+d;b=qc_rotr(b^c,12);
    a=a+b+y;d=qc_rotr(d^a,8);
    c=c+d;b=qc_rotr(b^c,7);
}

__device__ __forceinline__ void qc_init(qc_u32* h){
    h[0]=0x6a09e667u^0x01010020u; // fanout=1, depth=1, keylen=0, outlen=32
    h[1]=0xbb67ae85u;h[2]=0x3c6ef372u;h[3]=0xa54ff53au;
    h[4]=0x510e527fu;h[5]=0x9b05688cu;h[6]=0x1f83d9abu;h[7]=0x5be0cd19u;
}

__device__ __forceinline__ void qc_compress(qc_u32* h,const qc_u32* msg,
                                           qc_u32 byte_count,bool last){
    qc_u32 v0=h[0],v1=h[1],v2=h[2],v3=h[3];
    qc_u32 v4=h[4],v5=h[5],v6=h[6],v7=h[7];
    qc_u32 v8=0x6a09e667u,v9=0xbb67ae85u,va=0x3c6ef372u,vb=0xa54ff53au;
    qc_u32 vc=0x510e527fu^byte_count,vd=0x9b05688cu;
    qc_u32 ve=0x1f83d9abu^(last?0xffffffffu:0u),vf=0x5be0cd19u;
    // Both message types are shorter than 2^32 bytes: counter high word is 0.
    // Explicit schedules keep the 160-byte sigma table out of per-thread local
    // storage and expose constant message indices to NVRTC register allocation.
#define QC_ROUND(s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15) \
    qc_g(v0,v4,v8,vc,msg[s0],msg[s1]); \
    qc_g(v1,v5,v9,vd,msg[s2],msg[s3]); \
    qc_g(v2,v6,va,ve,msg[s4],msg[s5]); \
    qc_g(v3,v7,vb,vf,msg[s6],msg[s7]); \
    qc_g(v0,v5,va,vf,msg[s8],msg[s9]); \
    qc_g(v1,v6,vb,vc,msg[s10],msg[s11]); \
    qc_g(v2,v7,v8,vd,msg[s12],msg[s13]); \
    qc_g(v3,v4,v9,ve,msg[s14],msg[s15]);
    QC_ROUND(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)
    QC_ROUND(14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3)
    QC_ROUND(11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4)
    QC_ROUND(7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8)
    QC_ROUND(9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13)
    QC_ROUND(2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9)
    QC_ROUND(12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11)
    QC_ROUND(13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10)
    QC_ROUND(6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5)
    QC_ROUND(10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0)
#undef QC_ROUND
    h[0]^=v0^v8;h[1]^=v1^v9;h[2]^=v2^va;h[3]^=v3^vb;
    h[4]^=v4^vc;h[5]^=v5^vd;h[6]^=v6^ve;h[7]^=v7^vf;
}

__device__ __forceinline__ qc_u32 qc_load32(const qc_u8* src){
    // Byte assembly supports unaligned buffers and specifies little-endian order.
    return (qc_u32)src[0]|((qc_u32)src[1]<<8)|
           ((qc_u32)src[2]<<16)|((qc_u32)src[3]<<24);
}

__device__ __forceinline__ void qc_store_digest(qc_u8* dst,const qc_u32* h){
    #pragma unroll
    for(int i=0;i<8;i++){
        const qc_u32 v=h[i];
        dst[4*i]=(qc_u8)v;dst[4*i+1]=(qc_u8)(v>>8);
        dst[4*i+2]=(qc_u8)(v>>16);dst[4*i+3]=(qc_u8)(v>>24);
    }
}

__device__ __forceinline__ qc_u32 qc_leaf_word(const qc_u8* input,qc_u64 nbytes,
                                             qc_u64 leaf,qc_u32 actual,int word){
    if(word==0)return 0x2d564b51u; // "QKV-"
    if(word==1)return 0x0031464cu; // "LF1\0"
    if(word==2)return (qc_u32)nbytes;
    if(word==3)return (qc_u32)(nbytes>>32);
    if(word==4)return (qc_u32)leaf;
    if(word==5)return (qc_u32)(leaf>>32);
    if(word==6)return actual;
    if(word==7)return 256u;
    const int offset=4*(word-8);
    if(offset>=256 || (qc_u32)offset>=actual)return 0u;
    const qc_u64 base=leaf*256ull+(qc_u64)offset;
    if((qc_u32)offset+4u<=actual)return qc_load32(input+base);
    qc_u32 value=0;
    #pragma unroll
    for(int b=0;b<4;b++){
        if((qc_u32)offset+(qc_u32)b<actual)
            value|=(qc_u32)input[base+(qc_u64)b]<<(8*b);
    }
    return value;
}

extern "C" __global__ void qc_blake2s_leaves(const qc_u8* input,qc_u8* output,
                                            qc_u64 nbytes,qc_u32 nleaves){
    const qc_u64 expected=nbytes?((nbytes>>8)+((nbytes&255ull)!=0ull)):1ull;
    if(blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1||
       (qc_u64)nleaves!=expected)return;
    const qc_u64 step=(qc_u64)blockDim.x*(qc_u64)gridDim.x;
    for(qc_u64 leaf=(qc_u64)blockIdx.x*blockDim.x+threadIdx.x;
        leaf<(qc_u64)nleaves;leaf+=step){
        const qc_u64 start=leaf*256ull;
        const qc_u64 remaining=nbytes-start;
        const qc_u32 actual=(qc_u32)(remaining<256ull?remaining:256ull);
        qc_u32 h[8],msg[16];qc_init(h);
        #pragma unroll 1
        for(int block=0;block<5;block++){
            #pragma unroll
            for(int j=0;j<16;j++)msg[j]=qc_leaf_word(input,nbytes,leaf,actual,block*16+j);
            qc_compress(h,msg,block==4?288u:(qc_u32)(64*(block+1)),block==4);
        }
        qc_store_digest(output+leaf*32ull,h);
    }
}

extern "C" __global__ void qc_blake2s_parents(const qc_u8* children,qc_u8* output,
                                             qc_u32 child_count,qc_u32 level,qc_u64 nbytes){
    if(blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1||
       child_count==0u||level==0u)return;
    const qc_u64 parents=((qc_u64)child_count+1ull)>>1;
    const qc_u64 step=(qc_u64)blockDim.x*(qc_u64)gridDim.x;
    for(qc_u64 parent=(qc_u64)blockIdx.x*blockDim.x+threadIdx.x;
        parent<parents;parent+=step){
        const qc_u64 left=parent*2ull;
        const qc_u32 real_children=left+1ull<(qc_u64)child_count?2u:1u;
        qc_u32 h[8],msg[16];qc_init(h);
        msg[0]=0x2d564b51u;msg[1]=0x00314e50u; // "QKV-PN1\0"
        msg[2]=level;msg[3]=real_children;
        msg[4]=(qc_u32)parent;msg[5]=(qc_u32)(parent>>32);
        msg[6]=(qc_u32)nbytes;msg[7]=(qc_u32)(nbytes>>32);
        #pragma unroll
        for(int j=0;j<8;j++)msg[8+j]=qc_load32(children+left*32ull+4ull*j);
        qc_compress(h,msg,64u,false);
        #pragma unroll
        for(int j=0;j<8;j++){
            msg[j]=real_children==2u?qc_load32(children+(left+1ull)*32ull+4ull*j):0u;
            msg[8+j]=0u;
        }
        qc_compress(h,msg,96u,true);
        qc_store_digest(output+parent*32ull,h);
    }
}
