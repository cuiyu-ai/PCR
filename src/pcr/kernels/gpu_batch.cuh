// Batched qkv-blake2s-tree-v1 launches.
// Requires gpu_commit.cu helpers in the same CUDA translation unit.
//
// Launch: grid=(x_blocks, jobs, 1), block=(x_threads, 1, 1).
// blockIdx.y selects the job; thread/grid x traverse independent leaves/parents
// with a grid-stride loop. Jobs in one launch have identical
// nbytes and current-level counts, but may have different input bytes/roots.
//
// Leaves: inputs is a device array of jobs uint64 CUDA input addresses; output
// job j begins at outputs+j*stride_bytes. stride_bytes >= 32*nleaves.
// Parents: job j begins at children+j*source_stride and output+j*target_stride;
// source_stride >= 32*child_count, target_stride >= 32*ceil(child_count/2).
// Strides are bytes, not elements, and need not equal the active level size.
//
// Hash messages are independent of job index, stride and batch metadata, so
// each digest equals the corresponding single-job digest.
// One leaf is already a root; the host need not launch a parent for that job.
// Unused stride padding is not read, hashed or initialized by these kernels.
//
// The host validates table/count/capacity, uint64 pointer/stride arithmetic,
// grid-y/device limits, contiguity, lifetimes and producer-stream ordering.
// Destination slices must be disjoint and must not overlap inputs or the
// address table. Read-only input tensors may share storage with one another.
// Invalid dimensions/counts/strides leave output uninitialized.
// This is an output commitment; it does not prove fresh computation.

#ifndef QKV_NATIVE_REUSE_GPU_BATCH_CUH
#define QKV_NATIVE_REUSE_GPU_BATCH_CUH

extern "C" __global__ void qc_blake2s_batch_leaves(
    const unsigned long long* inputs, unsigned char* outputs,
    unsigned long long nbytes, unsigned int nleaves,
    unsigned long long stride_bytes){
    const qc_u64 expected=nbytes?((nbytes>>8)+((nbytes&255ull)!=0ull)):1ull;
    if(blockDim.y!=1||blockDim.z!=1||gridDim.z!=1||
       (qc_u64)nleaves!=expected||stride_bytes<(qc_u64)nleaves*32ull)return;
    const qc_u64 job=(qc_u64)blockIdx.y;
    const qc_u8* input=reinterpret_cast<const qc_u8*>(inputs[job]);
    qc_u8* output=outputs+job*stride_bytes;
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

extern "C" __global__ void qc_blake2s_batch_parents(
    const unsigned char* children, unsigned char* output,
    unsigned int child_count, unsigned int level, unsigned long long nbytes,
    unsigned long long source_stride, unsigned long long target_stride){
    if(blockDim.y!=1||blockDim.z!=1||gridDim.z!=1||
       child_count==0u||level==0u)return;
    const qc_u64 parents=((qc_u64)child_count+1ull)>>1;
    if(source_stride<(qc_u64)child_count*32ull||target_stride<parents*32ull)return;
    const qc_u64 job=(qc_u64)blockIdx.y;
    children+=job*source_stride;
    output+=job*target_stride;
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

#endif // QKV_NATIVE_REUSE_GPU_BATCH_CUH
