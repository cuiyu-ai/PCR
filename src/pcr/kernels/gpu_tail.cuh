// Requires gpu_commit.cu helpers in the same CUDA translation unit.
// Finishes a qkv-blake2s-tree-v1 reduction within one CTA, preserving the
// canonical parent messages. It does not prove fresh computation.
//
// ABI, all unsigned counts/levels and uint64 byte lengths/strides:
// qc_blake2s_tail(children:uint8*, root:uint8*, child_count:uint32,
//                 first_parent_level:uint32, nbytes:uint64)
// Launch exactly grid=(1,), block=(128,).
//
// qc_blake2s_batch_tail(children:uint8*, roots:uint8*, child_count:uint32,
//                       first_parent_level:uint32, nbytes:uint64,
//                       source_stride:uint64, target_stride:uint64)
// Launch grid=(number_of_jobs,), block=(128,). Strides are bytes.
// Job i reads children+i*source_stride and writes roots+i*target_stride.
// nbytes, child_count and level must be the same for every job.
//
// child_count is 2..256. first_parent_level is the next parent level to compute.
// Parent indices start at zero at each level. The helper finishes every remaining
// level and writes only the final 32-byte root.
// Each CTA uses 12288B of shared memory: 256-child ping + 128-parent pong.
// All threads take the same barriers, including threads without a parent job.
// Source/destination scratch slices must be disjoint, including across jobs.
// The host must validate pointer extents and offset/stride multiplication.
// Invalid launch/count/level/stride returns without initializing any output.

__device__ __forceinline__ bool qc_tail_valid(qc_u32 count,qc_u32 first_level){
    if(count<2u||count>256u||first_level==0u)return false;
    qc_u32 levels=0u;
    for(qc_u32 remaining=count;remaining>1u;remaining=(remaining+1u)>>1)++levels;
    return first_level<=0xffffffffu-(levels-1u);
}

__device__ __forceinline__ void qc_tail_parent(const qc_u32* source,qc_u32* target,
                                              qc_u32 parent,qc_u32 count,
                                              qc_u32 level,qc_u64 nbytes){
    const qc_u32 left=parent*2u;
    const qc_u32 real_children=left+1u<count?2u:1u;
    qc_u32 h[8],msg[16];qc_init(h);
    msg[0]=0x2d564b51u;msg[1]=0x00314e50u; // "QKV-PN1\0"
    msg[2]=level;msg[3]=real_children;
    msg[4]=parent;msg[5]=0u; // parent is at most 127 in this final reduction
    msg[6]=(qc_u32)nbytes;msg[7]=(qc_u32)(nbytes>>32);
    #pragma unroll
    for(int j=0;j<8;j++)msg[8+j]=source[left*8u+(qc_u32)j];
    qc_compress(h,msg,64u,false);
    #pragma unroll
    for(int j=0;j<8;j++){
        msg[j]=real_children==2u?source[(left+1u)*8u+(qc_u32)j]:0u;
        msg[8+j]=0u;
    }
    qc_compress(h,msg,96u,true);
    #pragma unroll
    for(int j=0;j<8;j++)target[parent*8u+(qc_u32)j]=h[j];
}

__device__ __forceinline__ void qc_tail_reduce(const qc_u8* children,qc_u8* root,
                                              qc_u32 child_count,qc_u32 first_parent_level,
                                              qc_u64 nbytes,qc_u32* ping,qc_u32* pong){
    const qc_u32 tid=(qc_u32)threadIdx.x;
    // Coalesced loads assemble the child-digest words in canonical byte order.
    for(qc_u32 word=tid;word<child_count*8u;word+=128u)
        ping[word]=qc_load32(children+(qc_u64)word*4ull);
    __syncthreads();
    qc_u32* source=ping;
    qc_u32* target=pong;
    qc_u32 count=child_count,level=first_parent_level;
    while(count>1u){
        const qc_u32 parents=(count+1u)>>1;
        // parents<=128, so there is exactly one owner for each output digest.
        // No early return: inactive threads participate in the same barrier.
        if(tid<parents)qc_tail_parent(source,target,tid,count,level,nbytes);
        __syncthreads();
        qc_u32* old_source=source;source=target;target=old_source;
        count=parents;
        if(count>1u)++level;
    }
    if(tid==0u)qc_store_digest(root,source);
}

extern "C" __global__ void qc_blake2s_tail(const qc_u8* children,qc_u8* root,
                                          qc_u32 child_count,qc_u32 first_parent_level,
                                          qc_u64 nbytes){
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||
       gridDim.x!=1u||gridDim.y!=1u||gridDim.z!=1u||
       !qc_tail_valid(child_count,first_parent_level))return;
    __shared__ qc_u32 ping[256*8];
    __shared__ qc_u32 pong[128*8];
    qc_tail_reduce(children,root,child_count,first_parent_level,nbytes,ping,pong);
}

extern "C" __global__ void qc_blake2s_batch_tail(const qc_u8* children,qc_u8* roots,
                                                qc_u32 child_count,qc_u32 first_parent_level,
                                                qc_u64 nbytes,qc_u64 source_stride,
                                                qc_u64 target_stride){
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||
       gridDim.y!=1u||gridDim.z!=1u||!qc_tail_valid(child_count,first_parent_level)||
       source_stride<(qc_u64)child_count*32ull||target_stride<32ull)return;
    __shared__ qc_u32 ping[256*8];
    __shared__ qc_u32 pong[128*8];
    const qc_u64 job=(qc_u64)blockIdx.x;
    qc_tail_reduce(children+job*source_stride,roots+job*target_stride,
                   child_count,first_parent_level,nbytes,ping,pong);
}
