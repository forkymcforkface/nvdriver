/* Extended Tesla P4 (SM61) & Volta+ CUDA Workload Parity Suite.
 *
 * Expands coverage beyond cuda_parity_suite & cuda_llm_engine_parity across:
 *   1. Broad cuBLAS (multi-stream, OP_T + beta, DGEMM, SGEMV/AXPY/DOT, INT8 GemmEx)
 *   2. cuBLASLt (heuristic selection, workspace allocation, TRANSB, strided batch, BIAS epilogue)
 *   3. Broad cuFFT (custom stream, PlanMany batched C2C, 3D C2C, R2C/C2R, Z2Z)
 *   4. Broad cuRAND (custom stream, Philox/XORWOW/MRG32k3a, uniform/normal/lognormal/double)
 *   5. Multi-stream diamond DAG, Graph with live kernel-param update, and fork/join Stream Capture
 *   6. Multi-chunk VMM remap & access flags, custom cuMemPool, and VMM POSIX FD SCM_RIGHTS IPC
 *   7. Multi-allocation chained cross-process CUDA IPC + 4-thread pthread primary-context stress
 *   8. High-watermark VRAM allocation + kernel/DMA tail verification across free VRAM
 *   9. UVM managed 16 MiB prefetch/advise CPU<->GPU coherency ping-pong
 *  10. Host-registered zero-copy DMA (`cuMemHostRegister_v2` DEVICEMAP)
 *  11. Nested child graph (`cuGraphAddChildGraphNode`) + dual-process concurrent CUDA compute
 *
 * Build:
 *   cc -O2 -Wall -Wextra -Werror -pthread tools/cuda_p4_extended_parity.c -ldl -o cuda_p4_extended_parity
 * Run:
 *   ./cuda_p4_extended_parity <pci_bdf|dev:N>
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUgraph;
typedef void *CUgraphNode;
typedef void *CUgraphExec;
typedef void *CUmemoryPool;
typedef uint64_t CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;

enum {
    CU_STREAM_NON_BLOCKING = 0x1,
    CU_EVENT_DISABLE_TIMING = 0x2,
    CU_EVENT_INTERPROCESS = 0x4,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115,
    CU_MEM_ALLOCATION_TYPE_PINNED = 1,
    CU_MEM_LOCATION_TYPE_DEVICE = 1,
    CU_MEM_HANDLE_TYPE_NONE = 0,
    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READ = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
    CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 4,
    CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1,
    CU_DEVICE_CPU = -1,
    CU_MEM_ATTACH_GLOBAL = 0x1,
    CU_MEMHOSTREGISTER_DEVICEMAP = 0x2,
    CU_MEM_ADVISE_SET_PREFERRED_LOCATION = 3,
    CU_MEM_ADVISE_SET_ACCESSED_BY = 5,
    CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION = 4,
};

enum {
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_8I = 3,
    CUDA_R_32I = 10,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32I = 72,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6,
    CUBLASLT_MATMUL_DESC_TRANSB = 4,
    CUBLASLT_MATMUL_DESC_EPILOGUE = 7,
    CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8,
    CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 10,
    CUBLASLT_EPILOGUE_BIAS = 4,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
    CUFFT_C2C = 0x29,
    CUFFT_R2C = 0x2a,
    CUFFT_C2R = 0x2c,
    CUFFT_Z2Z = 0x69,
    CUFFT_FORWARD = -1,
    CUFFT_INVERSE = 1,
    CURAND_RNG_PSEUDO_XORWOW = 101,
    CURAND_RNG_PSEUDO_MRG32K3A = 121,
    CURAND_RNG_PSEUDO_PHILOX4_32_10 = 161,
};

typedef struct {
    int type;
    int id;
} CUmemLocation_local;

typedef struct {
    int type;
    int requestedHandleTypes;
    CUmemLocation_local location;
    void *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} CUmemAllocationProp_local;

typedef struct {
    CUmemLocation_local location;
    int flags;
} CUmemAccessDesc_local;

typedef struct {
    int allocType;
    int handleTypes;
    CUmemLocation_local location;
    void *win32SecurityAttributes;
    unsigned char reserved[64];
} CUmemPoolProps_local;

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
} CUDA_KERNEL_NODE_PARAMS_local;

typedef struct {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    void *reserved0;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    void *reserved1;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
} CUDA_MEMCPY3D_local;

typedef struct {
    CUdeviceptr dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
} CUDA_MEMSET_NODE_PARAMS_local;

typedef struct { uint64_t data[8]; } cublasLtMatrixLayoutOpaque_t;
typedef cublasLtMatrixLayoutOpaque_t *cublasLtMatrixLayout_t;
typedef struct { uint64_t data[8]; } cublasLtMatmulAlgo_t;
typedef struct { uint64_t data[32]; } cublasLtMatmulDescOpaque_t;
typedef cublasLtMatmulDescOpaque_t *cublasLtMatmulDesc_t;
typedef struct { uint64_t data[8]; } cublasLtMatmulPreferenceOpaque_t;
typedef cublasLtMatmulPreferenceOpaque_t *cublasLtMatmulPreference_t;

typedef struct {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    int state;
    float wavesCount;
    int reserved[4];
} cublasLtMatmulHeuristicResult_t;

typedef struct { unsigned char reserved[64]; } CUipcHandle_local;

/* Portable SM50+ PTX kernels written at .target sm_70 and lowered to active sm_XY. */
static const char PTX_SOURCE[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry fill_seq(\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 count,\n"
    "    .param .u32 seed\n"
    ") {\n"
    "    .reg .u32 %r<8>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .pred %p<2>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE_FILL;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    ld.param.u32 %r6, [seed];\n"
    "    mul.lo.u32 %r7, %r4, 2654435761;\n"
    "    xor.b32 %r7, %r7, %r6;\n"
    "    mul.wide.u32 %rd2, %r4, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    st.global.u32 [%rd3], %r7;\n"
    "DONE_FILL:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry xform_u32(\n"
    "    .param .u64 in_ptr,\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 count,\n"
    "    .param .u32 xor_mask,\n"
    "    .param .u32 add_val\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .pred %p<2>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE_XFORM;\n"
    "    ld.param.u64 %rd1, [in_ptr];\n"
    "    ld.param.u64 %rd2, [out_ptr];\n"
    "    ld.param.u32 %r6, [xor_mask];\n"
    "    ld.param.u32 %r7, [add_val];\n"
    "    mul.wide.u32 %rd3, %r4, 4;\n"
    "    add.u64 %rd4, %rd1, %rd3;\n"
    "    add.u64 %rd5, %rd2, %rd3;\n"
    "    ld.global.u32 %r8, [%rd4];\n"
    "    xor.b32 %r9, %r8, %r6;\n"
    "    add.u32 %r9, %r9, %r7;\n"
    "    st.global.u32 [%rd5], %r9;\n"
    "DONE_XFORM:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry merge_two(\n"
    "    .param .u64 a_ptr,\n"
    "    .param .u64 b_ptr,\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 count,\n"
    "    .param .u32 bias\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<7>;\n"
    "    .reg .pred %p<2>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE_MERGE;\n"
    "    ld.param.u64 %rd1, [a_ptr];\n"
    "    ld.param.u64 %rd2, [b_ptr];\n"
    "    ld.param.u64 %rd3, [out_ptr];\n"
    "    ld.param.u32 %r6, [bias];\n"
    "    mul.wide.u32 %rd4, %r4, 4;\n"
    "    add.u64 %rd5, %rd1, %rd4;\n"
    "    ld.global.u32 %r7, [%rd5];\n"
    "    add.u64 %rd5, %rd2, %rd4;\n"
    "    ld.global.u32 %r8, [%rd5];\n"
    "    add.u32 %r9, %r7, %r8;\n"
    "    xor.b32 %r9, %r9, %r6;\n"
    "    add.u64 %rd6, %rd3, %rd4;\n"
    "    st.global.u32 [%rd6], %r9;\n"
    "DONE_MERGE:\n"
    "    ret;\n"
    "}\n";

static uint64_t fnv1a_64(const void *data, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_f32(const float *buf, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &buf[i], 4);
        h ^= (uint64_t)bits;
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_f64(const double *buf, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; i++) {
        uint64_t bits = 0;
        memcpy(&bits, &buf[i], 8);
        h ^= bits;
        h *= 1099511628211ULL;
    }
    return h;
}

static void *must_sym(void *lib, const char *name) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
        exit(2);
    }
    return sym;
}

static void *must_malloc(size_t n) {
    void *p = malloc(n);
    if (!p) {
        fprintf(stderr, "malloc(%zu) failed\n", n);
        exit(2);
    }
    return p;
}

static void *must_calloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p) {
        fprintf(stderr, "calloc(%zu, %zu) failed\n", n, sz);
        exit(2);
    }
    return p;
}

static void fail_call(const char *call_str, int st) {
    fprintf(stderr, "FAIL %s: status=%d\n", call_str, st);
    printf("{\"passed\":false,\"failed_call\":\"%s\",\"status\":%d}\n", call_str, st);
    exit(1);
}

#define CHECK(expr)                                                            \
    do {                                                                       \
        int _st = (expr);                                                      \
        if (_st != 0) fail_call(#expr, _st);                                   \
    } while (0)

static char *lower_ptx_target(const char *src, int cc_major, int cc_minor) {
    size_t len = strlen(src);
    char *buf = (char *)must_malloc(len + 1);
    memcpy(buf, src, len + 1);
    if (cc_major >= 5 && cc_major < 7 && cc_minor >= 0 && cc_minor < 10) {
        static const char needle[] = ".target sm_70\n";
        char *hit = strstr(buf, needle);
        if (hit) {
            char repl[32];
            int n = snprintf(repl, sizeof(repl), ".target sm_%d%d\n", cc_major, cc_minor);
            if (n == (int)(sizeof(needle) - 1)) memcpy(hit, repl, (size_t)n);
        }
    }
    return buf;
}

/* Send an open FD + fixed-size metadata payload over a Unix socket using SCM_RIGHTS. */
static int send_fd_and_bytes(int sock, int fd, const void *buf, size_t len) {
    struct msghdr msg;
    struct iovec iov;
    char cbuf[CMSG_SPACE(sizeof(int))];
    memset(&msg, 0, sizeof(msg));
    memset(cbuf, 0, sizeof(cbuf));
    iov.iov_base = (void *)buf;
    iov.iov_len = len;
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &fd, sizeof(int));
    ssize_t sent = sendmsg(sock, &msg, 0);
    return (sent == (ssize_t)len) ? 0 : -1;
}

static int recv_fd_and_bytes(int sock, int *fd_out, void *buf, size_t len) {
    struct msghdr msg;
    struct iovec iov;
    char cbuf[CMSG_SPACE(sizeof(int))];
    memset(&msg, 0, sizeof(msg));
    memset(cbuf, 0, sizeof(cbuf));
    iov.iov_base = buf;
    iov.iov_len = len;
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    ssize_t recvd = recvmsg(sock, &msg, 0);
    if (recvd != (ssize_t)len) return -1;
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    if (!cm || cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS ||
        cm->cmsg_len != CMSG_LEN(sizeof(int))) {
        return -1;
    }
    memcpy(fd_out, CMSG_DATA(cm), sizeof(int));
    return 0;
}

typedef struct {
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetByPCIBusId)(CUdevice *, const char *);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int, unsigned int,
                               CUstream, void **, void **);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemPrefetchAsync)(CUdeviceptr, size_t, CUdevice, CUstream);
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice);
    CUresult (*cuMemRangeGetAttribute)(void *, size_t, int, CUdeviceptr, size_t);
    CUresult (*cuMemHostRegister)(void *, size_t, unsigned int);
    CUresult (*cuMemHostUnregister)(void *);
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned int);
    CUresult (*cuMemAllocHost)(void **, size_t);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
    CUresult (*cuGraphCreate)(CUgraph *, unsigned int);
    CUresult (*cuGraphAddKernelNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_KERNEL_NODE_PARAMS_local *);
    CUresult (*cuGraphAddMemcpyNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_MEMCPY3D_local *, CUcontext);
    CUresult (*cuGraphAddMemsetNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_MEMSET_NODE_PARAMS_local *, CUcontext);
    CUresult (*cuGraphAddChildGraphNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, CUgraph);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphExecKernelNodeSetParams)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_local *);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuMemGetAllocationGranularity)(size_t *, const CUmemAllocationProp_local *, int);
    CUresult (*cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t);
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp_local *, unsigned long long);
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle);
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t);
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc_local *, size_t);
    CUresult (*cuMemGetAccess)(unsigned long long *, const CUmemLocation_local *, CUdeviceptr);
    CUresult (*cuMemExportToShareableHandle)(void *, CUmemGenericAllocationHandle, int, unsigned long long);
    CUresult (*cuMemImportFromShareableHandle)(CUmemGenericAllocationHandle *, void *, int);
    CUresult (*cuMemPoolCreate)(CUmemoryPool *, const CUmemPoolProps_local *);
    CUresult (*cuMemPoolDestroy)(CUmemoryPool);
    CUresult (*cuMemPoolSetAttribute)(CUmemoryPool, int, void *);
    CUresult (*cuMemAllocFromPoolAsync)(CUdeviceptr *, size_t, CUmemoryPool, CUstream);
    CUresult (*cuMemFreeAsync)(CUdeviceptr, CUstream);
    CUresult (*cuIpcGetMemHandle)(CUipcHandle_local *, CUdeviceptr);
    CUresult (*cuIpcOpenMemHandle)(CUdeviceptr *, CUipcHandle_local, unsigned int);
    CUresult (*cuIpcCloseMemHandle)(CUdeviceptr);
    CUresult (*cuIpcGetEventHandle)(CUipcHandle_local *, CUevent);
    CUresult (*cuIpcOpenEventHandle)(CUevent *, CUipcHandle_local);
} CudaApi;

static void load_cuda_api(void *lib, CudaApi *api) {
    api->cuInit = must_sym(lib, "cuInit");
    api->cuDeviceGet = must_sym(lib, "cuDeviceGet");
    api->cuDeviceGetByPCIBusId = must_sym(lib, "cuDeviceGetByPCIBusId");
    api->cuDeviceGetAttribute = must_sym(lib, "cuDeviceGetAttribute");
    api->cuDevicePrimaryCtxRetain = must_sym(lib, "cuDevicePrimaryCtxRetain");
    api->cuDevicePrimaryCtxRelease = must_sym(lib, "cuDevicePrimaryCtxRelease_v2");
    api->cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    api->cuCtxDestroy = must_sym(lib, "cuCtxDestroy_v2");
    api->cuCtxSetCurrent = must_sym(lib, "cuCtxSetCurrent");
    api->cuCtxSynchronize = must_sym(lib, "cuCtxSynchronize");
    api->cuModuleLoadData = must_sym(lib, "cuModuleLoadData");
    api->cuModuleGetFunction = must_sym(lib, "cuModuleGetFunction");
    api->cuModuleUnload = must_sym(lib, "cuModuleUnload");
    api->cuLaunchKernel = must_sym(lib, "cuLaunchKernel");
    api->cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    api->cuMemFree = must_sym(lib, "cuMemFree_v2");
    api->cuMemAllocManaged = must_sym(lib, "cuMemAllocManaged");
    api->cuMemGetInfo = must_sym(lib, "cuMemGetInfo_v2");
    api->cuMemPrefetchAsync = must_sym(lib, "cuMemPrefetchAsync");
    api->cuMemAdvise = must_sym(lib, "cuMemAdvise");
    api->cuMemRangeGetAttribute = must_sym(lib, "cuMemRangeGetAttribute");
    api->cuMemHostRegister = must_sym(lib, "cuMemHostRegister_v2");
    api->cuMemHostUnregister = must_sym(lib, "cuMemHostUnregister");
    api->cuMemHostGetDevicePointer = must_sym(lib, "cuMemHostGetDevicePointer_v2");
    api->cuMemAllocHost = must_sym(lib, "cuMemAllocHost_v2");
    api->cuMemFreeHost = must_sym(lib, "cuMemFreeHost");
    api->cuMemsetD32 = must_sym(lib, "cuMemsetD32_v2");
    api->cuMemcpyHtoD = must_sym(lib, "cuMemcpyHtoD_v2");
    api->cuMemcpyHtoDAsync = must_sym(lib, "cuMemcpyHtoDAsync_v2");
    api->cuMemcpyDtoH = must_sym(lib, "cuMemcpyDtoH_v2");
    api->cuMemcpyDtoHAsync = must_sym(lib, "cuMemcpyDtoHAsync_v2");
    api->cuStreamCreate = must_sym(lib, "cuStreamCreate");
    api->cuStreamDestroy = must_sym(lib, "cuStreamDestroy_v2");
    api->cuStreamSynchronize = must_sym(lib, "cuStreamSynchronize");
    api->cuStreamWaitEvent = must_sym(lib, "cuStreamWaitEvent");
    api->cuStreamBeginCapture = must_sym(lib, "cuStreamBeginCapture_v2");
    api->cuStreamEndCapture = must_sym(lib, "cuStreamEndCapture");
    api->cuEventCreate = must_sym(lib, "cuEventCreate");
    api->cuEventDestroy = must_sym(lib, "cuEventDestroy_v2");
    api->cuEventRecord = must_sym(lib, "cuEventRecord");
    api->cuEventSynchronize = must_sym(lib, "cuEventSynchronize");
    api->cuEventQuery = must_sym(lib, "cuEventQuery");
    api->cuEventElapsedTime = must_sym(lib, "cuEventElapsedTime");
    api->cuGraphCreate = must_sym(lib, "cuGraphCreate");
    api->cuGraphAddKernelNode = must_sym(lib, "cuGraphAddKernelNode");
    api->cuGraphAddMemcpyNode = must_sym(lib, "cuGraphAddMemcpyNode");
    api->cuGraphAddMemsetNode = must_sym(lib, "cuGraphAddMemsetNode");
    api->cuGraphAddChildGraphNode = must_sym(lib, "cuGraphAddChildGraphNode");
    api->cuGraphInstantiateWithFlags = must_sym(lib, "cuGraphInstantiateWithFlags");
    api->cuGraphExecKernelNodeSetParams = must_sym(lib, "cuGraphExecKernelNodeSetParams");
    api->cuGraphLaunch = must_sym(lib, "cuGraphLaunch");
    api->cuGraphExecDestroy = must_sym(lib, "cuGraphExecDestroy");
    api->cuGraphDestroy = must_sym(lib, "cuGraphDestroy");
    api->cuMemGetAllocationGranularity = must_sym(lib, "cuMemGetAllocationGranularity");
    api->cuMemAddressReserve = must_sym(lib, "cuMemAddressReserve");
    api->cuMemAddressFree = must_sym(lib, "cuMemAddressFree");
    api->cuMemCreate = must_sym(lib, "cuMemCreate");
    api->cuMemRelease = must_sym(lib, "cuMemRelease");
    api->cuMemMap = must_sym(lib, "cuMemMap");
    api->cuMemUnmap = must_sym(lib, "cuMemUnmap");
    api->cuMemSetAccess = must_sym(lib, "cuMemSetAccess");
    api->cuMemGetAccess = must_sym(lib, "cuMemGetAccess");
    api->cuMemExportToShareableHandle = must_sym(lib, "cuMemExportToShareableHandle");
    api->cuMemImportFromShareableHandle = must_sym(lib, "cuMemImportFromShareableHandle");
    api->cuMemPoolCreate = must_sym(lib, "cuMemPoolCreate");
    api->cuMemPoolDestroy = must_sym(lib, "cuMemPoolDestroy");
    api->cuMemPoolSetAttribute = must_sym(lib, "cuMemPoolSetAttribute");
    api->cuMemAllocFromPoolAsync = must_sym(lib, "cuMemAllocFromPoolAsync");
    api->cuMemFreeAsync = must_sym(lib, "cuMemFreeAsync");
    api->cuIpcGetMemHandle = must_sym(lib, "cuIpcGetMemHandle");
    api->cuIpcOpenMemHandle = must_sym(lib, "cuIpcOpenMemHandle_v2");
    api->cuIpcCloseMemHandle = must_sym(lib, "cuIpcCloseMemHandle");
    api->cuIpcGetEventHandle = must_sym(lib, "cuIpcGetEventHandle");
    api->cuIpcOpenEventHandle = must_sym(lib, "cuIpcOpenEventHandle");
}

static CUresult select_device(const CudaApi *api, CUdevice *out, const char *selector) {
    if (strncmp(selector, "dev:", 4) == 0) {
        char *end = NULL;
        long ord = strtol(selector + 4, &end, 10);
        if (!end || end == selector + 4 || *end != '\0' || ord < 0 || ord > 1024) return 101;
        return api->cuDeviceGet(out, (int)ord);
    }
    return api->cuDeviceGetByPCIBusId(out, selector);
}

/* Pre-fork cross-process VMM FD + multi-allocation chained IPC children before primary GPU init. */
typedef struct {
    CUipcHandle_local mem_a;
    CUipcHandle_local mem_b;
    CUipcHandle_local ev_ready;
    CUipcHandle_local ev_done;
    uint32_t count;
} ChainedIpcPayload;

typedef struct {
    size_t chunk_size;
    uint32_t count;
} VmmFdPayload;

static int run_vmm_fd_child(int sock, const char *selector, CudaApi *api) {
    VmmFdPayload msg;
    int fd = -1;
    if (recv_fd_and_bytes(sock, &fd, &msg, sizeof(msg)) != 0 || fd < 0) return 10;

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    if (api->cuInit(0) != 0 || select_device(api, &dev, selector) != 0 ||
        api->cuCtxCreate(&ctx, 0, dev) != 0) {
        close(fd);
        return 11;
    }
    int maj = 0, min = 0;
    api->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    api->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    char *ptx = lower_ptx_target(PTX_SOURCE, maj, min);

    CUmodule mod = NULL;
    CUfunction fn_xform = NULL;
    CUmemGenericAllocationHandle h_imp = 0;
    CUdeviceptr va = 0;
    int rc = 12;
    if (api->cuModuleLoadData(&mod, ptx) == 0 &&
        api->cuModuleGetFunction(&fn_xform, mod, "xform_u32") == 0 &&
        api->cuMemImportFromShareableHandle(&h_imp, (void *)(uintptr_t)fd,
                                            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == 0 &&
        api->cuMemAddressReserve(&va, msg.chunk_size, 0, 0, 0) == 0 &&
        api->cuMemMap(va, msg.chunk_size, 0, h_imp, 0) == 0) {
        CUmemAccessDesc_local acc = {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (api->cuMemSetAccess(va, msg.chunk_size, &acc, 1) == 0) {
            uint32_t xor_m = 0x5A3C9617u, add_v = 0x13572468u;
            unsigned int block = 256u;
            unsigned int grid = (msg.count + block - 1u) / block;
            void *args[] = {&va, &va, &msg.count, &xor_m, &add_v};
            if (api->cuLaunchKernel(fn_xform, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL) == 0 &&
                api->cuCtxSynchronize() == 0) {
                rc = 0;
            }
        }
        api->cuMemUnmap(va, msg.chunk_size);
    }
    if (va) api->cuMemAddressFree(va, msg.chunk_size);
    if (h_imp) api->cuMemRelease(h_imp);
    if (mod) api->cuModuleUnload(mod);
    free(ptx);
    api->cuCtxDestroy(ctx);
    close(fd);
    return rc;
}

static int run_chained_ipc_child(int p2c_fd, int c2p_fd, const char *selector, CudaApi *api) {
    ChainedIpcPayload p;
    if (read(p2c_fd, &p, sizeof(p)) != (ssize_t)sizeof(p)) return 20;

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    if (api->cuInit(0) != 0 || select_device(api, &dev, selector) != 0 ||
        api->cuCtxCreate(&ctx, 0, dev) != 0) {
        return 21;
    }
    int maj = 0, min = 0;
    api->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    api->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    char *ptx = lower_ptx_target(PTX_SOURCE, maj, min);

    CUdeviceptr pa = 0, pb = 0;
    CUevent ev_ready = NULL, ev_done = NULL;
    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction fn_xform = NULL;
    int rc = 22;

    if (api->cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == 0 &&
        api->cuIpcOpenEventHandle(&ev_ready, p.ev_ready) == 0 &&
        api->cuIpcOpenEventHandle(&ev_done, p.ev_done) == 0 &&
        api->cuIpcOpenMemHandle(&pa, p.mem_a, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) == 0 &&
        api->cuIpcOpenMemHandle(&pb, p.mem_b, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) == 0 &&
        api->cuModuleLoadData(&mod, ptx) == 0 &&
        api->cuModuleGetFunction(&fn_xform, mod, "xform_u32") == 0 &&
        api->cuStreamWaitEvent(stream, ev_ready, 0) == 0) {
        uint32_t xor_m = 0xDEADCAFEu, add_v = 0x00F00D11u;
        unsigned int block = 256u;
        unsigned int grid = (p.count + block - 1u) / block;
        void *args[] = {&pa, &pb, &p.count, &xor_m, &add_v};
        if (api->cuLaunchKernel(fn_xform, grid, 1, 1, block, 1, 1, 0, stream, args, NULL) == 0 &&
            api->cuEventRecord(ev_done, stream) == 0 &&
            api->cuStreamSynchronize(stream) == 0) {
            rc = 0;
        }
    }
    uint8_t status = (uint8_t)rc;
    if (write(c2p_fd, &status, 1) != 1) rc = 23;
    if (mod) api->cuModuleUnload(mod);
    if (pb) api->cuIpcCloseMemHandle(pb);
    if (pa) api->cuIpcCloseMemHandle(pa);
    if (ev_done) api->cuEventDestroy(ev_done);
    if (ev_ready) api->cuEventDestroy(ev_ready);
    if (stream) api->cuStreamDestroy(stream);
    free(ptx);
    api->cuCtxDestroy(ctx);
    return rc;
}

typedef struct {
    int ok;
    uint64_t digest;
} MpConcResult;

static int run_mp_concurrent_child(int p2c_fd, int c2p_fd, const char *selector, CudaApi *api) {
    uint8_t go = 0;
    if (read(p2c_fd, &go, 1) != 1 || go != 1) return 30;

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    if (api->cuInit(0) != 0 || select_device(api, &dev, selector) != 0 ||
        api->cuCtxCreate(&ctx, 0, dev) != 0) {
        return 31;
    }
    int maj = 0, min = 0;
    api->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    api->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    char *ptx = lower_ptx_target(PTX_SOURCE, maj, min);

    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction fn_fill = NULL, fn_xform = NULL;
    CUdeviceptr d_buf = 0, d_uvm = 0;
    const uint32_t cnt = 1u << 18; /* 1 MiB */
    const size_t bytes = (size_t)cnt * sizeof(uint32_t);
    uint32_t *h_out = must_malloc(bytes);
    MpConcResult res = {0, 0};

    if (api->cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == 0 &&
        api->cuModuleLoadData(&mod, ptx) == 0 &&
        api->cuModuleGetFunction(&fn_fill, mod, "fill_seq") == 0 &&
        api->cuModuleGetFunction(&fn_xform, mod, "xform_u32") == 0 &&
        api->cuMemAlloc(&d_buf, bytes) == 0 &&
        api->cuMemAllocManaged(&d_uvm, bytes, CU_MEM_ATTACH_GLOBAL) == 0) {
        uint64_t acc = 14695981039346656037ULL;
        int all_ok = 1;
        for (uint32_t iter = 0; iter < 4 && all_ok; iter++) {
            uint32_t seed = 0x51500000u + iter;
            uint32_t xor_m = 0x13579BDFu ^ iter, add_v = 77u + iter;
            void *p1[] = {&d_buf, (void *)&cnt, &seed};
            void *p2[] = {&d_buf, &d_uvm, (void *)&cnt, &xor_m, &add_v};
            if (api->cuLaunchKernel(fn_fill, cnt / 256u, 1, 1, 256, 1, 1, 0, stream, p1, NULL) != 0 ||
                api->cuLaunchKernel(fn_xform, cnt / 256u, 1, 1, 256, 1, 1, 0, stream, p2, NULL) != 0 ||
                api->cuMemcpyDtoHAsync(h_out, d_uvm, bytes, stream) != 0 ||
                api->cuStreamSynchronize(stream) != 0) {
                all_ok = 0;
                break;
            }
            for (uint32_t i = 0; i < cnt; i++) {
                uint32_t exp = (((i * 2654435761u) ^ seed) ^ xor_m) + add_v;
                if (h_out[i] != exp) {
                    all_ok = 0;
                    break;
                }
            }
            acc ^= fnv1a_64(h_out, bytes);
            acc *= 1099511628211ULL;
        }
        res.ok = all_ok;
        res.digest = acc;
    }

    if (write(c2p_fd, &res, sizeof(res)) != (ssize_t)sizeof(res)) res.ok = 0;
    free(h_out);
    if (d_uvm) api->cuMemFree(d_uvm);
    if (d_buf) api->cuMemFree(d_buf);
    if (mod) api->cuModuleUnload(mod);
    if (stream) api->cuStreamDestroy(stream);
    free(ptx);
    api->cuCtxDestroy(ctx);
    return res.ok ? 0 : 32;
}

typedef struct {
    const CudaApi *api;
    CUdevice dev;
    CUfunction fn_fill;
    int tid;
    int ok;
    uint64_t digest;
} MtWorkerArgs;

static void *mt_worker(void *raw) {
    MtWorkerArgs *w = (MtWorkerArgs *)raw;
    const CudaApi *api = w->api;
    CUcontext pctx = NULL;
    if (api->cuDevicePrimaryCtxRetain(&pctx, w->dev) != 0 || api->cuCtxSetCurrent(pctx) != 0) {
        return NULL;
    }
    CUstream stream = NULL;
    CUevent ev = NULL;
    if (api->cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != 0 ||
        api->cuEventCreate(&ev, 0) != 0) {
        if (stream) api->cuStreamDestroy(stream);
        api->cuDevicePrimaryCtxRelease(w->dev);
        return NULL;
    }
    const uint32_t count = 4096;
    const size_t bytes = (size_t)count * sizeof(uint32_t);
    uint32_t *h_pin = NULL;
    if (api->cuMemAllocHost((void **)&h_pin, bytes) != 0) {
        api->cuEventDestroy(ev);
        api->cuStreamDestroy(stream);
        api->cuDevicePrimaryCtxRelease(w->dev);
        return NULL;
    }
    uint64_t acc = 14695981039346656037ULL ^ (uint64_t)w->tid;
    int all_ok = 1;
    for (int iter = 0; iter < 8; iter++) {
        CUdeviceptr d_buf = 0;
        if (api->cuMemAlloc(&d_buf, bytes) != 0) {
            all_ok = 0;
            break;
        }
        uint32_t seed = 0x10000000u + (uint32_t)(w->tid * 256 + iter);
        void *args[] = {&d_buf, (void *)&count, &seed};
        if (api->cuLaunchKernel(w->fn_fill, 16, 1, 1, 256, 1, 1, 0, stream, args, NULL) != 0 ||
            api->cuMemcpyDtoHAsync(h_pin, d_buf, bytes, stream) != 0 ||
            api->cuEventRecord(ev, stream) != 0 ||
            api->cuEventSynchronize(ev) != 0) {
            all_ok = 0;
            api->cuMemFree(d_buf);
            break;
        }
        api->cuMemFree(d_buf);
        for (uint32_t i = 0; i < count; i++) {
            uint32_t expected = (i * 2654435761u) ^ seed;
            if (h_pin[i] != expected) {
                all_ok = 0;
                break;
            }
        }
        acc ^= fnv1a_64(h_pin, bytes);
        acc *= 1099511628211ULL;
    }
    api->cuMemFreeHost(h_pin);
    api->cuEventDestroy(ev);
    api->cuStreamDestroy(stream);
    api->cuDevicePrimaryCtxRelease(w->dev);
    w->ok = all_ok;
    w->digest = acc;
    return NULL;
}

static void *dlopen_any(const char *const *names, size_t n) {
    for (size_t i = 0; i < n; i++) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

static int run_cublas_broad(const CudaApi *api, CUcontext ctx, CUstream s1, CUstream s2,
                            int *ok_out, uint64_t *trans_dig, uint64_t *dgemm_dig,
                            uint64_t *blas12_dig, uint64_t *int8_dig, int *int8_skipped) {
    const char *names[] = {"libcublas.so.11", "libcublas.so.12", "libcublas.so.13"};
    void *lib = dlopen_any(names, 3);
    if (!lib) return 0;

    typedef void *cublasHandle_t;
    int (*cublasCreate)(cublasHandle_t *) = must_sym(lib, "cublasCreate_v2");
    int (*cublasDestroy)(cublasHandle_t) = must_sym(lib, "cublasDestroy_v2");
    int (*cublasSetStream)(cublasHandle_t, CUstream) = must_sym(lib, "cublasSetStream_v2");
    int (*cublasSetPointerMode)(cublasHandle_t, int) = must_sym(lib, "cublasSetPointerMode_v2");
    int (*cublasSgemm)(cublasHandle_t, int, int, int, int, int,
                       const float *, const float *, int,
                       const float *, int, const float *, float *, int) = must_sym(lib, "cublasSgemm_v2");
    int (*cublasDgemm)(cublasHandle_t, int, int, int, int, int,
                       const double *, const double *, int,
                       const double *, int, const double *, double *, int) = must_sym(lib, "cublasDgemm_v2");
    int (*cublasSgemv)(cublasHandle_t, int, int, int, const float *, const float *, int,
                       const float *, int, const float *, float *, int) = must_sym(lib, "cublasSgemv_v2");
    int (*cublasSaxpy)(cublasHandle_t, int, const float *, const float *, int, float *, int) =
        must_sym(lib, "cublasSaxpy_v2");
    int (*cublasSdot)(cublasHandle_t, int, const float *, int, const float *, int, float *) =
        must_sym(lib, "cublasSdot_v2");
    int (*cublasGemmEx)(cublasHandle_t, int, int, int, int, int,
                        const void *, const void *, int, int,
                        const void *, int, int, const void *,
                        void *, int, int, int, int) = must_sym(lib, "cublasGemmEx");

    cublasHandle_t bh = NULL;
    CHECK(cublasCreate(&bh));

    /* 1a: Transpose SGEMM on s1 with non-zero beta=0.5 */
    const int M = 128, N = 96, K = 64;
    size_t a_sz = (size_t)K * M * sizeof(float);
    size_t b_sz = (size_t)K * N * sizeof(float);
    size_t c_sz = (size_t)M * N * sizeof(float);
    float *hA = must_malloc(a_sz), *hB = must_malloc(b_sz), *hC = must_malloc(c_sz);
    for (int i = 0; i < K * M; i++) hA[i] = (float)((i % 11) - 5) * 0.25f;
    for (int i = 0; i < K * N; i++) hB[i] = (float)(((i * 3) % 9) - 4) * 0.25f;
    for (int i = 0; i < M * N; i++) hC[i] = (float)((i % 7) - 3) * 0.5f;

    CUdeviceptr dA = 0, dB = 0, dC = 0;
    CHECK(api->cuMemAlloc(&dA, a_sz));
    CHECK(api->cuMemAlloc(&dB, b_sz));
    CHECK(api->cuMemAlloc(&dC, c_sz));
    CHECK(api->cuMemcpyHtoDAsync(dA, hA, a_sz, s1));
    CHECK(api->cuMemcpyHtoDAsync(dB, hB, b_sz, s1));
    CHECK(api->cuMemcpyHtoDAsync(dC, hC, c_sz, s1));
    CHECK(cublasSetStream(bh, s1));
    float alpha = 1.25f, beta = 0.5f;
    CHECK(cublasSgemm(bh, 1 /* OP_T */, 0 /* OP_N */, M, N, K, &alpha,
                      (const float *)(uintptr_t)dA, K,
                      (const float *)(uintptr_t)dB, K,
                      &beta, (float *)(uintptr_t)dC, M));
    float *hOutC = must_calloc((size_t)M * N, sizeof(float));
    CHECK(api->cuMemcpyDtoHAsync(hOutC, dC, c_sz, s1));
    CHECK(api->cuStreamSynchronize(s1));
    double ref00 = 0.5 * (double)hC[0];
    for (int k = 0; k < K; k++) ref00 += 1.25 * (double)hA[k] * (double)hB[k];
    int trans_ok = (fabsf(hOutC[0] - (float)ref00) < 1e-4f);
    if (!trans_ok) fprintf(stderr, "DIAG cublas trans: hOutC[0]=%f ref00=%f\n", hOutC[0], (float)ref00);
    *trans_dig = hash_f32(hOutC, (size_t)M * N);
    api->cuMemFree(dC); api->cuMemFree(dB); api->cuMemFree(dA);
    free(hOutC); free(hC); free(hB); free(hA);

    /* 1b: FP64 DGEMM on s2 */
    const int DM = 64;
    size_t d_sz = (size_t)DM * DM * sizeof(double);
    double *hdA = must_malloc(d_sz), *hdB = must_malloc(d_sz), *hdC = must_calloc((size_t)DM * DM, sizeof(double));
    for (int i = 0; i < DM * DM; i++) {
        hdA[i] = (double)((i % 13) - 6) * 0.125;
        hdB[i] = (double)(((i * 5) % 15) - 7) * 0.125;
    }
    CUdeviceptr ddA = 0, ddB = 0, ddC = 0;
    CHECK(api->cuMemAlloc(&ddA, d_sz));
    CHECK(api->cuMemAlloc(&ddB, d_sz));
    CHECK(api->cuMemAlloc(&ddC, d_sz));
    CHECK(api->cuMemcpyHtoDAsync(ddA, hdA, d_sz, s2));
    CHECK(api->cuMemcpyHtoDAsync(ddB, hdB, d_sz, s2));
    CHECK(cublasSetStream(bh, s2));
    double dalpha = 1.0, dbeta = 0.0;
    CHECK(cublasDgemm(bh, 0, 0, DM, DM, DM, &dalpha,
                      (const double *)(uintptr_t)ddA, DM,
                      (const double *)(uintptr_t)ddB, DM,
                      &dbeta, (double *)(uintptr_t)ddC, DM));
    CHECK(api->cuMemcpyDtoHAsync(hdC, ddC, d_sz, s2));
    CHECK(api->cuStreamSynchronize(s2));
    double dref00 = 0.0;
    for (int k = 0; k < DM; k++) dref00 += hdA[k * DM] * hdB[k];
    int dgemm_ok = (fabs(hdC[0] - dref00) < 1e-10);
    if (!dgemm_ok) fprintf(stderr, "DIAG cublas dgemm: hdC[0]=%f dref00=%f\n", hdC[0], dref00);
    *dgemm_dig = hash_f64(hdC, (size_t)DM * DM);
    api->cuMemFree(ddC); api->cuMemFree(ddB); api->cuMemFree(ddA);
    free(hdC); free(hdB); free(hdA);

    /* 1c: SGEMV + SAXPY + SDOT (HOST & DEVICE pointer modes) */
    const int VN = 256;
    size_t mat_sz = (size_t)VN * VN * sizeof(float);
    size_t vec_sz = (size_t)VN * sizeof(float);
    float *hvA = must_malloc(mat_sz), *hvx = must_malloc(vec_sz), *hvy = must_calloc(VN, sizeof(float));
    for (int i = 0; i < VN * VN; i++) hvA[i] = (float)((i % 17) - 8) * 0.125f;
    for (int i = 0; i < VN; i++) hvx[i] = (float)((i % 7) - 3) * 0.5f;
    CUdeviceptr dvA = 0, dvx = 0, dvy = 0, d_dot = 0, d_alpha = 0;
    CHECK(api->cuMemAlloc(&dvA, mat_sz));
    CHECK(api->cuMemAlloc(&dvx, vec_sz));
    CHECK(api->cuMemAlloc(&dvy, vec_sz));
    CHECK(api->cuMemAlloc(&d_dot, sizeof(float)));
    CHECK(api->cuMemAlloc(&d_alpha, sizeof(float)));
    float h_dev_alpha = 2.0f;
    CHECK(api->cuMemcpyHtoD(dvA, hvA, mat_sz));
    CHECK(api->cuMemcpyHtoD(dvx, hvx, vec_sz));
    CHECK(api->cuMemsetD32(dvy, 0, VN));
    CHECK(api->cuMemcpyHtoD(d_alpha, &h_dev_alpha, sizeof(float)));
    CHECK(api->cuCtxSynchronize());
    CHECK(cublasSetStream(bh, s1));
    float one = 1.0f, zero = 0.0f;
    CHECK(cublasSgemv(bh, 0, VN, VN, &one, (const float *)(uintptr_t)dvA, VN,
                      (const float *)(uintptr_t)dvx, 1, &zero, (float *)(uintptr_t)dvy, 1));
    CHECK(cublasSetPointerMode(bh, 1 /* DEVICE */));
    CHECK(cublasSaxpy(bh, VN, (const float *)(uintptr_t)d_alpha, (const float *)(uintptr_t)dvx, 1,
                      (float *)(uintptr_t)dvy, 1));
    CHECK(cublasSdot(bh, VN, (const float *)(uintptr_t)dvy, 1, (const float *)(uintptr_t)dvx, 1,
                     (float *)(uintptr_t)d_dot));
    CHECK(cublasSetPointerMode(bh, 0 /* HOST */));
    float dot_out = 0.0f;
    CHECK(api->cuMemcpyDtoHAsync(hvy, dvy, vec_sz, s1));
    CHECK(api->cuMemcpyDtoHAsync(&dot_out, d_dot, sizeof(float), s1));
    CHECK(api->cuStreamSynchronize(s1));
    double ref_dot = 0.0;
    for (int i = 0; i < VN; i++) ref_dot += (double)hvy[i] * (double)hvx[i];
    int blas12_ok = (fabsf(dot_out - (float)ref_dot) < 1e-2f);
    if (!blas12_ok) fprintf(stderr, "DIAG cublas blas12: dot_out=%f ref_dot=%f\n", dot_out, (float)ref_dot);
    *blas12_dig = hash_f32(hvy, VN);
    api->cuMemFree(d_alpha); api->cuMemFree(d_dot); api->cuMemFree(dvy); api->cuMemFree(dvx); api->cuMemFree(dvA);
    free(hvy); free(hvx); free(hvA);

    /* 1d: Pascal SM61 native INT8 DP4A cublasGemmEx (CUDA_R_8I -> CUDA_R_32I) */
    const int IM = 128;
    size_t i8_sz = (size_t)IM * IM;
    size_t i32_sz = (size_t)IM * IM * sizeof(int32_t);
    int8_t *hiA = must_malloc(i8_sz), *hiB = must_malloc(i8_sz);
    int32_t *hiC = must_calloc((size_t)IM * IM, sizeof(int32_t));
    for (size_t i = 0; i < i8_sz; i++) {
        hiA[i] = (int8_t)((i % 5) - 2);
        hiB[i] = (int8_t)(((i * 3) % 7) - 3);
    }
    CUdeviceptr diA = 0, diB = 0, diC = 0;
    CHECK(api->cuMemAlloc(&diA, i8_sz));
    CHECK(api->cuMemAlloc(&diB, i8_sz));
    CHECK(api->cuMemAlloc(&diC, i32_sz));
    CHECK(api->cuMemcpyHtoD(diA, hiA, i8_sz));
    CHECK(api->cuMemcpyHtoD(diB, hiB, i8_sz));
    CHECK(api->cuMemsetD32(diC, 0, (size_t)IM * IM));
    CHECK(api->cuCtxSynchronize());
    int32_t ialpha = 1, ibeta = 0;
    int rc_i8 = cublasGemmEx(bh, 0, 0, IM, IM, IM, &ialpha,
                             (const void *)(uintptr_t)diA, CUDA_R_8I, IM,
                             (const void *)(uintptr_t)diB, CUDA_R_8I, IM,
                             &ibeta, (void *)(uintptr_t)diC, CUDA_R_32I, IM,
                             CUBLAS_COMPUTE_32I, -1 /* CUBLAS_GEMM_DEFAULT */);
    int int8_ok = 0;
    if (rc_i8 == 0) {
        CHECK(api->cuMemcpyDtoHAsync(hiC, diC, i32_sz, s1));
        CHECK(api->cuStreamSynchronize(s1));
        int32_t iref00 = 0;
        for (int k = 0; k < IM; k++) iref00 += (int32_t)hiA[k * IM] * (int32_t)hiB[k];
        int8_ok = (hiC[0] == iref00);
        *int8_dig = fnv1a_64(hiC, i32_sz);
        *int8_skipped = 0;
        if (!int8_ok) {
            fprintf(stderr, "DIAG cublas int8 mismatch: hiC[0]=%d iref00=%d\n", hiC[0], iref00);
        }
    } else {
        *int8_skipped = 1;
        int8_ok = 1;
    }
    api->cuMemFree(diC); api->cuMemFree(diB); api->cuMemFree(diA);
    free(hiC); free(hiB); free(hiA);

    CHECK(cublasDestroy(bh));
    CHECK(api->cuCtxSetCurrent(ctx));
    *ok_out = (trans_ok && dgemm_ok && blas12_ok && int8_ok);
    if (!*ok_out) {
        fprintf(stderr, "DIAG cublas_broad_ok=0 trans=%d dgemm=%d blas12=%d int8=%d (rc_i8=%d)\n",
                trans_ok, dgemm_ok, blas12_ok, int8_ok, rc_i8);
    }
    return 1;
}

static int run_cublaslt_broad(const CudaApi *api, CUcontext ctx, CUstream stream,
                              int *ok_out, uint64_t *epilogue_dig, int *algo_found) {
    const char *names[] = {"libcublasLt.so.11", "libcublasLt.so.12", "libcublasLt.so.13"};
    void *lib = dlopen_any(names, 3);
    if (!lib) return 0;

    typedef void *cublasLtHandle_t;
    int (*ltCreate)(cublasLtHandle_t *) = must_sym(lib, "cublasLtCreate");
    int (*ltDestroy)(cublasLtHandle_t) = must_sym(lib, "cublasLtDestroy");
    int (*ltDescCreate)(cublasLtMatmulDesc_t *, int, int) = must_sym(lib, "cublasLtMatmulDescCreate");
    int (*ltDescDestroy)(cublasLtMatmulDesc_t) = must_sym(lib, "cublasLtMatmulDescDestroy");
    int (*ltDescSet)(cublasLtMatmulDesc_t, int, const void *, size_t) = must_sym(lib, "cublasLtMatmulDescSetAttribute");
    int (*ltLayoutCreate)(cublasLtMatrixLayout_t *, int, uint64_t, uint64_t, int64_t) =
        must_sym(lib, "cublasLtMatrixLayoutCreate");
    int (*ltLayoutDestroy)(cublasLtMatrixLayout_t) = must_sym(lib, "cublasLtMatrixLayoutDestroy");
    int (*ltLayoutSet)(cublasLtMatrixLayout_t, int, const void *, size_t) =
        must_sym(lib, "cublasLtMatrixLayoutSetAttribute");
    int (*ltPrefCreate)(cublasLtMatmulPreference_t *) = must_sym(lib, "cublasLtMatmulPreferenceCreate");
    int (*ltPrefDestroy)(cublasLtMatmulPreference_t) = must_sym(lib, "cublasLtMatmulPreferenceDestroy");
    int (*ltPrefSet)(cublasLtMatmulPreference_t, int, const void *, size_t) =
        must_sym(lib, "cublasLtMatmulPreferenceSetAttribute");
    int (*ltHeuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                       cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                       cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t[], int *) =
        must_sym(lib, "cublasLtMatmulAlgoGetHeuristic");
    int (*ltMatmul)(cublasLtHandle_t, cublasLtMatmulDesc_t,
                    const void *, const void *, cublasLtMatrixLayout_t,
                    const void *, cublasLtMatrixLayout_t,
                    const void *, const void *, cublasLtMatrixLayout_t,
                    void *, cublasLtMatrixLayout_t,
                    const cublasLtMatmulAlgo_t *, void *, size_t, CUstream) = must_sym(lib, "cublasLtMatmul");

    const int M = 64, N = 64, K = 64, BATCH = 4;
    const size_t elems = (size_t)BATCH * M * M;
    const size_t bytes = elems * sizeof(float);
    const size_t bias_bytes = (size_t)BATCH * M * sizeof(float);
    const size_t ws_bytes = 4u * 1024u * 1024u;
    float *hA = must_malloc(bytes), *hB = must_malloc(bytes), *hBias = must_malloc(bias_bytes);
    float *hC = must_calloc(elems, sizeof(float));
    for (size_t i = 0; i < elems; i++) {
        hA[i] = (float)((i % 7) + 1) * 0.25f;
        hB[i] = (float)(((i * 3) % 5) + 1) * 0.25f;
    }
    for (int i = 0; i < BATCH * M; i++) hBias[i] = (float)((i % 9) + 1) * 0.5f;

    CUdeviceptr dA = 0, dB = 0, dC = 0, dBias = 0, dWs = 0;
    CHECK(api->cuMemAlloc(&dA, bytes));
    CHECK(api->cuMemAlloc(&dB, bytes));
    CHECK(api->cuMemAlloc(&dC, bytes));
    CHECK(api->cuMemAlloc(&dBias, bias_bytes));
    CHECK(api->cuMemAlloc(&dWs, ws_bytes));
    CHECK(api->cuMemcpyHtoDAsync(dA, hA, bytes, stream));
    CHECK(api->cuMemcpyHtoDAsync(dB, hB, bytes, stream));
    CHECK(api->cuMemcpyHtoDAsync(dBias, hBias, bias_bytes, stream));
    CHECK(api->cuMemsetD32(dC, 0, elems));
    CHECK(api->cuCtxSynchronize());

    cublasLtHandle_t lth = NULL;
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t layA = NULL, layB = NULL, layC = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    CHECK(ltCreate(&lth));
    CHECK(ltDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int transb = 1; /* CUBLAS_OP_T */
    uint32_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    void *bias_ptr = (void *)(uintptr_t)dBias;
    int64_t bias_stride = M;
    CHECK(ltDescSet(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
    CHECK(ltDescSet(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK(ltDescSet(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)));
    CHECK(ltDescSet(desc, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, &bias_stride, sizeof(bias_stride)));

    CHECK(ltLayoutCreate(&layA, CUDA_R_32F, M, K, M));
    CHECK(ltLayoutCreate(&layB, CUDA_R_32F, N, K, N));
    CHECK(ltLayoutCreate(&layC, CUDA_R_32F, M, N, M));
    int32_t bcnt = BATCH;
    int64_t bstride = (int64_t)M * M;
    for (int j = 0; j < 3; j++) {
        cublasLtMatrixLayout_t lay = (j == 0) ? layA : (j == 1 ? layB : layC);
        CHECK(ltLayoutSet(lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)));
        CHECK(ltLayoutSet(lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &bstride, sizeof(bstride)));
    }

    CHECK(ltPrefCreate(&pref));
    uint64_t max_ws = ws_bytes;
    CHECK(ltPrefSet(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
    cublasLtMatmulHeuristicResult_t heur;
    memset(&heur, 0, sizeof(heur));
    int returned = 0;
    CHECK(ltHeuristic(lth, desc, layA, layB, layC, layC, pref, 1, &heur, &returned));
    *algo_found = returned;
    float alpha = 1.0f, beta = 0.0f;
    const cublasLtMatmulAlgo_t *algo_ptr = (returned > 0 && heur.state == 0) ? &heur.algo : NULL;
    CHECK(ltMatmul(lth, desc, &alpha,
                   (const void *)(uintptr_t)dA, layA,
                   (const void *)(uintptr_t)dB, layB,
                   &beta, (const void *)(uintptr_t)dC, layC,
                   (void *)(uintptr_t)dC, layC,
                   algo_ptr, (void *)(uintptr_t)dWs, ws_bytes, stream));
    CHECK(api->cuMemcpyDtoHAsync(hC, dC, bytes, stream));
    CHECK(api->cuStreamSynchronize(stream));

    double exp0 = (double)hBias[0];
    for (int k = 0; k < K; k++) exp0 += (double)hA[k * M] * (double)hB[k * N];
    int match0 = (fabsf(hC[0] - (float)exp0) < 1e-3f);
    *epilogue_dig = hash_f32(hC, elems);
    *ok_out = (returned > 0 && heur.state == 0 && match0);

    CHECK(ltPrefDestroy(pref));
    CHECK(ltLayoutDestroy(layC));
    CHECK(ltLayoutDestroy(layB));
    CHECK(ltLayoutDestroy(layA));
    CHECK(ltDescDestroy(desc));
    CHECK(ltDestroy(lth));
    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(dWs); api->cuMemFree(dBias); api->cuMemFree(dC); api->cuMemFree(dB); api->cuMemFree(dA);
    free(hC); free(hBias); free(hB); free(hA);
    return 1;
}

static int run_cufft_broad(const CudaApi *api, CUcontext ctx, CUstream stream,
                           int *ok_out, uint64_t *batched_dig, uint64_t *d3_dig,
                           uint64_t *r2c_dig, uint64_t *z2z_dig) {
    const char *names[] = {"libcufft.so.10", "libcufft.so.11", "libcufft.so.12"};
    void *lib = dlopen_any(names, 3);
    if (!lib) return 0;

    typedef int cufftHandle;
    int (*cufftPlan1d)(cufftHandle *, int, int, int) = must_sym(lib, "cufftPlan1d");
    int (*cufftPlan3d)(cufftHandle *, int, int, int, int) = must_sym(lib, "cufftPlan3d");
    int (*cufftPlanMany)(cufftHandle *, int, int *, int *, int, int, int *, int, int, int, int) =
        must_sym(lib, "cufftPlanMany");
    int (*cufftSetStream)(cufftHandle, CUstream) = must_sym(lib, "cufftSetStream");
    int (*cufftExecC2C)(cufftHandle, void *, void *, int) = must_sym(lib, "cufftExecC2C");
    int (*cufftExecR2C)(cufftHandle, void *, void *) = must_sym(lib, "cufftExecR2C");
    int (*cufftExecC2R)(cufftHandle, void *, void *) = must_sym(lib, "cufftExecC2R");
    int (*cufftExecZ2Z)(cufftHandle, void *, void *, int) = must_sym(lib, "cufftExecZ2Z");
    int (*cufftDestroy)(cufftHandle) = must_sym(lib, "cufftDestroy");

    /* 3a: Batched 1D PlanMany (8 x 256 C2C) on custom stream */
    int n_dim = 256, batch = 8;
    size_t b_elems = (size_t)batch * (size_t)n_dim;
    size_t b_bytes = b_elems * 2u * sizeof(float);
    float *hb_in = must_malloc(b_bytes), *hb_fwd = must_calloc(b_elems * 2u, sizeof(float));
    float *hb_inv = must_calloc(b_elems * 2u, sizeof(float));
    for (size_t i = 0; i < b_elems; i++) {
        hb_in[2 * i] = (float)((int)(i % 19) - 9) * 0.25f;
        hb_in[2 * i + 1] = (float)((int)((i * 7) % 13) - 6) * 0.25f;
    }
    CUdeviceptr d_b = 0;
    CHECK(api->cuMemAlloc(&d_b, b_bytes));
    CHECK(api->cuMemcpyHtoDAsync(d_b, hb_in, b_bytes, stream));
    cufftHandle p_many = 0;
    CHECK(cufftPlanMany(&p_many, 1, &n_dim, NULL, 1, n_dim, NULL, 1, n_dim, CUFFT_C2C, batch));
    CHECK(cufftSetStream(p_many, stream));
    CHECK(cufftExecC2C(p_many, (void *)(uintptr_t)d_b, (void *)(uintptr_t)d_b, CUFFT_FORWARD));
    CHECK(api->cuMemcpyDtoHAsync(hb_fwd, d_b, b_bytes, stream));
    CHECK(cufftExecC2C(p_many, (void *)(uintptr_t)d_b, (void *)(uintptr_t)d_b, CUFFT_INVERSE));
    CHECK(api->cuMemcpyDtoHAsync(hb_inv, d_b, b_bytes, stream));
    CHECK(api->cuStreamSynchronize(stream));
    int many_ok = 1;
    for (size_t i = 0; i < b_elems * 2u; i++) {
        if (fabsf((hb_inv[i] / (float)n_dim) - hb_in[i]) >= 1e-3f) {
            if (many_ok) fprintf(stderr, "DIAG cufft many[%zu]: got=%f exp=%f\n", i, hb_inv[i] / (float)n_dim, hb_in[i]);
            many_ok = 0;
        }
    }
    *batched_dig = hash_f32(hb_fwd, b_elems * 2u);
    CHECK(cufftDestroy(p_many));
    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(d_b);
    free(hb_inv); free(hb_fwd); free(hb_in);

    /* 3b: 3D C2C (32x32x32) round-trip */
    const int D3 = 32;
    const size_t n3 = (size_t)D3 * D3 * D3;
    const size_t b3 = n3 * 2u * sizeof(float);
    float *h3_in = must_malloc(b3), *h3_fwd = must_calloc(n3 * 2u, sizeof(float));
    float *h3_inv = must_calloc(n3 * 2u, sizeof(float));
    for (size_t i = 0; i < n3; i++) {
        h3_in[2 * i] = (float)((int)(i % 11) - 5) * 0.25f;
        h3_in[2 * i + 1] = (float)((int)((i * 3) % 9) - 4) * 0.25f;
    }
    CUdeviceptr d_3 = 0;
    CHECK(api->cuMemAlloc(&d_3, b3));
    CHECK(api->cuMemcpyHtoD(d_3, h3_in, b3));
    cufftHandle p3 = 0;
    CHECK(cufftPlan3d(&p3, D3, D3, D3, CUFFT_C2C));
    CHECK(cufftSetStream(p3, stream));
    CHECK(cufftExecC2C(p3, (void *)(uintptr_t)d_3, (void *)(uintptr_t)d_3, CUFFT_FORWARD));
    CHECK(api->cuMemcpyDtoHAsync(h3_fwd, d_3, b3, stream));
    CHECK(cufftExecC2C(p3, (void *)(uintptr_t)d_3, (void *)(uintptr_t)d_3, CUFFT_INVERSE));
    CHECK(api->cuMemcpyDtoHAsync(h3_inv, d_3, b3, stream));
    CHECK(api->cuStreamSynchronize(stream));
    int d3_ok = 1;
    for (size_t i = 0; i < n3 * 2u; i++) {
        if (fabsf((h3_inv[i] / (float)n3) - h3_in[i]) >= 2e-2f) {
            if (d3_ok) fprintf(stderr, "DIAG cufft d3[%zu]: got=%f exp=%f\n", i, h3_inv[i] / (float)n3, h3_in[i]);
            d3_ok = 0;
        }
    }
    *d3_dig = hash_f32(h3_fwd, n3 * 2u);
    CHECK(cufftDestroy(p3));
    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(d_3);
    free(h3_inv); free(h3_fwd); free(h3_in);

    /* 3c: R2C / C2R round-trip (N=1024) */
    const int RN = 1024;
    size_t r_bytes = (size_t)RN * sizeof(float);
    size_t c_bytes = (size_t)(RN / 2 + 1) * 2u * sizeof(float);
    float *hr_in = must_malloc(r_bytes), *hc_fwd = must_calloc((size_t)(RN / 2 + 1) * 2u, sizeof(float));
    float *hr_inv = must_calloc(RN, sizeof(float));
    for (int i = 0; i < RN; i++) hr_in[i] = (float)((i % 17) - 8) * 0.25f;
    CUdeviceptr d_r = 0, d_c = 0;
    CHECK(api->cuMemAlloc(&d_r, r_bytes));
    CHECK(api->cuMemAlloc(&d_c, c_bytes));
    CHECK(api->cuMemcpyHtoD(d_r, hr_in, r_bytes));
    cufftHandle p_r2c = 0, p_c2r = 0;
    CHECK(cufftPlan1d(&p_r2c, RN, CUFFT_R2C, 1));
    CHECK(cufftPlan1d(&p_c2r, RN, CUFFT_C2R, 1));
    CHECK(cufftSetStream(p_r2c, stream));
    CHECK(cufftSetStream(p_c2r, stream));
    CHECK(cufftExecR2C(p_r2c, (void *)(uintptr_t)d_r, (void *)(uintptr_t)d_c));
    CHECK(api->cuMemcpyDtoHAsync(hc_fwd, d_c, c_bytes, stream));
    CHECK(cufftExecC2R(p_c2r, (void *)(uintptr_t)d_c, (void *)(uintptr_t)d_r));
    CHECK(api->cuMemcpyDtoHAsync(hr_inv, d_r, r_bytes, stream));
    CHECK(api->cuStreamSynchronize(stream));
    int r2c_ok = 1;
    for (int i = 0; i < RN; i++) {
        if (fabsf((hr_inv[i] / (float)RN) - hr_in[i]) >= 1e-3f) {
            if (r2c_ok) fprintf(stderr, "DIAG cufft r2c[%d]: got=%f exp=%f\n", i, hr_inv[i] / (float)RN, hr_in[i]);
            r2c_ok = 0;
        }
    }
    *r2c_dig = hash_f32(hc_fwd, (size_t)(RN / 2 + 1) * 2u);
    CHECK(cufftDestroy(p_c2r));
    CHECK(api->cuCtxSetCurrent(ctx));
    CHECK(cufftDestroy(p_r2c));
    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(d_c); api->cuMemFree(d_r);
    free(hr_inv); free(hc_fwd); free(hr_in);

    /* 3d: Double precision Z2Z (N=512) round-trip */
    const int ZN = 512;
    size_t z_bytes = (size_t)ZN * 2u * sizeof(double);
    double *hz_in = must_malloc(z_bytes), *hz_fwd = must_calloc((size_t)ZN * 2u, sizeof(double));
    double *hz_inv = must_calloc((size_t)ZN * 2u, sizeof(double));
    for (int i = 0; i < ZN; i++) {
        hz_in[2 * i] = (double)((i % 13) - 6) * 0.25;
        hz_in[2 * i + 1] = (double)(((i * 5) % 9) - 4) * 0.25;
    }
    CUdeviceptr d_z = 0;
    CHECK(api->cuMemAlloc(&d_z, z_bytes));
    CHECK(api->cuMemcpyHtoD(d_z, hz_in, z_bytes));
    cufftHandle p_z = 0;
    CHECK(cufftPlan1d(&p_z, ZN, CUFFT_Z2Z, 1));
    CHECK(cufftSetStream(p_z, stream));
    CHECK(cufftExecZ2Z(p_z, (void *)(uintptr_t)d_z, (void *)(uintptr_t)d_z, CUFFT_FORWARD));
    CHECK(api->cuMemcpyDtoHAsync(hz_fwd, d_z, z_bytes, stream));
    CHECK(cufftExecZ2Z(p_z, (void *)(uintptr_t)d_z, (void *)(uintptr_t)d_z, CUFFT_INVERSE));
    CHECK(api->cuMemcpyDtoHAsync(hz_inv, d_z, z_bytes, stream));
    CHECK(api->cuStreamSynchronize(stream));
    int z2z_ok = 1;
    for (int i = 0; i < ZN * 2; i++) {
        if (fabs((hz_inv[i] / (double)ZN) - hz_in[i]) >= 1e-10) {
            if (z2z_ok) fprintf(stderr, "DIAG cufft z2z[%d]: got=%f exp=%f\n", i, hz_inv[i] / (double)ZN, hz_in[i]);
            z2z_ok = 0;
        }
    }
    *z2z_dig = hash_f64(hz_fwd, (size_t)ZN * 2u);
    CHECK(cufftDestroy(p_z));
    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(d_z);
    free(hz_inv); free(hz_fwd); free(hz_in);

    CHECK(api->cuCtxSetCurrent(ctx));
    *ok_out = (many_ok && d3_ok && r2c_ok && z2z_ok);
    if (!*ok_out) {
        fprintf(stderr, "DIAG cufft_broad_ok=0 many=%d d3=%d r2c=%d z2z=%d\n",
                many_ok, d3_ok, r2c_ok, z2z_ok);
    }
    return 1;
}

static int run_curand_broad(const CudaApi *api, CUcontext ctx, CUstream stream,
                            int *ok_out, uint64_t *multi_dig) {
    void *lib = dlopen("libcurand.so.10", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;

    typedef void *curandGenerator_t;
    int (*curandCreate)(curandGenerator_t *, int) = must_sym(lib, "curandCreateGenerator");
    int (*curandDestroy)(curandGenerator_t) = must_sym(lib, "curandDestroyGenerator");
    int (*curandSetStream)(curandGenerator_t, CUstream) = must_sym(lib, "curandSetStream");
    int (*curandSetSeed)(curandGenerator_t, unsigned long long) = must_sym(lib, "curandSetPseudoRandomGeneratorSeed");
    int (*curandGenU32)(curandGenerator_t, unsigned int *, size_t) = must_sym(lib, "curandGenerate");
    int (*curandGenNorm)(curandGenerator_t, float *, size_t, float, float) = must_sym(lib, "curandGenerateNormal");
    int (*curandGenLogNorm)(curandGenerator_t, float *, size_t, float, float) = must_sym(lib, "curandGenerateLogNormal");
    int (*curandGenUnifD)(curandGenerator_t, double *, size_t) = must_sym(lib, "curandGenerateUniformDouble");

    const size_t N = 4096;
    CUdeviceptr d_u32 = 0, d_norm = 0, d_logn = 0, d_dbl = 0;
    CHECK(api->cuMemAlloc(&d_u32, N * sizeof(uint32_t)));
    CHECK(api->cuMemAlloc(&d_norm, N * sizeof(float)));
    CHECK(api->cuMemAlloc(&d_logn, N * sizeof(float)));
    CHECK(api->cuMemAlloc(&d_dbl, N * sizeof(double)));

    uint32_t *h_u32 = must_malloc(N * sizeof(uint32_t));
    uint32_t *h_u32_rep = must_malloc(N * sizeof(uint32_t));
    float *h_norm = must_malloc(N * sizeof(float));
    float *h_logn = must_malloc(N * sizeof(float));
    double *h_dbl = must_malloc(N * sizeof(double));

    uint64_t acc = 14695981039346656037ULL;
    const int rngs[3] = {CURAND_RNG_PSEUDO_PHILOX4_32_10, CURAND_RNG_PSEUDO_XORWOW, CURAND_RNG_PSEUDO_MRG32K3A};
    int all_ok = 1;
    for (int r = 0; r < 3; r++) {
        curandGenerator_t gen = NULL, gen_rep = NULL;
        CHECK(curandCreate(&gen, rngs[r]));
        CHECK(curandSetStream(gen, stream));
        CHECK(curandSetSeed(gen, 0x58017804ULL + (unsigned long long)r));
        CHECK(curandGenU32(gen, (unsigned int *)(uintptr_t)d_u32, N));
        CHECK(curandGenNorm(gen, (float *)(uintptr_t)d_norm, N, 0.0f, 1.0f));
        CHECK(curandGenLogNorm(gen, (float *)(uintptr_t)d_logn, N, 0.0f, 0.25f));
        CHECK(curandGenUnifD(gen, (double *)(uintptr_t)d_dbl, N));
        CHECK(api->cuMemcpyDtoHAsync(h_u32, d_u32, N * sizeof(uint32_t), stream));
        CHECK(api->cuMemcpyDtoHAsync(h_norm, d_norm, N * sizeof(float), stream));
        CHECK(api->cuMemcpyDtoHAsync(h_logn, d_logn, N * sizeof(float), stream));
        CHECK(api->cuMemcpyDtoHAsync(h_dbl, d_dbl, N * sizeof(double), stream));
        CHECK(api->cuStreamSynchronize(stream));
        CHECK(curandDestroy(gen));
        CHECK(api->cuCtxSetCurrent(ctx));

        /* Repeatability check with fresh generator & identical seed */
        CHECK(curandCreate(&gen_rep, rngs[r]));
        CHECK(curandSetStream(gen_rep, stream));
        CHECK(curandSetSeed(gen_rep, 0x58017804ULL + (unsigned long long)r));
        CHECK(curandGenU32(gen_rep, (unsigned int *)(uintptr_t)d_u32, N));
        CHECK(api->cuMemcpyDtoHAsync(h_u32_rep, d_u32, N * sizeof(uint32_t), stream));
        CHECK(api->cuStreamSynchronize(stream));
        CHECK(curandDestroy(gen_rep));
        CHECK(api->cuCtxSetCurrent(ctx));

        if (memcmp(h_u32, h_u32_rep, N * sizeof(uint32_t)) != 0) all_ok = 0;
        double n_sum = 0.0, d_sum = 0.0;
        for (size_t i = 0; i < N; i++) {
            n_sum += (double)h_norm[i];
            d_sum += h_dbl[i];
            if (!(h_logn[i] > 0.0f) || !(h_dbl[i] > 0.0 && h_dbl[i] <= 1.0)) all_ok = 0;
        }
        if (fabs(n_sum / (double)N) >= 0.1 || d_sum / (double)N <= 0.45 || d_sum / (double)N >= 0.55) all_ok = 0;

        acc ^= fnv1a_64(h_u32, N * sizeof(uint32_t));
        acc *= 1099511628211ULL;
        acc ^= hash_f32(h_norm, N);
        acc *= 1099511628211ULL;
        acc ^= hash_f32(h_logn, N);
        acc *= 1099511628211ULL;
        acc ^= hash_f64(h_dbl, N);
        acc *= 1099511628211ULL;
    }

    CHECK(api->cuCtxSetCurrent(ctx));
    api->cuMemFree(d_dbl); api->cuMemFree(d_logn); api->cuMemFree(d_norm); api->cuMemFree(d_u32);
    free(h_dbl); free(h_logn); free(h_norm); free(h_u32_rep); free(h_u32);
    *ok_out = all_ok;
    *multi_dig = acc;
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <pci_bdf|dev:N>\n", argv[0]);
        return 2;
    }
    const char *selector = argv[1];

    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
        return 2;
    }
    CudaApi api;
    load_cuda_api(lib, &api);

    /* Spawn cross-process children BEFORE initializing CUDA in parent. */
    int vmm_sv[2] = {-1, -1};
    int ipc_p2c[2] = {-1, -1}, ipc_c2p[2] = {-1, -1};
    int conc_p2c[2] = {-1, -1}, conc_c2p[2] = {-1, -1};
    pid_t vmm_pid = -1, ipc_pid = -1, conc_pid = -1;

    if (socketpair(AF_UNIX, SOCK_STREAM, 0, vmm_sv) == 0) {
        vmm_pid = fork();
        if (vmm_pid == 0) {
            close(vmm_sv[0]);
            _exit(run_vmm_fd_child(vmm_sv[1], selector, &api));
        }
        close(vmm_sv[1]);
    }
    if (pipe(ipc_p2c) == 0 && pipe(ipc_c2p) == 0) {
        ipc_pid = fork();
        if (ipc_pid == 0) {
            close(ipc_p2c[1]);
            close(ipc_c2p[0]);
            _exit(run_chained_ipc_child(ipc_p2c[0], ipc_c2p[1], selector, &api));
        }
        close(ipc_p2c[0]);
        close(ipc_c2p[1]);
    }
    if (pipe(conc_p2c) == 0 && pipe(conc_c2p) == 0) {
        conc_pid = fork();
        if (conc_pid == 0) {
            if (vmm_sv[0] >= 0) close(vmm_sv[0]);
            if (ipc_p2c[1] >= 0) close(ipc_p2c[1]);
            if (ipc_c2p[0] >= 0) close(ipc_c2p[0]);
            close(conc_p2c[1]);
            close(conc_c2p[0]);
            _exit(run_mp_concurrent_child(conc_p2c[0], conc_c2p[1], selector, &api));
        }
        close(conc_p2c[0]);
        close(conc_c2p[1]);
    }

    CHECK(api.cuInit(0));
    CUdevice dev = 0;
    CHECK(select_device(&api, &dev, selector));
    int maj = 0, min = 0, attr_fd = 0, attr_pool = 0;
    CHECK(api.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK(api.cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CHECK(api.cuDeviceGetAttribute(&attr_fd, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, dev));
    CHECK(api.cuDeviceGetAttribute(&attr_pool, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, dev));

    CUcontext ctx = NULL;
    CHECK(api.cuCtxCreate(&ctx, 0, dev));
    char *ptx = lower_ptx_target(PTX_SOURCE, maj, min);
    CUmodule mod = NULL;
    CUfunction fn_fill = NULL, fn_xform = NULL, fn_merge = NULL;
    CHECK(api.cuModuleLoadData(&mod, ptx));
    CHECK(api.cuModuleGetFunction(&fn_fill, mod, "fill_seq"));
    CHECK(api.cuModuleGetFunction(&fn_xform, mod, "xform_u32"));
    CHECK(api.cuModuleGetFunction(&fn_merge, mod, "merge_two"));

    CUstream s1 = NULL, s2 = NULL, s3 = NULL;
    CHECK(api.cuStreamCreate(&s1, CU_STREAM_NON_BLOCKING));
    CHECK(api.cuStreamCreate(&s2, CU_STREAM_NON_BLOCKING));
    CHECK(api.cuStreamCreate(&s3, CU_STREAM_NON_BLOCKING));

    /* 1. Broad cuBLAS */
    int cublas_broad_ok = 0, cublas_int8_skipped = 1;
    uint64_t cublas_trans_dig = 0, cublas_dgemm_dig = 0, cublas_blas12_dig = 0, cublas_int8_dig = 0;
    int has_cublas = run_cublas_broad(&api, ctx, s1, s2, &cublas_broad_ok,
                                      &cublas_trans_dig, &cublas_dgemm_dig,
                                      &cublas_blas12_dig, &cublas_int8_dig, &cublas_int8_skipped);

    /* 2. Broad cuBLASLt */
    int cublaslt_broad_ok = 0, cublaslt_algo_found = 0;
    uint64_t cublaslt_epilogue_dig = 0;
    int has_cublaslt = run_cublaslt_broad(&api, ctx, s1, &cublaslt_broad_ok,
                                          &cublaslt_epilogue_dig, &cublaslt_algo_found);

    /* 3. Broad cuFFT */
    int cufft_broad_ok = 0;
    uint64_t cufft_batched_dig = 0, cufft_3d_dig = 0, cufft_r2c_dig = 0, cufft_z2z_dig = 0;
    int has_cufft = run_cufft_broad(&api, ctx, s2, &cufft_broad_ok,
                                    &cufft_batched_dig, &cufft_3d_dig, &cufft_r2c_dig, &cufft_z2z_dig);

    /* 4. Broad cuRAND */
    int curand_broad_ok = 0;
    uint64_t curand_multi_dig = 0;
    int has_curand = run_curand_broad(&api, ctx, s1, &curand_broad_ok, &curand_multi_dig);

    /* 5. Multi-stream diamond DAG + timed events */
    uint64_t multistream_dag_dig = 0;
    int multistream_dag_ok = 0;
    {
        const uint32_t cnt = 8192;
        const size_t bytes = (size_t)cnt * sizeof(uint32_t);
        CUdeviceptr d_root = 0, d_b1 = 0, d_b2 = 0, d_out = 0;
        CHECK(api.cuMemAlloc(&d_root, bytes));
        CHECK(api.cuMemAlloc(&d_b1, bytes));
        CHECK(api.cuMemAlloc(&d_b2, bytes));
        CHECK(api.cuMemAlloc(&d_out, bytes));
        CUevent ev_start = NULL, ev_split = NULL, ev_b1 = NULL, ev_b2 = NULL, ev_end = NULL;
        CHECK(api.cuEventCreate(&ev_start, 0));
        CHECK(api.cuEventCreate(&ev_split, CU_EVENT_DISABLE_TIMING));
        CHECK(api.cuEventCreate(&ev_b1, CU_EVENT_DISABLE_TIMING));
        CHECK(api.cuEventCreate(&ev_b2, CU_EVENT_DISABLE_TIMING));
        CHECK(api.cuEventCreate(&ev_end, 0));

        uint32_t seed = 0x11223344u, x1 = 0xA5A50001u, a1 = 17u, x2 = 0x5A5A0002u, a2 = 31u, bias = 0xCAFEu;
        unsigned int block = 256u, grid = cnt / block;
        void *p_fill[] = {&d_root, (void *)&cnt, &seed};
        void *p_b1[] = {&d_root, &d_b1, (void *)&cnt, &x1, &a1};
        void *p_b2[] = {&d_root, &d_b2, (void *)&cnt, &x2, &a2};
        void *p_merge[] = {&d_b1, &d_b2, &d_out, (void *)&cnt, &bias};

        CHECK(api.cuEventRecord(ev_start, s1));
        CHECK(api.cuLaunchKernel(fn_fill, grid, 1, 1, block, 1, 1, 0, s1, p_fill, NULL));
        CHECK(api.cuEventRecord(ev_split, s1));
        CHECK(api.cuStreamWaitEvent(s2, ev_split, 0));
        CHECK(api.cuStreamWaitEvent(s3, ev_split, 0));
        CHECK(api.cuLaunchKernel(fn_xform, grid, 1, 1, block, 1, 1, 0, s2, p_b1, NULL));
        CHECK(api.cuEventRecord(ev_b1, s2));
        CHECK(api.cuLaunchKernel(fn_xform, grid, 1, 1, block, 1, 1, 0, s3, p_b2, NULL));
        CHECK(api.cuEventRecord(ev_b2, s3));
        CHECK(api.cuStreamWaitEvent(s1, ev_b1, 0));
        CHECK(api.cuStreamWaitEvent(s1, ev_b2, 0));
        CHECK(api.cuLaunchKernel(fn_merge, grid, 1, 1, block, 1, 1, 0, s1, p_merge, NULL));
        CHECK(api.cuEventRecord(ev_end, s1));
        CHECK(api.cuEventSynchronize(ev_end));

        float ms = -1.0f;
        CHECK(api.cuEventElapsedTime(&ms, ev_start, ev_end));
        uint32_t *h_out = must_malloc(bytes);
        CHECK(api.cuMemcpyDtoH(h_out, d_out, bytes));
        int ok = (ms >= 0.0f && api.cuEventQuery(ev_end) == 0);
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t base = (i * 2654435761u) ^ seed;
            uint32_t v1 = (base ^ x1) + a1;
            uint32_t v2 = (base ^ x2) + a2;
            uint32_t exp_v = (v1 + v2) ^ bias;
            if (h_out[i] != exp_v) { ok = 0; break; }
        }
        multistream_dag_ok = ok;
        multistream_dag_dig = fnv1a_64(h_out, bytes);
        free(h_out);
        api.cuEventDestroy(ev_end); api.cuEventDestroy(ev_b2); api.cuEventDestroy(ev_b1);
        api.cuEventDestroy(ev_split); api.cuEventDestroy(ev_start);
        api.cuMemFree(d_out); api.cuMemFree(d_b2); api.cuMemFree(d_b1); api.cuMemFree(d_root);
    }

    /* 6. Graph diamond + live cuGraphExecKernelNodeSetParams + fork/join stream capture */
    uint64_t graph_update_dig = 0, capture_dag_dig = 0;
    int graph_broad_ok = 0;
    {
        const uint32_t cnt = 1024;
        const size_t bytes = (size_t)cnt * sizeof(uint32_t);
        CUdeviceptr d_in = 0, d_m = 0, d_k = 0, d_out = 0;
        CHECK(api.cuMemAlloc(&d_in, bytes));
        CHECK(api.cuMemAlloc(&d_m, bytes));
        CHECK(api.cuMemAlloc(&d_k, bytes));
        CHECK(api.cuMemAlloc(&d_out, bytes));
        uint32_t *h_in = must_malloc(bytes), *h_out1 = must_malloc(bytes),
                 *h_out1_snap = must_malloc(bytes), *h_out2 = must_malloc(bytes);
        for (uint32_t i = 0; i < cnt; i++) h_in[i] = 0x70000000u ^ (i * 131u);

        CUgraph g = NULL;
        CUgraphNode n_h2d = NULL, n_mset = NULL, n_xf = NULL, n_merge = NULL, n_d2h = NULL;
        CHECK(api.cuGraphCreate(&g, 0));

        CUDA_MEMCPY3D_local cp_in;
        memset(&cp_in, 0, sizeof(cp_in));
        cp_in.srcMemoryType = 1; cp_in.srcHost = h_in;
        cp_in.dstMemoryType = 2; cp_in.dstDevice = d_in;
        cp_in.WidthInBytes = bytes; cp_in.Height = 1; cp_in.Depth = 1;
        CHECK(api.cuGraphAddMemcpyNode(&n_h2d, g, NULL, 0, &cp_in, ctx));

        CUDA_MEMSET_NODE_PARAMS_local ms_p;
        memset(&ms_p, 0, sizeof(ms_p));
        ms_p.dst = d_m; ms_p.value = 0x01020304u; ms_p.elementSize = 4; ms_p.width = cnt; ms_p.height = 1;
        CHECK(api.cuGraphAddMemsetNode(&n_mset, g, NULL, 0, &ms_p, ctx));

        uint32_t xor_m = 0x55AA55AAu, add_v = 99u, bias = 0x11112222u;
        void *xf_p[] = {&d_in, &d_k, (void *)&cnt, &xor_m, &add_v};
        CUDA_KERNEL_NODE_PARAMS_local kp_xf = {fn_xform, cnt / 256u, 1, 1, 256, 1, 1, 0, xf_p, NULL};
        CHECK(api.cuGraphAddKernelNode(&n_xf, g, &n_h2d, 1, &kp_xf));

        CUgraphNode join_deps[2] = {n_xf, n_mset};
        void *mg_p[] = {&d_k, &d_m, &d_out, (void *)&cnt, &bias};
        CUDA_KERNEL_NODE_PARAMS_local kp_mg = {fn_merge, cnt / 256u, 1, 1, 256, 1, 1, 0, mg_p, NULL};
        CHECK(api.cuGraphAddKernelNode(&n_merge, g, join_deps, 2, &kp_mg));

        CUDA_MEMCPY3D_local cp_out;
        memset(&cp_out, 0, sizeof(cp_out));
        cp_out.srcMemoryType = 2; cp_out.srcDevice = d_out;
        cp_out.dstMemoryType = 1; cp_out.dstHost = h_out1;
        cp_out.WidthInBytes = bytes; cp_out.Height = 1; cp_out.Depth = 1;
        CHECK(api.cuGraphAddMemcpyNode(&n_d2h, g, &n_merge, 1, &cp_out, ctx));

        CUgraphExec ge = NULL;
        CHECK(api.cuGraphInstantiateWithFlags(&ge, g, 0));
        CHECK(api.cuGraphLaunch(ge, s1));
        CHECK(api.cuStreamSynchronize(s1));
        memcpy(h_out1_snap, h_out1, bytes);

        /* Update n_xf params live via cuGraphExecKernelNodeSetParams */
        xor_m = 0x0F0F0F0Fu;
        add_v = 2026u;
        CHECK(api.cuGraphExecKernelNodeSetParams(ge, n_xf, &kp_xf));
        CHECK(api.cuGraphLaunch(ge, s1));
        CHECK(api.cuStreamSynchronize(s1));
        CHECK(api.cuMemcpyDtoH(h_out2, d_out, bytes));

        int upd_ok = (memcmp(h_out1_snap, h_out2, bytes) != 0 &&
                      memcmp(h_out1, h_out2, bytes) == 0);
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t k1 = (h_in[i] ^ 0x55AA55AAu) + 99u;
            uint32_t exp1 = (k1 + 0x01020304u) ^ bias;
            uint32_t k2 = (h_in[i] ^ 0x0F0F0F0Fu) + 2026u;
            uint32_t exp2 = (k2 + 0x01020304u) ^ bias;
            if (h_out1_snap[i] != exp1 || h_out2[i] != exp2) { upd_ok = 0; break; }
        }
        graph_update_dig = fnv1a_64(h_out1_snap, bytes) ^ fnv1a_64(h_out2, bytes);

        /* Fork/join stream capture */
        CUevent ce1 = NULL, ce2 = NULL;
        CHECK(api.cuEventCreate(&ce1, CU_EVENT_DISABLE_TIMING));
        CHECK(api.cuEventCreate(&ce2, CU_EVENT_DISABLE_TIMING));
        uint32_t cap_seed = 0x44556677u;
        void *cap_fill[] = {&d_in, (void *)&cnt, &cap_seed};
        CHECK(api.cuStreamBeginCapture(s1, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */));
        CHECK(api.cuLaunchKernel(fn_fill, cnt / 256u, 1, 1, 256, 1, 1, 0, s1, cap_fill, NULL));
        CHECK(api.cuEventRecord(ce1, s1));
        CHECK(api.cuStreamWaitEvent(s2, ce1, 0));
        CHECK(api.cuLaunchKernel(fn_xform, cnt / 256u, 1, 1, 256, 1, 1, 0, s2, xf_p, NULL));
        CHECK(api.cuEventRecord(ce2, s2));
        CHECK(api.cuStreamWaitEvent(s1, ce2, 0));
        CHECK(api.cuLaunchKernel(fn_merge, cnt / 256u, 1, 1, 256, 1, 1, 0, s1, mg_p, NULL));
        CUgraph cap_g = NULL;
        CHECK(api.cuStreamEndCapture(s1, &cap_g));
        CUgraphExec cap_e = NULL;
        CHECK(api.cuGraphInstantiateWithFlags(&cap_e, cap_g, 0));
        CHECK(api.cuGraphLaunch(cap_e, s1));
        CHECK(api.cuGraphLaunch(cap_e, s1));
        CHECK(api.cuStreamSynchronize(s1));
        CHECK(api.cuMemcpyDtoH(h_out2, d_out, bytes));
        capture_dag_dig = fnv1a_64(h_out2, bytes);
        graph_broad_ok = (upd_ok && capture_dag_dig != 0);

        api.cuGraphExecDestroy(cap_e); api.cuGraphDestroy(cap_g);
        api.cuEventDestroy(ce2); api.cuEventDestroy(ce1);
        api.cuGraphExecDestroy(ge); api.cuGraphDestroy(g);
        free(h_out2); free(h_out1_snap); free(h_out1); free(h_in);
        api.cuMemFree(d_out); api.cuMemFree(d_k); api.cuMemFree(d_m); api.cuMemFree(d_in);
    }

    /* 7. VMM multi-chunk remap + protection transitions + custom cuMemPool + VMM POSIX FD IPC */
    uint64_t vmm_remap_dig = 0, mempool_dig = 0, vmm_fd_ipc_dig = 0;
    int vmm_broad_ok = 0, vmm_fd_ipc_ok = 0, mempool_ok = 0;
    size_t gran = 0;
    {
        CUmemAllocationProp_local prop;
        memset(&prop, 0, sizeof(prop));
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CHECK(api.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

        size_t total = gran * 2u;
        CUdeviceptr va = 0;
        CUmemGenericAllocationHandle h0 = 0, h1 = 0;
        CHECK(api.cuMemAddressReserve(&va, total, 0, 0, 0));
        CHECK(api.cuMemCreate(&h0, gran, &prop, 0));
        CHECK(api.cuMemCreate(&h1, gran, &prop, 0));
        CHECK(api.cuMemMap(va, gran, 0, h0, 0));
        CHECK(api.cuMemMap(va + gran, gran, 0, h1, 0));
        CUmemAccessDesc_local rw = {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        CUmemAccessDesc_local ro = {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READ};
        CHECK(api.cuMemSetAccess(va, total, &rw, 1));

        uint32_t cnt_gran = (uint32_t)(gran / sizeof(uint32_t));
        uint32_t seed0 = 0x11110000u, seed1 = 0x22220000u;
        CUdeviceptr va1 = va + gran;
        unsigned int block = 256u, grid = (cnt_gran + block - 1u) / block;
        void *p0[] = {&va, &cnt_gran, &seed0};
        void *p1[] = {&va1, &cnt_gran, &seed1};
        CHECK(api.cuLaunchKernel(fn_fill, grid, 1, 1, block, 1, 1, 0, s1, p0, NULL));
        CHECK(api.cuLaunchKernel(fn_fill, grid, 1, 1, block, 1, 1, 0, s1, p1, NULL));
        CHECK(api.cuStreamSynchronize(s1));

        /* Unmap and remap h0 & h1 swapped; downgrade then restore access */
        CHECK(api.cuMemUnmap(va, total));
        CHECK(api.cuMemMap(va, gran, 0, h1, 0));
        CHECK(api.cuMemMap(va + gran, gran, 0, h0, 0));
        CHECK(api.cuMemSetAccess(va, total, &ro, 1));
        unsigned long long flags_ro = 0;
        CHECK(api.cuMemGetAccess(&flags_ro, &rw.location, va));
        CHECK(api.cuMemSetAccess(va, total, &rw, 1));
        unsigned long long flags_rw = 0;
        CHECK(api.cuMemGetAccess(&flags_rw, &rw.location, va + gran));

        uint32_t *h_vmm = must_malloc(total);
        CHECK(api.cuMemcpyDtoH(h_vmm, va, total));
        vmm_remap_dig = fnv1a_64(h_vmm, total);
        vmm_broad_ok = (flags_ro == CU_MEM_ACCESS_FLAGS_PROT_READ &&
                        flags_rw == CU_MEM_ACCESS_FLAGS_PROT_READWRITE &&
                        h_vmm[0] == seed1 && h_vmm[cnt_gran] == seed0);
        free(h_vmm);
        CHECK(api.cuMemUnmap(va, total));
        CHECK(api.cuMemRelease(h1));
        CHECK(api.cuMemRelease(h0));
        CHECK(api.cuMemAddressFree(va, total));
    }

    if (attr_pool) {
        CUmemPoolProps_local pprop;
        memset(&pprop, 0, sizeof(pprop));
        pprop.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        pprop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
        pprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pprop.location.id = dev;
        CUmemoryPool pool = NULL;
        CHECK(api.cuMemPoolCreate(&pool, &pprop));
        uint64_t thresh = 1024ULL * 1024ULL;
        CHECK(api.cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thresh));
        const uint32_t cnt = 1024;
        const size_t bytes = (size_t)cnt * sizeof(uint32_t);
        CUdeviceptr d_p1 = 0, d_p2 = 0;
        CUevent ev_p = NULL;
        CHECK(api.cuEventCreate(&ev_p, CU_EVENT_DISABLE_TIMING));
        CHECK(api.cuMemAllocFromPoolAsync(&d_p1, bytes, pool, s1));
        uint32_t pseed = 0x33445566u;
        void *pf[] = {&d_p1, (void *)&cnt, &pseed};
        CHECK(api.cuLaunchKernel(fn_fill, cnt / 256u, 1, 1, 256, 1, 1, 0, s1, pf, NULL));
        CHECK(api.cuEventRecord(ev_p, s1));
        CHECK(api.cuStreamWaitEvent(s2, ev_p, 0));
        CHECK(api.cuMemAllocFromPoolAsync(&d_p2, bytes, pool, s2));
        uint32_t xor_m = 0x12345678u, add_v = 77u;
        void *px[] = {&d_p1, &d_p2, (void *)&cnt, &xor_m, &add_v};
        CHECK(api.cuLaunchKernel(fn_xform, cnt / 256u, 1, 1, 256, 1, 1, 0, s2, px, NULL));
        uint32_t *h_mp = must_malloc(bytes);
        CHECK(api.cuMemcpyDtoHAsync(h_mp, d_p2, bytes, s2));
        CHECK(api.cuMemFreeAsync(d_p1, s1));
        CHECK(api.cuMemFreeAsync(d_p2, s2));
        CHECK(api.cuStreamSynchronize(s1));
        CHECK(api.cuStreamSynchronize(s2));
        mempool_dig = fnv1a_64(h_mp, bytes);
        mempool_ok = (h_mp[0] == ((pseed ^ xor_m) + add_v));
        free(h_mp);
        api.cuEventDestroy(ev_p);
        CHECK(api.cuMemPoolDestroy(pool));
    } else {
        mempool_ok = 1;
    }

    if (vmm_pid > 0) {
        if (attr_fd) {
            CUmemAllocationProp_local fprop;
            memset(&fprop, 0, sizeof(fprop));
            fprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            fprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
            fprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            fprop.location.id = dev;
            CUmemGenericAllocationHandle fh = 0;
            CUdeviceptr fva = 0;
            int sfd = -1;
            CHECK(api.cuMemCreate(&fh, gran, &fprop, 0));
            CHECK(api.cuMemExportToShareableHandle(&sfd, fh, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
            CHECK(api.cuMemAddressReserve(&fva, gran, 0, 0, 0));
            CHECK(api.cuMemMap(fva, gran, 0, fh, 0));
            CUmemAccessDesc_local rw = {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
            CHECK(api.cuMemSetAccess(fva, gran, &rw, 1));
            uint32_t fcnt = (uint32_t)(gran / sizeof(uint32_t)), fseed = 0x87654321u;
            void *fp[] = {&fva, &fcnt, &fseed};
            CHECK(api.cuLaunchKernel(fn_fill, (fcnt + 255u) / 256u, 1, 1, 256, 1, 1, 0, s1, fp, NULL));
            CHECK(api.cuStreamSynchronize(s1));

            VmmFdPayload msg = {gran, fcnt};
            if (send_fd_and_bytes(vmm_sv[0], sfd, &msg, sizeof(msg)) == 0) {
                int st = 0;
                if (waitpid(vmm_pid, &st, 0) == vmm_pid && WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                    uint32_t *h_f = must_malloc(gran);
                    CHECK(api.cuMemcpyDtoH(h_f, fva, gran));
                    uint32_t exp0 = (fseed ^ 0x5A3C9617u) + 0x13572468u;
                    vmm_fd_ipc_dig = fnv1a_64(h_f, gran);
                    vmm_fd_ipc_ok = (h_f[0] == exp0);
                    free(h_f);
                }
            } else {
                waitpid(vmm_pid, NULL, 0);
            }
            close(sfd);
            close(vmm_sv[0]);
            api.cuMemUnmap(fva, gran);
            api.cuMemRelease(fh);
            api.cuMemAddressFree(fva, gran);
        } else {
            close(vmm_sv[0]);
            waitpid(vmm_pid, NULL, 0);
            vmm_fd_ipc_ok = 1;
        }
    }

    /* 8. Multi-allocation chained cross-process CUDA IPC */
    int mp_chained_ipc_ok = 0;
    uint64_t mp_chained_ipc_dig = 0;
    if (ipc_pid > 0) {
        const uint32_t cnt = 1024;
        const size_t bytes = (size_t)cnt * sizeof(uint32_t);
        CUdeviceptr da = 0, db = 0;
        CHECK(api.cuMemAlloc(&da, bytes));
        CHECK(api.cuMemAlloc(&db, bytes));
        CUevent ev_ready = NULL, ev_done = NULL;
        CHECK(api.cuEventCreate(&ev_ready, CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS));
        CHECK(api.cuEventCreate(&ev_done, CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS));

        uint32_t iseed = 0x24681357u;
        void *ip[] = {&da, (void *)&cnt, &iseed};
        CHECK(api.cuLaunchKernel(fn_fill, cnt / 256u, 1, 1, 256, 1, 1, 0, s1, ip, NULL));
        CHECK(api.cuEventRecord(ev_ready, s1));
        CHECK(api.cuStreamSynchronize(s1));

        ChainedIpcPayload p;
        memset(&p, 0, sizeof(p));
        p.count = cnt;
        CUresult ra = api.cuIpcGetMemHandle(&p.mem_a, da);
        CUresult rb = api.cuIpcGetMemHandle(&p.mem_b, db);
        CUresult er = api.cuIpcGetEventHandle(&p.ev_ready, ev_ready);
        CUresult ed = api.cuIpcGetEventHandle(&p.ev_done, ev_done);
        if (ra == 0 && rb == 0 && er == 0 && ed == 0 &&
            write(ipc_p2c[1], &p, sizeof(p)) == (ssize_t)sizeof(p)) {
            uint8_t child_rc = 1;
            if (read(ipc_c2p[0], &child_rc, 1) == 1 && child_rc == 0) {
                CHECK(api.cuStreamWaitEvent(s2, ev_done, 0));
                uint32_t *h_ipc = must_malloc(bytes);
                CHECK(api.cuMemcpyDtoHAsync(h_ipc, db, bytes, s2));
                CHECK(api.cuStreamSynchronize(s2));
                uint32_t exp0 = (iseed ^ 0xDEADCAFEu) + 0x00F00D11u;
                mp_chained_ipc_dig = fnv1a_64(h_ipc, bytes);
                mp_chained_ipc_ok = (h_ipc[0] == exp0);
                free(h_ipc);
            }
        }
        close(ipc_p2c[1]);
        close(ipc_c2p[0]);
        waitpid(ipc_pid, NULL, 0);
        api.cuEventDestroy(ev_done);
        api.cuEventDestroy(ev_ready);
        api.cuMemFree(db);
        api.cuMemFree(da);
    }

    /* 9. 4-thread pthread primary-context concurrent stress */
    int mt_stress_ok = 1;
    uint64_t mt_stress_dig = 14695981039346656037ULL;
    {
        CUcontext pctx_guard = NULL;
        CUmodule pmod = NULL;
        CUfunction pfn_fill = NULL;
        int retained = (api.cuDevicePrimaryCtxRetain(&pctx_guard, dev) == 0);
        if (!retained ||
            api.cuCtxSetCurrent(pctx_guard) != 0 ||
            api.cuModuleLoadData(&pmod, ptx) != 0 ||
            api.cuModuleGetFunction(&pfn_fill, pmod, "fill_seq") != 0) {
            mt_stress_ok = 0;
        }
        pthread_t th[4];
        MtWorkerArgs wa[4];
        for (int i = 0; i < 4; i++) {
            wa[i].api = &api;
            wa[i].dev = dev;
            wa[i].fn_fill = pfn_fill;
            wa[i].tid = i;
            wa[i].ok = 0;
            wa[i].digest = 0;
            if (!pfn_fill || pthread_create(&th[i], NULL, mt_worker, &wa[i]) != 0) {
                mt_stress_ok = 0;
                th[i] = 0;
            }
        }
        for (int i = 0; i < 4; i++) {
            if (th[i]) pthread_join(th[i], NULL);
            if (!wa[i].ok) {
                mt_stress_ok = 0;
                fprintf(stderr, "DIAG mt_worker[%d] ok=0 digest=0x%llx\n",
                        i, (unsigned long long)wa[i].digest);
            }
            mt_stress_dig ^= wa[i].digest;
            mt_stress_dig *= 1099511628211ULL;
        }
        if (pmod) {
            api.cuCtxSetCurrent(pctx_guard);
            api.cuModuleUnload(pmod);
        }
        if (retained) api.cuDevicePrimaryCtxRelease(dev);
        CHECK(api.cuCtxSetCurrent(ctx));
    }

    /* 10. High-watermark VRAM multi-chunk allocation + kernel/DMA tail verification */
    int vram_highwater_ok = 0;
    uint64_t vram_highwater_dig = 0;
    size_t hw_free_bytes = 0, hw_total_bytes = 0, hw_alloc_bytes = 0, hw_chunks_used = 0;
    {
        CHECK(api.cuMemGetInfo(&hw_free_bytes, &hw_total_bytes));
        const size_t headroom = (size_t)192 * 1024 * 1024;
        const size_t big_chunk = (size_t)512 * 1024 * 1024;
        const size_t small_chunk = (size_t)64 * 1024 * 1024;
        size_t budget = (hw_free_bytes > headroom) ? (hw_free_bytes - headroom) : (hw_free_bytes / 2);
        CUdeviceptr hw_ptrs[32];
        size_t hw_sizes[32];
        memset(hw_ptrs, 0, sizeof(hw_ptrs));
        memset(hw_sizes, 0, sizeof(hw_sizes));

        while (hw_chunks_used < 32 && hw_alloc_bytes + big_chunk <= budget) {
            if (api.cuMemAlloc(&hw_ptrs[hw_chunks_used], big_chunk) != 0) break;
            hw_sizes[hw_chunks_used] = big_chunk;
            hw_alloc_bytes += big_chunk;
            hw_chunks_used++;
        }
        while (hw_chunks_used < 32 && hw_alloc_bytes + small_chunk <= budget) {
            if (api.cuMemAlloc(&hw_ptrs[hw_chunks_used], small_chunk) != 0) break;
            hw_sizes[hw_chunks_used] = small_chunk;
            hw_alloc_bytes += small_chunk;
            hw_chunks_used++;
        }

        if (hw_chunks_used >= 2) {
            const uint32_t scnt = 16384u; /* 64 KiB */
            const size_t sbytes = (size_t)scnt * sizeof(uint32_t);
            uint32_t *h_slice = must_malloc(sbytes);
            size_t mid_idx = hw_chunks_used / 2;
            size_t last_idx = hw_chunks_used - 1;
            CUdeviceptr targets[4] = {
                hw_ptrs[0],
                hw_ptrs[mid_idx],
                hw_ptrs[last_idx],
                hw_ptrs[last_idx] + (CUdeviceptr)(hw_sizes[last_idx] - sbytes),
            };
            uint32_t seeds[4] = {0x90010001u, 0x90020002u, 0x90030003u, 0x90040004u};
            uint32_t xor_m = 0x3C3C5A5Au, add_v = 17u;
            uint64_t acc = 14695981039346656037ULL;
            int slices_ok = 1;

            for (int t = 0; t < 4; t++) {
                CUdeviceptr dst = targets[t];
                void *pf[] = {&dst, (void *)&scnt, &seeds[t]};
                void *px[] = {&dst, &dst, (void *)&scnt, &xor_m, &add_v};
                CHECK(api.cuLaunchKernel(fn_fill, scnt / 256u, 1, 1, 256, 1, 1, 0, s1, pf, NULL));
                CHECK(api.cuLaunchKernel(fn_xform, scnt / 256u, 1, 1, 256, 1, 1, 0, s1, px, NULL));
                CHECK(api.cuMemcpyDtoHAsync(h_slice, dst, sbytes, s1));
                CHECK(api.cuStreamSynchronize(s1));
                for (uint32_t i = 0; i < scnt; i++) {
                    uint32_t exp = (((i * 2654435761u) ^ seeds[t]) ^ xor_m) + add_v;
                    if (h_slice[i] != exp) {
                        slices_ok = 0;
                        break;
                    }
                }
                acc ^= fnv1a_64(h_slice, sbytes);
                acc *= 1099511628211ULL;
            }
            free(h_slice);
            vram_highwater_ok = slices_ok && (hw_alloc_bytes >= big_chunk);
            vram_highwater_dig = acc;
        }
        for (size_t k = hw_chunks_used; k > 0; k--) {
            api.cuMemFree(hw_ptrs[k - 1]);
        }
    }

    /* 11. UVM managed 16 MiB prefetch/advise CPU<->GPU coherency ping-pong */
    int uvm_pingpong_ok = 0;
    uint64_t uvm_pingpong_dig = 0;
    {
        const uint32_t ucnt = 4u * 1024u * 1024u; /* 16 MiB */
        const size_t ubytes = (size_t)ucnt * sizeof(uint32_t);
        CUdeviceptr d_uvm = 0;
        CHECK(api.cuMemAllocManaged(&d_uvm, ubytes, CU_MEM_ATTACH_GLOBAL));
        CHECK(api.cuMemAdvise(d_uvm, ubytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, dev));
        CHECK(api.cuMemAdvise(d_uvm, ubytes, CU_MEM_ADVISE_SET_ACCESSED_BY, dev));
        CHECK(api.cuMemPrefetchAsync(d_uvm, ubytes, dev, s1));
        uint32_t useed = 0xCAFE1122u;
        void *uf[] = {&d_uvm, (void *)&ucnt, &useed};
        CHECK(api.cuLaunchKernel(fn_fill, ucnt / 256u, 1, 1, 256, 1, 1, 0, s1, uf, NULL));
        CHECK(api.cuStreamSynchronize(s1));

        CUdevice last_loc = -99;
        CHECK(api.cuMemRangeGetAttribute(&last_loc, sizeof(last_loc),
                                         CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION, d_uvm, ubytes));
        int cpu_phase_ok = (last_loc == dev);
        volatile uint32_t *uhost = (volatile uint32_t *)(uintptr_t)d_uvm;
        for (uint32_t i = 0; i < ucnt; i += 1024u) { /* touch every 4 KiB page */
            uint32_t exp = (i * 2654435761u) ^ useed;
            if (uhost[i] != exp) {
                cpu_phase_ok = 0;
                break;
            }
            uhost[i] = exp ^ 0x0F0F0001u;
        }
        CHECK(api.cuMemPrefetchAsync(d_uvm, ubytes, dev, s2));
        uint32_t uxor = 0x12345678u, uadd = 321u;
        void *ux[] = {&d_uvm, &d_uvm, (void *)&ucnt, &uxor, &uadd};
        CHECK(api.cuLaunchKernel(fn_xform, ucnt / 256u, 1, 1, 256, 1, 1, 0, s2, ux, NULL));
        CHECK(api.cuMemPrefetchAsync(d_uvm, ubytes, CU_DEVICE_CPU, s2));
        CHECK(api.cuStreamSynchronize(s2));

        uint64_t uacc = 14695981039346656037ULL;
        for (uint32_t i = 0; i < ucnt; i += 1024u) {
            uint32_t mutated = ((i * 2654435761u) ^ useed) ^ 0x0F0F0001u;
            uint32_t exp = (mutated ^ uxor) + uadd;
            uint32_t got = uhost[i];
            if (got != exp) cpu_phase_ok = 0;
            uacc ^= got;
            uacc *= 1099511628211ULL;
        }
        uvm_pingpong_ok = cpu_phase_ok;
        uvm_pingpong_dig = uacc;
        api.cuMemFree(d_uvm);
    }

    /* 12. Host-registered zero-copy mapped DMA */
    int host_reg_ok = 0;
    uint64_t host_reg_dig = 0;
    {
        const uint32_t rcnt = 1024u * 1024u; /* 4 MiB */
        const size_t rbytes = (size_t)rcnt * sizeof(uint32_t);
        void *raw_reg = NULL;
        if (posix_memalign(&raw_reg, 4096, rbytes) == 0 && raw_reg != NULL) {
            uint32_t *h_reg = (uint32_t *)raw_reg;
            memset(h_reg, 0, rbytes);
            CHECK(api.cuMemHostRegister(h_reg, rbytes, CU_MEMHOSTREGISTER_DEVICEMAP));
            CUdeviceptr d_reg = 0;
            CHECK(api.cuMemHostGetDevicePointer(&d_reg, h_reg, 0));
            uint32_t rseed = 0x778899AAu, rxor = 0x5555AAAAu, radd = 409u;
            void *rf[] = {&d_reg, (void *)&rcnt, &rseed};
            void *rx[] = {&d_reg, &d_reg, (void *)&rcnt, &rxor, &radd};
            CUevent ev_reg = NULL;
            CHECK(api.cuEventCreate(&ev_reg, CU_EVENT_DISABLE_TIMING));
            CHECK(api.cuLaunchKernel(fn_fill, rcnt / 256u, 1, 1, 256, 1, 1, 0, s1, rf, NULL));
            CHECK(api.cuEventRecord(ev_reg, s1));
            CHECK(api.cuStreamWaitEvent(s2, ev_reg, 0));
            CHECK(api.cuLaunchKernel(fn_xform, rcnt / 256u, 1, 1, 256, 1, 1, 0, s2, rx, NULL));
            CHECK(api.cuStreamSynchronize(s2));

            int ok = 1;
            for (uint32_t i = 0; i < rcnt; i++) {
                uint32_t exp = (((i * 2654435761u) ^ rseed) ^ rxor) + radd;
                if (h_reg[i] != exp) {
                    ok = 0;
                    break;
                }
            }
            host_reg_ok = ok;
            host_reg_dig = fnv1a_64(h_reg, rbytes);
            api.cuEventDestroy(ev_reg);
            CHECK(api.cuMemHostUnregister(h_reg));
            free(h_reg);
        }
    }

    /* 13. Nested child graph node (cuGraphAddChildGraphNode) */
    int graph_child_node_ok = 0;
    uint64_t graph_child_node_dig = 0;
    {
        const uint32_t gcnt = 1024u;
        const size_t gbytes = (size_t)gcnt * sizeof(uint32_t);
        CUdeviceptr da = 0, db = 0, dc = 0;
        CHECK(api.cuMemAlloc(&da, gbytes));
        CHECK(api.cuMemAlloc(&db, gbytes));
        CHECK(api.cuMemAlloc(&dc, gbytes));
        uint32_t *h_gc = must_malloc(gbytes);

        CUgraph cg = NULL, pg = NULL;
        CUgraphNode c_fill = NULL, c_xf = NULL, p_child = NULL, p_mg = NULL, p_d2h = NULL;
        CHECK(api.cuGraphCreate(&cg, 0));
        uint32_t gseed = 0x10203040u, gxor = 0x0A0B0C0Du, gadd = 55u, gbias = 0x01010101u;
        void *cfp[] = {&da, (void *)&gcnt, &gseed};
        void *cxp[] = {&da, &db, (void *)&gcnt, &gxor, &gadd};
        CUDA_KERNEL_NODE_PARAMS_local kcf = {fn_fill, gcnt / 256u, 1, 1, 256, 1, 1, 0, cfp, NULL};
        CUDA_KERNEL_NODE_PARAMS_local kcx = {fn_xform, gcnt / 256u, 1, 1, 256, 1, 1, 0, cxp, NULL};
        CHECK(api.cuGraphAddKernelNode(&c_fill, cg, NULL, 0, &kcf));
        CHECK(api.cuGraphAddKernelNode(&c_xf, cg, &c_fill, 1, &kcx));

        CHECK(api.cuGraphCreate(&pg, 0));
        CHECK(api.cuGraphAddChildGraphNode(&p_child, pg, NULL, 0, cg));
        void *pmp[] = {&da, &db, &dc, (void *)&gcnt, &gbias};
        CUDA_KERNEL_NODE_PARAMS_local kpm = {fn_merge, gcnt / 256u, 1, 1, 256, 1, 1, 0, pmp, NULL};
        CHECK(api.cuGraphAddKernelNode(&p_mg, pg, &p_child, 1, &kpm));

        CUDA_MEMCPY3D_local gcp;
        memset(&gcp, 0, sizeof(gcp));
        gcp.srcMemoryType = 2; gcp.srcDevice = dc;
        gcp.dstMemoryType = 1; gcp.dstHost = h_gc;
        gcp.WidthInBytes = gbytes; gcp.Height = 1; gcp.Depth = 1;
        CHECK(api.cuGraphAddMemcpyNode(&p_d2h, pg, &p_mg, 1, &gcp, ctx));

        CUgraphExec pge = NULL;
        CHECK(api.cuGraphInstantiateWithFlags(&pge, pg, 0));
        CHECK(api.cuGraphLaunch(pge, s1));
        CHECK(api.cuGraphLaunch(pge, s1));
        CHECK(api.cuStreamSynchronize(s1));

        int gc_ok = 1;
        for (uint32_t i = 0; i < gcnt; i++) {
            uint32_t a = (i * 2654435761u) ^ gseed;
            uint32_t b = (a ^ gxor) + gadd;
            uint32_t exp = (a + b) ^ gbias;
            if (h_gc[i] != exp) {
                gc_ok = 0;
                break;
            }
        }
        graph_child_node_ok = gc_ok;
        graph_child_node_dig = fnv1a_64(h_gc, gbytes);

        api.cuGraphExecDestroy(pge);
        api.cuGraphDestroy(pg);
        api.cuGraphDestroy(cg);
        free(h_gc);
        api.cuMemFree(dc); api.cuMemFree(db); api.cuMemFree(da);
    }

    /* 14. Dual-process simultaneous CUDA + UVM compute */
    int mp_concurrent_ok = 0;
    uint64_t mp_concurrent_dig = 0;
    if (conc_pid > 0) {
        uint8_t go = 1;
        const uint32_t cnt = 1u << 18; /* 1 MiB */
        const size_t bytes = (size_t)cnt * sizeof(uint32_t);
        CUdeviceptr d_a = 0, d_u = 0;
        CHECK(api.cuMemAlloc(&d_a, bytes));
        CHECK(api.cuMemAllocManaged(&d_u, bytes, CU_MEM_ATTACH_GLOBAL));
        uint32_t *h_par = must_malloc(bytes);
        uint64_t p_acc = 14695981039346656037ULL;
        int p_ok = 1;

        if (write(conc_p2c[1], &go, 1) != 1) p_ok = 0;
        for (uint32_t iter = 0; iter < 4 && p_ok; iter++) {
            uint32_t seed = 0x62600000u + iter;
            uint32_t xor_m = 0x2468ACE0u ^ iter, add_v = 99u + iter;
            void *p1[] = {&d_a, (void *)&cnt, &seed};
            void *p2[] = {&d_a, &d_u, (void *)&cnt, &xor_m, &add_v};
            CHECK(api.cuLaunchKernel(fn_fill, cnt / 256u, 1, 1, 256, 1, 1, 0, s2, p1, NULL));
            CHECK(api.cuLaunchKernel(fn_xform, cnt / 256u, 1, 1, 256, 1, 1, 0, s2, p2, NULL));
            CHECK(api.cuMemcpyDtoHAsync(h_par, d_u, bytes, s2));
            CHECK(api.cuStreamSynchronize(s2));
            for (uint32_t i = 0; i < cnt; i++) {
                uint32_t exp = (((i * 2654435761u) ^ seed) ^ xor_m) + add_v;
                if (h_par[i] != exp) {
                    p_ok = 0;
                    break;
                }
            }
            p_acc ^= fnv1a_64(h_par, bytes);
            p_acc *= 1099511628211ULL;
        }

        MpConcResult cres = {0, 0};
        ssize_t got_r = read(conc_c2p[0], &cres, sizeof(cres));
        int cst = 0;
        waitpid(conc_pid, &cst, 0);
        close(conc_p2c[1]);
        close(conc_c2p[0]);
        if (got_r == (ssize_t)sizeof(cres) && WIFEXITED(cst) && WEXITSTATUS(cst) == 0 &&
            cres.ok && p_ok && cres.digest != 0) {
            mp_concurrent_ok = 1;
            mp_concurrent_dig = p_acc ^ cres.digest;
        }
        free(h_par);
        api.cuMemFree(d_u);
        api.cuMemFree(d_a);
    }

    int passed = has_cublas && has_cublaslt && has_cufft && has_curand &&
                 cublas_broad_ok && cublaslt_broad_ok && cufft_broad_ok && curand_broad_ok &&
                 multistream_dag_ok && graph_broad_ok && vmm_broad_ok && mempool_ok &&
                 vmm_fd_ipc_ok && mp_chained_ipc_ok && mt_stress_ok &&
                 vram_highwater_ok && uvm_pingpong_ok && host_reg_ok &&
                 graph_child_node_ok && mp_concurrent_ok;

    printf("P4_EXTENDED_VRAM_INFO total_mib=%zu free_mib=%zu alloc_mib=%zu chunks=%zu\n",
           hw_total_bytes / (1024u * 1024u), hw_free_bytes / (1024u * 1024u),
           hw_alloc_bytes / (1024u * 1024u), hw_chunks_used);

    printf("{\"passed\":%s,\"cc\":\"%d.%d\",\"vmm_fd_supported\":%d,\"mempool_supported\":%d,"
           "\"cublas_broad_ok\":%s,\"cublas_int8_skipped\":%s,"
           "\"cublas_trans_digest\":\"0x%016llx\",\"cublas_dgemm_digest\":\"0x%016llx\","
           "\"cublas_blas12_digest\":\"0x%016llx\",\"cublas_int8_digest\":\"0x%016llx\","
           "\"cublaslt_broad_ok\":%s,\"cublaslt_algo_found\":%d,\"cublaslt_epilogue_digest\":\"0x%016llx\","
           "\"cufft_broad_ok\":%s,\"cufft_batched_digest\":\"0x%016llx\",\"cufft_3d_digest\":\"0x%016llx\","
           "\"cufft_r2c_digest\":\"0x%016llx\",\"cufft_z2z_digest\":\"0x%016llx\","
           "\"curand_broad_ok\":%s,\"curand_multi_digest\":\"0x%016llx\","
           "\"multistream_dag_ok\":%s,\"multistream_dag_digest\":\"0x%016llx\","
           "\"graph_broad_ok\":%s,\"graph_update_digest\":\"0x%016llx\",\"capture_dag_digest\":\"0x%016llx\","
           "\"vmm_broad_ok\":%s,\"vmm_remap_digest\":\"0x%016llx\","
           "\"mempool_ok\":%s,\"mempool_digest\":\"0x%016llx\","
           "\"vmm_fd_ipc_ok\":%s,\"vmm_fd_ipc_digest\":\"0x%016llx\","
           "\"mp_chained_ipc_ok\":%s,\"mp_chained_ipc_digest\":\"0x%016llx\","
           "\"mt_stress_ok\":%s,\"mt_stress_digest\":\"0x%016llx\","
           "\"vram_highwater_ok\":%s,\"vram_highwater_digest\":\"0x%016llx\","
           "\"uvm_pingpong_ok\":%s,\"uvm_pingpong_digest\":\"0x%016llx\","
           "\"host_reg_ok\":%s,\"host_reg_digest\":\"0x%016llx\","
           "\"graph_child_node_ok\":%s,\"graph_child_node_digest\":\"0x%016llx\","
           "\"mp_concurrent_ok\":%s,\"mp_concurrent_digest\":\"0x%016llx\"}\n",
           passed ? "true" : "false", maj, min, attr_fd, attr_pool,
           cublas_broad_ok ? "true" : "false", cublas_int8_skipped ? "true" : "false",
           (unsigned long long)cublas_trans_dig, (unsigned long long)cublas_dgemm_dig,
           (unsigned long long)cublas_blas12_dig, (unsigned long long)cublas_int8_dig,
           cublaslt_broad_ok ? "true" : "false", cublaslt_algo_found,
           (unsigned long long)cublaslt_epilogue_dig,
           cufft_broad_ok ? "true" : "false",
           (unsigned long long)cufft_batched_dig, (unsigned long long)cufft_3d_dig,
           (unsigned long long)cufft_r2c_dig, (unsigned long long)cufft_z2z_dig,
           curand_broad_ok ? "true" : "false", (unsigned long long)curand_multi_dig,
           multistream_dag_ok ? "true" : "false", (unsigned long long)multistream_dag_dig,
           graph_broad_ok ? "true" : "false",
           (unsigned long long)graph_update_dig, (unsigned long long)capture_dag_dig,
           vmm_broad_ok ? "true" : "false", (unsigned long long)vmm_remap_dig,
           mempool_ok ? "true" : "false", (unsigned long long)mempool_dig,
           vmm_fd_ipc_ok ? "true" : "false", (unsigned long long)vmm_fd_ipc_dig,
           mp_chained_ipc_ok ? "true" : "false", (unsigned long long)mp_chained_ipc_dig,
           mt_stress_ok ? "true" : "false", (unsigned long long)mt_stress_dig,
           vram_highwater_ok ? "true" : "false", (unsigned long long)vram_highwater_dig,
           uvm_pingpong_ok ? "true" : "false", (unsigned long long)uvm_pingpong_dig,
           host_reg_ok ? "true" : "false", (unsigned long long)host_reg_dig,
           graph_child_node_ok ? "true" : "false", (unsigned long long)graph_child_node_dig,
           mp_concurrent_ok ? "true" : "false", (unsigned long long)mp_concurrent_dig);

    api.cuStreamDestroy(s3);
    api.cuStreamDestroy(s2);
    api.cuStreamDestroy(s1);
    api.cuModuleUnload(mod);
    free(ptx);
    api.cuCtxDestroy(ctx);
    return passed ? 0 : 1;
}
