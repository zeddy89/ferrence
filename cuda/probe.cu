#include "ferrence_cuda.h"
#include <cuda_runtime.h>
#include <string.h>

extern "C" {

int fc_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess) ? count : -((int)err);
}

int fc_device_info(int dev, FerrenceDeviceInfo* out) {
    if (!out) return -1;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) return (int)err;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return (int)err;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    memset(out, 0, sizeof(*out));
    out->device_id = dev;
    strncpy(out->name, prop.name, sizeof(out->name) - 1);
    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    out->multi_processor_count = prop.multiProcessorCount;
    out->total_mem_bytes = total_b;
    out->free_mem_bytes = free_b;
    out->l2_cache_bytes = (size_t)prop.l2CacheSize;
    out->persisting_l2_max_bytes = (size_t)prop.persistingL2CacheMaxSize;
    return 0;
}

int fc_set_device(int dev) { return (int)cudaSetDevice(dev); }
int fc_malloc(void** ptr, size_t bytes) { return (int)cudaMalloc(ptr, bytes); }
int fc_free(void* ptr) { return (int)cudaFree(ptr); }
int fc_malloc_host(void** ptr, size_t bytes) { return (int)cudaMallocHost(ptr, bytes); }
int fc_free_host(void* ptr) { return (int)cudaFreeHost(ptr); }
int fc_memcpy_h2d(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
int fc_memcpy_d2h(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
int fc_memcpy_d2d(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice); }
int fc_memset(void* dst, int val, size_t bytes) { return (int)cudaMemset(dst, val, bytes); }
int fc_stream_create(void** stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *stream = (void*)s;
    return (int)err;
}
int fc_stream_destroy(void* stream) { return (int)cudaStreamDestroy((cudaStream_t)stream); }
int fc_stream_sync(void* stream) { return (int)cudaStreamSynchronize((cudaStream_t)stream); }
int fc_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
}
int fc_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
}
int fc_memset_async(void* dst, int val, size_t bytes, void* stream) {
    return (int)cudaMemsetAsync(dst, val, bytes, (cudaStream_t)stream);
}
int fc_device_sync(void) { return (int)cudaDeviceSynchronize(); }
const char* fc_last_error_string(void) { return cudaGetErrorString(cudaGetLastError()); }


int fc_event_create(void** ev) {
    cudaEvent_t e = nullptr;
    cudaError_t err = cudaEventCreate(&e);
    *ev = (void*)e;
    return (int)err;
}
int fc_event_destroy(void* ev) { return (int)cudaEventDestroy((cudaEvent_t)ev); }
int fc_event_record(void* ev, void* stream) { return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream); }
int fc_stream_wait_event(void* stream, void* ev) { return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)ev, 0); }
int fc_event_sync(void* ev) { return (int)cudaEventSynchronize((cudaEvent_t)ev); }
float fc_event_elapsed_ms(void* start, void* end) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, (cudaEvent_t)start, (cudaEvent_t)end);
    return ms;
}


int fc_set_l2_persist(int dev, void* stream, void* base_ptr, size_t num_bytes) {
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) return (int)err;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return (int)err;
    size_t cap = (size_t)prop.persistingL2CacheMaxSize;
    size_t pin_bytes = num_bytes < cap ? num_bytes : cap;
    if (pin_bytes == 0) {
        if (stream != nullptr) {
            cudaStreamAttrValue attr = {};
            attr.accessPolicyWindow.base_ptr = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            (void)cudaStreamSetAttribute((cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        (void)cudaCtxResetPersistingL2Cache();
        return 0;
    }
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
    if (err != cudaSuccess) return (int)err;

    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    err = cudaStreamSetAttribute((cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    return (int)err;
}

int fc_stream_begin_capture(void* stream) {
    return (int)cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeRelaxed);
}

int fc_stream_end_capture(void* stream, void** graph_exec_out) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess) return (int)err;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return (int)err;
    *graph_exec_out = (void*)exec;
    return 0;
}

int fc_graph_launch(void* graph_exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream);
}

int fc_graph_exec_destroy(void* graph_exec) {
    if (!graph_exec) return 0;
    return (int)cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

} // extern "C"
