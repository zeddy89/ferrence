#include "ferrence_cuda.h"
#include <hip/hip_runtime.h>
#include <string.h>

extern "C" {

int fc_device_count(void) {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    return (err == hipSuccess) ? count : -((int)err);
}

int fc_device_info(int dev, FerrenceDeviceInfo* out) {
    if (!out) return -1;
    hipError_t err = hipSetDevice(dev);
    if (err != hipSuccess) return (int)err;
    hipDeviceProp_t prop;
    err = hipGetDeviceProperties(&prop, dev);
    if (err != hipSuccess) return (int)err;
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    memset(out, 0, sizeof(*out));
    out->device_id = dev;
    strncpy(out->name, prop.name, sizeof(out->name) - 1);
    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    out->multi_processor_count = prop.multiProcessorCount;
    out->total_mem_bytes = total_b;
    out->free_mem_bytes = free_b;
    out->l2_cache_bytes = (size_t)prop.l2CacheSize;
    out->persisting_l2_max_bytes = 0; // AMD Strix Halo uses 32 MiB MALL (managed via nontemporal loads)
    return 0;
}

int fc_set_device(int dev) { return (int)hipSetDevice(dev); }
int fc_malloc(void** ptr, size_t bytes) { return (int)hipMalloc(ptr, bytes); }
int fc_free(void* ptr) { return (int)hipFree(ptr); }
int fc_malloc_host(void** ptr, size_t bytes) { return (int)hipHostMalloc(ptr, bytes, hipHostMallocDefault); }
int fc_free_host(void* ptr) { return (int)hipHostFree(ptr); }
static void* g_hip_h2d_stage = nullptr;
static constexpr size_t FC_HIP_STAGE_BYTES = 16ULL * 1024 * 1024;
int fc_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes <= 256 * 1024) {
        return (int)hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    }
    if (!g_hip_h2d_stage) {
        hipError_t se = hipHostMalloc(&g_hip_h2d_stage, FC_HIP_STAGE_BYTES, hipHostMallocDefault);
        if (se != hipSuccess) return (int)hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    }
    const uint8_t* sp = (const uint8_t*)src;
    uint8_t* dp = (uint8_t*)dst;
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = bytes - off;
        if (chunk > FC_HIP_STAGE_BYTES) chunk = FC_HIP_STAGE_BYTES;
        __builtin_memcpy(g_hip_h2d_stage, sp + off, chunk);
        hipError_t e = hipMemcpy(dp + off, g_hip_h2d_stage, chunk, hipMemcpyHostToDevice);
        if (e != hipSuccess) return (int)e;
        off += chunk;
    }
    return 0;
}
int fc_memcpy_d2h(void* dst, const void* src, size_t bytes) { return (int)hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost); }
int fc_memcpy_d2d(void* dst, const void* src, size_t bytes) { return (int)hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice); }
int fc_memset(void* dst, int val, size_t bytes) { return (int)hipMemset(dst, val, bytes); }

int fc_stream_create(void** stream) {
    hipStream_t s = nullptr;
    hipError_t err = hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    *stream = (void*)s;
    return (int)err;
}
int fc_stream_destroy(void* stream) { return (int)hipStreamDestroy((hipStream_t)stream); }
int fc_stream_sync(void* stream) { return (int)hipStreamSynchronize((hipStream_t)stream); }
int fc_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, (hipStream_t)stream);
}
int fc_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, (hipStream_t)stream);
}
int fc_memset_async(void* dst, int val, size_t bytes, void* stream) {
    return (int)hipMemsetAsync(dst, val, bytes, (hipStream_t)stream);
}
int fc_device_sync(void) { return (int)hipDeviceSynchronize(); }
const char* fc_last_error_string(void) { return hipGetErrorString(hipGetLastError()); }

int fc_event_create(void** ev) {
    hipEvent_t e = nullptr;
    hipError_t err = hipEventCreate(&e);
    *ev = (void*)e;
    return (int)err;
}
int fc_event_destroy(void* ev) { return (int)hipEventDestroy((hipEvent_t)ev); }
int fc_event_record(void* ev, void* stream) { return (int)hipEventRecord((hipEvent_t)ev, (hipStream_t)stream); }
int fc_stream_wait_event(void* stream, void* ev) { return (int)hipStreamWaitEvent((hipStream_t)stream, (hipEvent_t)ev, 0); }
int fc_event_sync(void* ev) { return (int)hipEventSynchronize((hipEvent_t)ev); }
float fc_event_elapsed_ms(void* start, void* end) {
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, (hipEvent_t)start, (hipEvent_t)end);
    return ms;
}

int fc_set_l2_persist(int dev, void* stream, void* base_ptr, size_t num_bytes) {
    (void)dev; (void)stream; (void)base_ptr; (void)num_bytes;
    return 0; // Handled via MALL cache streaming hints on RDNA 3.5
}

int fc_stream_begin_capture(void* stream) {
    return (int)hipStreamBeginCapture((hipStream_t)stream, hipStreamCaptureModeRelaxed);
}

int fc_stream_end_capture(void* stream, void** graph_exec_out) {
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture((hipStream_t)stream, &graph);
    if (err != hipSuccess) return (int)err;
    hipGraphExec_t exec = nullptr;
    err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (err != hipSuccess) return (int)err;
    *graph_exec_out = (void*)exec;
    return 0;
}

int fc_graph_launch(void* graph_exec, void* stream) {
    return (int)hipGraphLaunch((hipGraphExec_t)graph_exec, (hipStream_t)stream);
}

int fc_graph_exec_destroy(void* graph_exec) {
    if (!graph_exec) return 0;
    return (int)hipGraphExecDestroy((hipGraphExec_t)graph_exec);
}


int fc_device_is_integrated(int dev) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return 0;
    return prop.integrated ? 1 : 0;
}

int fc_mem_info(int dev, size_t* free_b, size_t* total_b) {
    int prev = 0;
    (void)hipGetDevice(&prev);
    hipError_t err = hipSetDevice(dev);
    if (err != hipSuccess) return (int)err;
    err = hipMemGetInfo(free_b, total_b);
    (void)hipSetDevice(prev);
    return (int)err;
}

int fc_host_register_mapped(void* ptr, size_t bytes) {
    return (int)hipHostRegister(ptr, bytes, hipHostRegisterPortable | hipHostRegisterMapped);
}

int fc_host_get_device_pointer(void** out_dev, void* host_ptr) {
    return (int)hipHostGetDevicePointer(out_dev, host_ptr, 0);
}

int fc_host_unregister(void* ptr) {
    return (int)hipHostUnregister(ptr);
}

int fc_malloc_host_coherent(void** ptr, size_t bytes) {
    return (int)hipHostMalloc(ptr, bytes, hipHostMallocMapped | hipHostMallocCoherent);
}

int fc_stream_query(void* stream) {
    hipError_t e = hipStreamQuery((hipStream_t)stream);
    if (e == hipSuccess || e == hipErrorNotReady) return 0;
    return (int)e;
}

} // extern "C"
