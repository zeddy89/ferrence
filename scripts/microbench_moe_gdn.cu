#include "ferrence_cuda.h"
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    for (int dev : {1, 0}) {
        cudaSetDevice(dev);
        cudaStream_t s; cudaStreamCreate(&s);
        void *wg, *wu, *wd, *ws_g, *ws_u, *ws_d;
        float *x, *h, *sh, *so, *sgw, *y, *ew, *qkv, *gate, *beta, *st, *gout;
        int32_t *eids;
        cudaMalloc(&wg, 160ULL*1024*1024);
        cudaMalloc(&wu, 160ULL*1024*1024);
        cudaMalloc(&wd, 190ULL*1024*1024);
        cudaMalloc(&ws_g, 2*1024*1024);
        cudaMalloc(&ws_u, 2*1024*1024);
        cudaMalloc(&ws_d, 2*1024*1024);
        cudaMalloc(&x, 8192*4); cudaMalloc(&h, 8*512*4); cudaMalloc(&sh, 512*4);
        cudaMalloc(&so, 2048*4); cudaMalloc(&sgw, 2048*4); cudaMalloc(&y, 2048*4);
        cudaMalloc(&ew, 8*4); cudaMalloc(&eids, 8*4);
        cudaMalloc(&qkv, 8192*4); cudaMalloc(&gate, 32*4); cudaMalloc(&beta, 32*4);
        cudaMalloc(&st, 32*128*128*4); cudaMalloc(&gout, 4096*4);
        int32_t host_ids[8] = {0, 31, 63, 95, 127, 159, 191, 223};
        cudaMemcpy(eids, host_ids, 32, cudaMemcpyHostToDevice);
        cudaMemset(x, 0, 8192*4); cudaMemset(h, 0, 8*512*4); cudaMemset(st, 0, 32*128*128*4);

        auto run = [&](const char* name, double bytes, int iters, auto fn) {
            for (int i = 0; i < 10; ++i) fn();
            cudaStreamSynchronize(s);
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            double us = (ms * 1000.0) / iters;
            printf("  GPU%d %-28s %7.2f us  (%6.1f GB/s)\n", dev, name, us, (bytes/1e9)/(us/1e6));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        };
        printf("=== GPU %d MoE & GDN MICROBENCH ===\n", dev);
        run("moe_gate_up (Q4_K, 8 exp)", 8.0*512*8*144*2, 200, [&]{ fc_moe_gate_up_swiglu(wg, 12, wu, 12, x, eids, h, 1, 8, 512, 2048, s); });
        run("moe_down_comb (Q5_K, 8 exp)", 8.0*2048*2*176, 200, [&]{ fc_moe_down_combine(wd, 13, h, eids, ew, so, sgw, x, y, 1, 8, 2048, 512, 2048, s); });
        run("shexp_gate_up (Q8_0)", 512.0*64*34*2, 400, [&]{ fc_dense_gate_up_swiglu(ws_g, 8, ws_u, 8, x, sh, 1, 512, 2048, s); });
        run("shexp_down (Q8_0)", 2048.0*16*34, 400, [&]{ fc_gemv(ws_d, 8, sh, so, 1, 2048, 512, s); });
        run("gdn_recurrence (state R+W)", 32.0*128*128*4*2, 400, [&]{ fc_gdn_recurrence(qkv, gate, beta, st, gout, 1, 16, 32, 128, s); });
        run("hc_down Split-K (Q8_0)", 260.0*256*34, 400, [&]{ fc_gemv(wg, 8, x, y, 1, 260, 8192, s); });
        run("hc_up_pre_mix (Q8_0)", 8192.0*8*34, 400, [&]{ fc_hc_up_pre_mix(wg, 8, x, x, y, 1, 2048, 4, 256, s); });

        cudaFree(wg); cudaFree(wu); cudaFree(wd); cudaFree(ws_g); cudaFree(ws_u); cudaFree(ws_d);
        cudaFree(x); cudaFree(h); cudaFree(sh); cudaFree(so); cudaFree(sgw); cudaFree(y);
        cudaFree(ew); cudaFree(eids); cudaFree(qkv); cudaFree(gate); cudaFree(beta); cudaFree(st); cudaFree(gout);
        cudaStreamDestroy(s);
    }
    return 0;
}
