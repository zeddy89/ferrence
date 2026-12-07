// Standalone persistent Vision Encoder helper for Ferrence.
// Loads ONLY vocab_only text GGUF header + mmproj GGUF via llama.cpp's libmtmd.so
// on AMD Strix Halo (ROCm/HIP, or CPU fallback) using 0 bytes of RTX 4080 VRAM!
//
// Binary stdin/stdout protocol:
//   Startup: stdout emits magic u32 0x46564953 ("FVIS"), u32 n_embd, u32 use_mrope
//   Loop:
//     Request:  u32 img_len (0 = clean exit), u8[img_len] raw PNG/JPEG/WebP/BMP bytes
//     Response: u32 status (0=ok, 1=err), u32 n_tokens, u32 n_embd, u32 n_pos,
//               u32 use_mrope, i32 rel_tyx[n_tokens * 3], f32 embd[n_tokens * n_embd]

#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void quiet_log(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "[ferrence-vision] %s", text);
        std::fflush(stderr);
    }
}

static bool read_exact(void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(p + got, 1, n - got, stdin);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static bool write_exact(const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t sent = 0;
    while (sent < n) {
        size_t w = std::fwrite(p + sent, 1, n - sent, stdout);
        if (w == 0) return false;
        sent += w;
    }
    return true;
}

static void write_err() {
    uint32_t hdr[5] = { 1u, 0u, 0u, 0u, 0u };
    write_exact(hdr, sizeof(hdr));
    std::fflush(stdout);
}

static uint32_t read_mmproj_proj_dim(const char * mmproj_path) {
    gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
    gguf_context * g = gguf_init_from_file(mmproj_path, gp);
    if (!g) return 0;
    uint32_t dim = 0;
    const char * keys[] = {
        "clip.vision.projection_dim",
        "clip.projection_dim",
    };
    for (const char * k : keys) {
        int64_t idx = gguf_find_key(g, k);
        if (idx >= 0) {
            enum gguf_type t = gguf_get_kv_type(g, idx);
            if (t == GGUF_TYPE_UINT32)      dim = gguf_get_val_u32(g, idx);
            else if (t == GGUF_TYPE_INT32)  dim = (uint32_t) gguf_get_val_i32(g, idx);
            else if (t == GGUF_TYPE_UINT64) dim = (uint32_t) gguf_get_val_u64(g, idx);
            if (dim > 0) break;
        }
    }
    gguf_free(g);
    return dim;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <text_model.gguf> <mmproj.gguf> [--cpu]\n", argv[0]);
        return 2;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    bool use_gpu = true;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu") == 0) use_gpu = false;
    }

    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    // Disable Vulkan device enumeration so NVIDIA RTX 4080 is never even opened (0 MiB RTX 4080 VRAM).
    setenv("GGML_VK_VISIBLE_DEVICES", "", 1);
    llama_backend_init();

    // Load vocab + metadata only (0 GPU memory, ~10ms).
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "[ferrence-vision] failed to load vocab_only model: %s\n", model_path);
        return 3;
    }

    uint32_t n_embd = read_mmproj_proj_dim(mmproj_path);
    if (n_embd == 0) {
        n_embd = (uint32_t) llama_model_n_embd_inp(model);
    }
    if (n_embd == 0) {
        std::fprintf(stderr, "[ferrence-vision] failed to determine projection_dim from %s\n", mmproj_path);
        llama_model_free(model);
        return 3;
    }

    mtmd_context_params cparams = mtmd_context_params_default();
    cparams.use_gpu = use_gpu;
    cparams.n_threads = 8;
    cparams.warmup = false;
    cparams.print_timings = false;

    // Explicitly pick AMD ROCm/HIP device so we NEVER allocate on NVIDIA RTX 4080!
    if (use_gpu) {
        ggml_backend_dev_t chosen = nullptr;
        size_t ndev = ggml_backend_dev_count();
        for (size_t i = 0; i < ndev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char * dname = ggml_backend_dev_name(dev);
            const char * ddesc = ggml_backend_dev_description(dev);
            if (dname && (std::strstr(dname, "ROCm") || std::strstr(dname, "HIP") ||
                          (ddesc && (std::strstr(ddesc, "Radeon") || std::strstr(ddesc, "AMD"))))) {
                chosen = dev;
                std::fprintf(stderr, "[ferrence-vision] selected Strix Halo GPU: %s (%s)\n", dname, ddesc ? ddesc : "");
                break;
            }
        }
        if (chosen) {
            cparams.device = chosen;
        } else {
            std::fprintf(stderr, "[ferrence-vision] no ROCm/AMD device found, falling back to CPU\n");
            cparams.use_gpu = false;
        }
    }

    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, cparams);
    if (!mctx) {
        std::fprintf(stderr, "[ferrence-vision] failed to load mmproj: %s\n", mmproj_path);
        llama_model_free(model);
        return 4;
    }
    const uint32_t use_mrope = mtmd_decode_use_mrope(mctx) ? 1u : 0u;
    const uint32_t non_causal = mtmd_decode_use_non_causal(mctx, nullptr) ? 1u : 0u;
    std::fprintf(stderr, "[ferrence-vision] READY n_embd=%u use_mrope=%u non_causal=%u\n", n_embd, use_mrope, non_causal);
    std::fflush(stderr);

    // Emit ready handshake
    uint32_t hello[3] = { 0x46564953u, n_embd, use_mrope };
    if (!write_exact(hello, sizeof(hello))) {
        mtmd_free(mctx);
        llama_model_free(model);
        return 0;
    }
    std::fflush(stdout);

    const std::string marker = mtmd_default_marker();
    mtmd_input_text inp_text;
    inp_text.text          = marker.c_str();
    inp_text.text_len      = marker.size();
    inp_text.add_special   = false;
    inp_text.parse_special = true;

    std::vector<uint8_t> img_buf;
    std::vector<int32_t> rel_tyx;

    while (true) {
        uint32_t img_len = 0;
        if (!read_exact(&img_len, sizeof(img_len))) break;
        if (img_len == 0) break;
        if (img_len > 64u * 1024u * 1024u) {
            write_err();
            break;
        }
        img_buf.resize(img_len);
        if (!read_exact(img_buf.data(), img_len)) break;

        mtmd_helper_init_opt hopt = mtmd_helper_init_opt_default();
        mtmd_helper_bitmap_wrapper bmp_w = mtmd_helper_bitmap_init_from_buf(mctx, img_buf.data(), img_buf.size(), false, hopt);
        if (!bmp_w.bitmap) {
            std::fprintf(stderr, "[ferrence-vision] failed to decode image (%u bytes)\n", img_len);
            write_err();
            continue;
        }
        const mtmd_bitmap * bmps[1] = { bmp_w.bitmap };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        int32_t trc = mtmd_tokenize(mctx, chunks, &inp_text, bmps, 1);
        mtmd_bitmap_free(bmp_w.bitmap);
        if (trc != 0) {
            std::fprintf(stderr, "[ferrence-vision] mtmd_tokenize failed rc=%d\n", trc);
            mtmd_input_chunks_free(chunks);
            write_err();
            continue;
        }

        const mtmd_input_chunk * img_chunk = nullptr;
        size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_chunk = c;
                break;
            }
        }
        if (!img_chunk) {
            std::fprintf(stderr, "[ferrence-vision] no image chunk produced\n");
            mtmd_input_chunks_free(chunks);
            write_err();
            continue;
        }

        if (mtmd_encode_chunk(mctx, img_chunk) != 0) {
            std::fprintf(stderr, "[ferrence-vision] mtmd_encode_chunk failed\n");
            mtmd_input_chunks_free(chunks);
            write_err();
            continue;
        }

        const float * embd = mtmd_get_output_embd(mctx);
        const uint32_t n_tokens = (uint32_t) mtmd_input_chunk_get_n_tokens(img_chunk);
        const uint32_t n_pos    = (uint32_t) mtmd_input_chunk_get_n_pos(img_chunk);
        const mtmd_image_tokens * itoks = mtmd_input_chunk_get_tokens_image(img_chunk);

        rel_tyx.resize((size_t)n_tokens * 3);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(itoks, 0, i);
            rel_tyx[(size_t)i * 3 + 0] = (int32_t) p.t;
            rel_tyx[(size_t)i * 3 + 1] = (int32_t) p.y;
            rel_tyx[(size_t)i * 3 + 2] = (int32_t) p.x;
        }

        uint32_t hdr[5] = { 0u, n_tokens, n_embd, n_pos, use_mrope };
        bool ok = write_exact(hdr, sizeof(hdr))
               && write_exact(rel_tyx.data(), rel_tyx.size() * sizeof(int32_t))
               && write_exact(embd, (size_t)n_tokens * n_embd * sizeof(float));
        mtmd_input_chunks_free(chunks);
        std::fflush(stdout);
        if (!ok) break;
    }

    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
