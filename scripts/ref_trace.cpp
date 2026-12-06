#include "ggml-backend.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    (void)user_data;
    const char* n = t->name;
    bool want =
        strcmp(n, "model.input_embed") == 0 ||
        strcmp(n, "ple_embd") == 0 ||
        strcmp(n, "ple_gate-1") == 0 ||
        strcmp(n, "ple_conv_out-1") == 0 ||
        strcmp(n, "hc_mixed-0") == 0 ||
        strcmp(n, "linear_attn_out-0") == 0 ||
        strcmp(n, "ffn_moe_out-0") == 0 ||
        strcmp(n, "ffn_out-0") == 0 ||
        strcmp(n, "l_last-0") == 0 ||
        strcmp(n, "l_last-1") == 0 ||
        strcmp(n, "l_last-2") == 0 ||
        strcmp(n, "attn_output-3") == 0 ||
        strcmp(n, "l_last-3") == 0 ||
        strcmp(n, "l_last-22") == 0 ||
        strcmp(n, "l_last-39") == 0 ||
        strcmp(n, "result_norm") == 0;
    if (ask) return want;
    if (!want || t->type != GGML_TYPE_F32) return true;
    size_t ne = ggml_nelements(t);
    std::vector<float> buf(ne);
    ggml_backend_tensor_get(t, buf.data(), 0, ne * sizeof(float));
    double ss = 0.0;
    for (float v : buf) ss += (double)v * (double)v;
    // Also L2 of last token slice (ne0 elements or ne0*ne1 if 3d)
    size_t tok_elems = (t->ne[2] > 1) ? (size_t)(t->ne[0] * t->ne[1]) : (size_t)t->ne[0];
    if (tok_elems > ne) tok_elems = ne;
    size_t last_off = ne - tok_elems;
    double ss_last = 0.0;
    for (size_t i = last_off; i < ne; ++i) ss_last += (double)buf[i] * (double)buf[i];
    printf("CB %-20s shape=[%lld,%lld,%lld] L2_all=%9.4f L2_last=%9.4f last[0..4]=[%.4f, %.4f, %.4f, %.4f]\n",
        n, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
        sqrt(ss), sqrt(ss_last),
        buf[last_off], buf[last_off+1], buf[last_off+2], buf[last_off+3]);
    return true;
}

int main(int argc, char** argv) {
    ggml_backend_load_all_from_path("/home/slewis/.unsloth/llama.cpp/build/bin");
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    float split[2] = {48.0f, 52.0f};
    mparams.tensor_split = split;
    llama_model* model = llama_model_load_from_file(argv[1], mparams);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.cb_eval = trace_cb;
    llama_context* ctx = llama_init_from_model(model, cparams);
    const char* prompt = "The capital of France is";
    std::vector<llama_token> toks(64);
    int nt = llama_tokenize(vocab, prompt, strlen(prompt), toks.data(), toks.size(), false, true);
    toks.resize(nt);
    llama_batch batch = llama_batch_get_one(toks.data(), toks.size());
    llama_decode(ctx, batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
