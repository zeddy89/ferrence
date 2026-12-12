#include "ggml-backend.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static bool write_logits(const char* path, const float* logits, size_t count) {
    // Validate the opened file before truncating it, including on repeat runs.
    const int fd = open(path, O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
    if (fd < 0) { perror(path); return false; }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1) {
        fprintf(stderr, "Expected a private, singly linked regular file at %s\n", path);
        close(fd);
        return false;
    }
    if (fchmod(fd, 0600) != 0 || ftruncate(fd, 0) != 0) {
        perror(path);
        close(fd);
        return false;
    }
    FILE* f = fdopen(fd, "wb");
    if (!f) { perror(path); close(fd); return false; }
    const bool written = fwrite(logits, sizeof(float), count, f) == count;
    if (fclose(f) != 0 || !written) {
        fprintf(stderr, "Failed to write logits to %s\n", path);
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: ref_logits <model> <prompt> <out.bin> [n_gen]\n"); return 1; }
    const char* mpath = argv[1];
    const char* prompt = argv[2];
    const char* outpath = argv[3];
    int n_gen = argc > 4 ? atoi(argv[4]) : 32;

    ggml_backend_load_all_from_path("/home/slewis/.unsloth/llama.cpp/build/bin");
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    float split[2] = {48.0f, 52.0f};
    mparams.tensor_split = split;
    llama_model* model = llama_model_load_from_file(mpath, mparams);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    llama_context* ctx = llama_init_from_model(model, cparams);

    std::vector<llama_token> toks(1024);
    int nt = llama_tokenize(vocab, prompt, strlen(prompt), toks.data(), toks.size(), false, true);
    toks.resize(nt);
    printf("REF tokens (%d):", nt);
    for (int t : toks) printf(" %d", t);
    printf("\n");

    llama_batch batch = llama_batch_get_one(toks.data(), toks.size());
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "prefill failed\n"); return 1; }

    int n_vocab = llama_vocab_n_tokens(vocab);
    const float* logits = llama_get_logits_ith(ctx, -1);
    if (!write_logits(outpath, logits, n_vocab)) return 1;

    std::vector<std::pair<float, int>> top;
    top.reserve(n_vocab);
    for (int i = 0; i < n_vocab; ++i) top.push_back({logits[i], i});
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](auto& a, auto& b){ return a.first > b.first; });
    printf("REF Top-5 logits:\n");
    for (int i = 0; i < 5; ++i) {
        char buf[128] = {0};
        llama_token_to_piece(vocab, top[i].second, buf, sizeof(buf) - 1, 0, true);
        printf("  id=%6d logit=%8.4f tok=\"%s\"\n", top[i].second, top[i].first, buf);
    }

    // Greedy generate n_gen tokens
    std::vector<int> gen;
    int next_tok = top[0].second;
    printf("REF Output: %s", prompt);
    for (int step = 0; step < n_gen; ++step) {
        gen.push_back(next_tok);
        char buf[128] = {0};
        llama_token_to_piece(vocab, next_tok, buf, sizeof(buf) - 1, 0, true);
        printf("%s", buf);
        if (next_tok == llama_vocab_eos(vocab)) break;
        if (step + 1 < n_gen) {
            llama_token t = next_tok;
            llama_batch b1 = llama_batch_get_one(&t, 1);
            if (llama_decode(ctx, b1) != 0) break;
            const float* l = llama_get_logits_ith(ctx, -1);
            next_tok = (int)(std::max_element(l, l + n_vocab) - l);
        }
    }
    printf("\nREF Generated IDs:");
    for (int id : gen) printf(" %d", id);
    printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
