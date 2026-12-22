// llama.cpp reference for the tiny test models (docs/testing-strategy.md §3.13): raw logits and
// greedy tokens from llama.cpp's CPU backend at the reference commit, through the public C API
// (`llama.h`). Built and run by tools/reference/gen_llm_tiny.py; not part of Polypous.
//
// Why this gives the logits before sampling: `llama_get_logits_ith` returns the rows of the
// model's output tensor (`result_output`, the `lm_head` matmul) as computed by `llama_process`.
// Sampling is a separate API (`llama_sampler_*`) that this program never calls: the greedy token
// is the argmax of those rows, computed here (ties to the lowest id).
//
// Usage: llamacpp_logits MODEL.gguf THREADS N_PREDICT PROMPTS.txt OUT.bin [N_CTX]
//   N_CTX: the context size of every prompt's context (default: the prompt's length + N_PREDICT,
//     what gen_llm_tiny.py uses; gen_llama3_8b_ref.py passes the exit check's 512, §3.16).
//   PROMPTS.txt: one prompt per line, `<text as UTF-8 hex> <id> <id> ...` (the ids include BOS).
//   OUT.bin (little-endian), per prompt in input order:
//     i32 n_prompt, i32 n_vocab, i32 n_tokenized, i32 tokenized[n_tokenized]
//       (llama.cpp's own tokenization of the text, add_special = true, parse_special = false),
//     f32 prompt_logits[n_prompt][n_vocab] (every prompt position, one prefill call),
//     i32 tokens[N_PREDICT] (greedy), f32 step_logits[N_PREDICT][n_vocab]
//       (row 0 is the last prompt position, row k > 0 the decode step that fed tokens[k - 1]).
// The model is decoded with the ids from the file, not with llama.cpp's tokenization; the
// generator compares the two separately. End-of-generation tokens are not special: the program
// always generates N_PREDICT tokens.

#include "llama.h"

#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static bool decode_hex(const std::string & hex, std::string & out) {
    if (hex.size() % 2 != 0) {
        return false;
    }
    out.clear();
    for (size_t i = 0; i < hex.size(); i += 2) {
        char * end = nullptr;
        const std::string byte = hex.substr(i, 2);
        const long v = strtol(byte.c_str(), &end, 16);
        if (end != byte.c_str() + 2) {
            return false;
        }
        out.push_back(static_cast<char>(v));
    }
    return true;
}

static void write_i32(FILE * f, int32_t v) { fwrite(&v, sizeof v, 1, f); }

static int32_t argmax(const float * row, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return best;
}

// Decodes `tokens` at positions pos_0, pos_0 + 1, ...; requests logits for every token if `all`,
// else for the last one only.
static bool decode(llama_context * ctx, llama_batch_ext * batch, const std::vector<llama_token> & tokens,
                   llama_pos pos_0, bool all) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + static_cast<llama_pos>(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
        if ((all || i + 1 == tokens.size()) && !llama_batch_ext_set_output_logits(batch, idx, true)) {
            return false;
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s MODEL.gguf THREADS N_PREDICT PROMPTS.txt OUT.bin [N_CTX]\n", argv[0]);
        return 2;
    }
    const int n_threads = atoi(argv[2]);
    const int n_predict = atoi(argv[3]);
    const int n_ctx_arg = argc == 7 ? atoi(argv[6]) : 0;  // 0: the prompt's length + N_PREDICT
    if (n_threads < 1 || n_predict < 1 || (argc == 7 && n_ctx_arg < 1)) {
        fprintf(stderr, "THREADS, N_PREDICT and N_CTX must be positive\n");
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    fprintf(stderr, "system_info: %s\n", llama_print_system_info());

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream in(argv[4]);
    FILE * out = fopen(argv[5], "wb");
    if (!in || out == nullptr) {
        fprintf(stderr, "cannot open the prompt or output file\n");
        return 1;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream fields(line);
        std::string hex, text;
        fields >> hex;
        if (!decode_hex(hex, text)) {
            fprintf(stderr, "bad prompt text\n");
            return 1;
        }
        std::vector<llama_token> prompt;
        for (long id; fields >> id;) {
            prompt.push_back(static_cast<llama_token>(id));
        }
        const int32_t n_prompt = static_cast<int32_t>(prompt.size());
        if (n_prompt == 0) {
            fprintf(stderr, "empty prompt\n");
            return 1;
        }

        std::vector<llama_token> tokenized(text.size() + 8);
        const int32_t n_tok = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokenized.data(),
                                             static_cast<int32_t>(tokenized.size()), true, false);
        if (n_tok < 0) {
            fprintf(stderr, "tokenization failed\n");
            return 1;
        }

        // One context per prompt: an empty KV cache, f16 K and V (llama.cpp's default, set
        // explicitly), no flash attention, the whole prompt in one ubatch.
        llama_context_params cparams = llama_context_default_params();
        if (n_ctx_arg != 0 && n_ctx_arg < n_prompt + n_predict) {
            fprintf(stderr, "N_CTX %d is smaller than the prompt (%d) and N_PREDICT\n", n_ctx_arg, n_prompt);
            return 1;
        }
        cparams.n_ctx = static_cast<uint32_t>(n_ctx_arg != 0 ? n_ctx_arg : n_prompt + n_predict);
        cparams.n_batch = static_cast<uint32_t>(n_prompt);
        cparams.n_ubatch = static_cast<uint32_t>(n_prompt);
        cparams.n_seq_max = 1;
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.type_k = GGML_TYPE_F16;
        cparams.type_v = GGML_TYPE_F16;
        cparams.no_perf = true;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ctx == nullptr) {
            fprintf(stderr, "cannot create a context\n");
            return 1;
        }
        llama_batch_ext * batch = llama_batch_ext_init(ctx);

        write_i32(out, n_prompt);
        write_i32(out, n_vocab);
        write_i32(out, n_tok);
        fwrite(tokenized.data(), sizeof(llama_token), static_cast<size_t>(n_tok), out);

        if (!decode(ctx, batch, prompt, 0, true)) {
            fprintf(stderr, "prefill failed\n");
            return 1;
        }
        std::vector<float> step_logits(static_cast<size_t>(n_predict) * n_vocab);
        std::vector<int32_t> tokens(n_predict);
        for (int32_t i = 0; i < n_prompt; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            if (row == nullptr) {
                fprintf(stderr, "no logits for prompt position %d\n", i);
                return 1;
            }
            fwrite(row, sizeof(float), static_cast<size_t>(n_vocab), out);
        }
        for (int k = 0; k < n_predict; ++k) {
            const float * row = llama_get_logits_ith(ctx, -1);
            if (row == nullptr) {
                fprintf(stderr, "no logits at step %d\n", k);
                return 1;
            }
            memcpy(&step_logits[static_cast<size_t>(k) * n_vocab], row, sizeof(float) * n_vocab);
            tokens[k] = argmax(row, n_vocab);
            if (k + 1 < n_predict && !decode(ctx, batch, {tokens[k]}, n_prompt + k, false)) {
                fprintf(stderr, "decode failed at step %d\n", k);
                return 1;
            }
        }
        fwrite(tokens.data(), sizeof(int32_t), tokens.size(), out);
        fwrite(step_logits.data(), sizeof(float), step_logits.size(), out);

        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    fclose(out);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
