// llama.cpp tokenizer reference for the tokenizer and chat-template fixtures
// (docs/testing-strategy.md §3.14): token ids from llama.cpp's `llama_vocab` at the reference commit,
// through the public C API (`llama.h`), with a vocabulary-only load (no weights). Built and run by
// tools/reference/gen_tokenizer.py; not part of Polypous.
//
// Why a program and not `llama-tokenize`: the generator makes thousands of calls per vocabulary,
// each with its own `add_special` and `parse_special` (the default content mode of pipelines.md
// §2.2.1 tokenizes the raw fragments of a rendered chat with `parse_special = false`), and it needs
// the vocabulary's token attributes after llama.cpp's own adjustments (EOG tokens forced to
// control, the Phi-3 strip attributes) to split the rendered text exactly as llama.cpp does. One
// process per vocabulary does all of it.
//
// Usage: llamacpp_tokenize VOCAB.gguf REQUESTS.json OUT.json
//   REQUESTS.json: {"requests": [{"text": "...", "add_special": bool, "parse_special": bool}
//                                 or {"detokenize": [id, ...]} or {"pieces": [id, ...]}, ...]}
//   OUT.json: {"n_vocab", "bos", "eos", "eot", "add_bos", "add_eos",
//              "special": [{"id", "text", "attr"}, ...]   tokens whose attribute has CONTROL,
//                                                          USER_DEFINED or UNKNOWN, in id order,
//              "eog": [id, ...],
//              "results": [...]}                            one per request, in order: the ids of a
//                                                          tokenize request; for "detokenize" the bytes
//                                                          of llama_detokenize(ids, remove_special =
//                                                          false, unparse_special = false) as hex; for
//                                                          "pieces" each id's llama_token_to_piece(id,
//                                                          lstrip = 0, special = false) as hex.
// Texts are UTF-8; the JSON reader rejects invalid UTF-8, which no request contains.

#include "llama.h"

#include <nlohmann/json.hpp>

#include <clocale>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static std::string hex(const char * p, size_t n) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & ids) {
    std::vector<char> buf(16 * ids.size() + 16);
    int32_t n = llama_detokenize(vocab, ids.data(), static_cast<int32_t>(ids.size()), buf.data(),
                                 static_cast<int32_t>(buf.size()), false, false);
    if (n < 0) {
        buf.resize(static_cast<size_t>(-n));
        n = llama_detokenize(vocab, ids.data(), static_cast<int32_t>(ids.size()), buf.data(),
                             static_cast<int32_t>(buf.size()), false, false);
    }
    return hex(buf.data(), static_cast<size_t>(n));
}

static std::string piece(const llama_vocab * vocab, llama_token id) {
    std::vector<char> buf(256);
    int32_t n = llama_token_to_piece(vocab, id, buf.data(), static_cast<int32_t>(buf.size()), 0, false);
    if (n < 0) {
        buf.resize(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, id, buf.data(), static_cast<int32_t>(buf.size()), 0, false);
    }
    return hex(buf.data(), static_cast<size_t>(n));
}

static bool tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special,
                     std::vector<llama_token> & out) {
    // llama.cpp's own bound (common_tokenize): at most one token per byte, plus BOS and EOS.
    out.assign(text.size() + 2, 0);
    const int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(),
                                     static_cast<int32_t>(out.size()), add_special, parse_special);
    if (n < 0) {
        return false;
    }
    out.resize(static_cast<size_t>(n));
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s VOCAB.gguf REQUESTS.json OUT.json\n", argv[0]);
        return 2;
    }
    std::setlocale(LC_ALL, "C");
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    json requests;
    {
        std::ifstream in(argv[2], std::ios::binary);
        if (!in) {
            fprintf(stderr, "error: cannot read %s\n", argv[2]);
            return 1;
        }
        requests = json::parse(in);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "error: cannot load the vocabulary of %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    json out;
    out["n_vocab"] = n_vocab;
    out["bos"] = llama_vocab_bos(vocab);
    out["eos"] = llama_vocab_eos(vocab);
    out["eot"] = llama_vocab_eot(vocab);
    out["add_bos"] = llama_vocab_get_add_bos(vocab);
    out["add_eos"] = llama_vocab_get_add_eos(vocab);
    json special = json::array();
    json eog = json::array();
    const int mask = LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN;
    for (llama_token id = 0; id < n_vocab; ++id) {
        const int attr = static_cast<int>(llama_vocab_get_attr(vocab, id));
        if (attr & mask) {
            json t;
            t["id"] = id;
            t["text"] = std::string(llama_vocab_get_text(vocab, id));
            t["attr"] = attr;
            special.push_back(t);
        }
        if (llama_vocab_is_eog(vocab, id)) {
            eog.push_back(id);
        }
    }
    out["special"] = special;
    out["eog"] = eog;

    json results = json::array();
    std::vector<llama_token> ids;
    for (const auto & r : requests.at("requests")) {
        if (r.contains("detokenize")) {
            results.push_back(detokenize(vocab, r.at("detokenize").get<std::vector<llama_token>>()));
            continue;
        }
        if (r.contains("pieces")) {
            json ps = json::array();
            for (const auto id : r.at("pieces").get<std::vector<llama_token>>()) {
                ps.push_back(piece(vocab, id));
            }
            results.push_back(ps);
            continue;
        }
        const std::string text = r.at("text").get<std::string>();
        if (!tokenize(vocab, text, r.at("add_special").get<bool>(), r.at("parse_special").get<bool>(), ids)) {
            fprintf(stderr, "error: llama_tokenize failed on a request of %zu bytes\n", text.size());
            return 1;
        }
        results.push_back(ids);
    }
    out["results"] = results;

    std::ofstream o(argv[3], std::ios::binary);
    // Token texts can be invalid UTF-8 only for byte tokens, which are never special; replace keeps
    // the writer from throwing anyway.
    o << out.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
