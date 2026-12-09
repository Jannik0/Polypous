// llama.cpp side of the sampler cross-check (tools/reference/crosscheck_sampler.py,
// docs/testing-strategy.md §3.15): applies llama.cpp's own samplers at the reference commit
// (penalties, top-k, top-p, min-p, temperature, in its default chain's order; DRY, top-n-σ,
// typical-p and XTC are off at its defaults) to given logits and prints the surviving candidates
// with their final logits. No `dist`: the draw differs from Polypous's on purpose. Evidence only,
// not the reference. Not part of Polypous.
//
// Usage: llamacpp_sampler REQUESTS.json OUT.json
//   REQUESTS.json: {"runs": [{"logits_bits": [u32, ...], "tokens": [id, ...], "temperature", "top_k",
//                              "top_p", "min_p", "repeat_penalty", "repeat_last_n"}, ...]}
//   OUT.json: {"results": [[[id, logit_bits], ...], ...]}: the candidates left, in the array's order.

#include "llama.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using json = nlohmann::ordered_json;

static float from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, sizeof f);
    return f;
}

static uint32_t to_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof b);
    return b;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s REQUESTS.json OUT.json\n", argv[0]);
        return 2;
    }
    json req;
    {
        std::ifstream in(argv[1], std::ios::binary);
        req = json::parse(in);
    }
    json results = json::array();
    for (const auto & r : req.at("runs")) {
        std::vector<llama_token_data> data;
        int32_t id = 0;
        for (const auto & b : r.at("logits_bits")) {
            data.push_back({id++, from_bits(b.get<uint32_t>()), 0.0f});
        }
        const int32_t n_vocab = static_cast<int32_t>(data.size());
        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            n_vocab, r.at("repeat_last_n").get<int32_t>(), r.at("repeat_penalty").get<float>(), 0.0f, 0.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(r.at("top_k").get<int32_t>()));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(r.at("top_p").get<float>(), 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(r.at("min_p").get<float>(), 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(r.at("temperature").get<float>()));
        for (const auto & t : r.at("tokens")) {
            llama_sampler_accept(chain, t.get<int32_t>());
        }
        llama_token_data_array cur = {data.data(), data.size(), -1, false};
        llama_sampler_apply(chain, &cur);
        json out = json::array();
        for (size_t i = 0; i < cur.size; ++i) {
            out.push_back({cur.data[i].id, to_bits(cur.data[i].logit)});
        }
        results.push_back(out);
        llama_sampler_free(chain);
    }
    std::ofstream o(argv[2], std::ios::binary);
    o << json{{"results", results}}.dump() << "\n";
    return 0;
}
