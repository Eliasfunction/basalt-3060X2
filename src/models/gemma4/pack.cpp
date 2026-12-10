// src/models/gemma4/pack.cpp - reads the Gemma 4 pack's meta section.
//
// The geometry is llama.cpp's gemma4 keys as the source GGUF has them: `attention.head_count_kv` per layer,
// `attention.key_length` the full layers' head width and `attention.key_length_swa` the window layers'. What llama.cpp
// keeps in its graph instead of its keys comes from the converter (tools/convert/arch/gemma4.py): `attention.k_eq_v` (the
// full layers have no attn_v), `rope.partial_rotary_factor` (the share of rope_freqs that turns) and the drafter's
// `assistant.*`. The embedding scale is llama.cpp's sqrtf(n_embd) in fp32 (its graph's build_inp_embd and the assistant's
// input), not the checkpoint's BF16-rounded normalizer: the engine answers as llama.cpp does on the same GGUF.
#include "models/gemma4/pack.hpp"

#include <cmath>

namespace basalt::models::gemma4 {
namespace {

using core::Json;

std::vector<bool> bools(const Json* j) {
    std::vector<bool> v;
    if (j && j->is_array())
        for (const Json& x : j->items) v.push_back(x.is_number() ? x.num() != 0 : x.b);
    return v;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    const Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object() || (arch && arch->is_string() && arch->s != "gemma4")) {
        err = path + ": not a gemma4 pack";
        return false;
    }
    if (const Json* a = kv->get("general.architecture"); !a || !a->is_string() || a->s != "gemma4") {
        err = path + ": not a gemma4 pack";
        return false;
    }
    const Json* tj = meta.get("tensors");
    if (!tj || !tj->is_object()) {
        err = path + ": meta has no tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("gemma4." + s);
        if (!j && missing.empty()) missing = "gemma4." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.hd_full = (int) num("attention.key_length");
    g.hd_swa = (int) num("attention.key_length_swa");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    if (const Json* j = k("attention.head_count_kv"); j && j->is_array()) {   // per layer: the first of each kind
        for (size_t l = 0; l < j->items.size() && l < g.swa.size(); ++l) {
            int& n = g.swa[l] ? g.n_kv_swa : g.n_kv_full;
            const int v = (int) j->items[l].num();
            if (n != 0 && n != v) {
                err = path + ": layers of one kind with different key/value head counts";
                return false;
            }
            n = v;
        }
    } else if (j && j->is_number()) {
        g.n_kv_swa = g.n_kv_full = (int) j->num();
    }
    if (const Json* j = k("attention.k_eq_v")) g.k_eq_v = j->is_number() ? j->num() != 0 : j->b;
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.rope_base = (float) num("rope.freq_base");
    g.rope_base_swa = (float) num("rope.freq_base_swa");
    g.partial_rotary = (float) num("rope.partial_rotary_factor");
    // llama.cpp turns n_rot dims of a head as NEOX pairs (i, i + n_rot / 2); the kernels pair i with i + hd / 2, so the
    // rotary width must be the head's (a full layer's partial rotary is its rope_freqs, a window layer turns every pair)
    const int rot_full = (int) num("rope.dimension_count"), rot_swa = (int) num("rope.dimension_count_swa");
    g.softcap = (float) num("final_logit_softcapping");
    g.embed_scale = std::sqrt((float) g.n_embd);
    g.context_length = (int64_t) num("context_length");
    if (kv->get("gemma4.expert_count")) {
        err = path + ": a Gemma 4 with routed experts (the 26B A4B): this build runs the dense models only";
        return false;
    }
    if (kv->get("gemma4.assistant.block_count")) {
        DrafterGeometry& d = g.drafter;
        d.present = true;
        d.n_layers = (int) num("assistant.block_count");
        d.n_embd = (int) num("assistant.embedding_length");
        d.n_ff = (int) num("assistant.feed_forward_length");
        d.n_head = (int) num("assistant.attention.head_count");
        d.draft_tokens = (int) num("assistant.draft_tokens");
        d.swa = bools(k("assistant.attention.sliding_window_pattern"));
    }
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing + " (convert the GGUF with tools/convert/convert.py)";
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.partial_rotary <= 0.f || g.n_kv_swa <= 0 || g.n_kv_full <= 0) {
        err = path + ": meta.gguf_kv's gemma4 geometry is incomplete";
        return false;
    }
    if (rot_full != g.hd_full || rot_swa != g.hd_swa) {
        err = path + ": rope.dimension_count " + std::to_string(rot_full) + " / _swa " + std::to_string(rot_swa) +
              " are not the head widths " + std::to_string(g.hd_full) + " / " + std::to_string(g.hd_swa) +
              " (the kernels pair each dim with the one half a head away)";
        return false;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        if ((s.hd != 256 && s.hd != 512) || s.n_kv < 1 || g.n_head % s.n_kv || g.n_head > kMaxHeads ||
            g.n_head / s.n_kv > kMaxGroup || (g.n_head / s.n_kv & (g.n_head / s.n_kv - 1))) {
            err = path + ": a Gemma 4 attention layout this engine does not run (heads of 256 or 512, at most " +
                  std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) +
                  " per key head)";
            return false;
        }
    }
    if (g.drafter.present && ((int) g.drafter.swa.size() != g.drafter.n_layers || g.drafter.n_embd % 256)) {
        err = path + ": the assistant drafter's geometry is incomplete";
        return false;
    }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace basalt::models::gemma4
