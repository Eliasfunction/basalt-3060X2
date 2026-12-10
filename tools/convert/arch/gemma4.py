"""Gemma 4 (dense, text) from llama.cpp's GGUF: every tensor stored as the GGUF has it (Q4_K, Q6_K, Q8_0 blocks, F32 norms),
the engine's products read the blocks in place (src/models/gemma4/qmat.hpp). With --assistant, llama.cpp's
gemma4-assistant GGUF (the MTP drafter) joins the pack under `assistant.`.

What llama.cpp keeps in its graph rather than its keys, derived into meta.gguf_kv for the engine (src/models/gemma4/pack.cpp):
  gemma4.attention.k_eq_v          the full layers have no attn_v (their keys are their values)
  gemma4.rope.partial_rotary_factor the share of rope_freqs that is 1 (the rest, huge, leave their pairs unturned)
  gemma4.assistant.*               the drafter's geometry, from its gemma4-assistant.* keys
The vocabulary is respelled for the engine's BPE (tools/tokenizer.py SENTENCEPIECE): a token's bytes are its text with
U+2581 as a space, spelled in GPT-2's byte alphabet; a byte-fallback token (type 6) keeps its <0xNN> text; control and
user-defined tokens keep theirs.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import Arch, gguf_stem, register

APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
ASSIST = "assistant."
BYTE, CONTROL, USER_DEFINED, UNUSED = 6, 3, 4, 5


def _respell(kv: dict) -> None:
    """The SentencePiece vocabulary and merges in the engine's byte spelling (module docstring)."""
    import tokenizer  # tools/tokenizer.py
    from model_sections import ConvertError
    spell = tokenizer.BYTE_TO_UNICODE
    tokens, types = list(kv["tokenizer.ggml.tokens"]), list(kv["tokenizer.ggml.token_type"])
    if len(tokens) != len(types):
        raise ConvertError("tokenizer: tokens and token types of different lengths")
    out, raw_of, seen = [], {}, {}
    for i, (t, ty) in enumerate(zip(tokens, types)):
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", t) if ty == BYTE else None
        if ty == BYTE and m is None:
            raise ConvertError(f"tokenizer: byte token {i} is {t!r}")
        if m is not None or ty in (CONTROL, USER_DEFINED, UNUSED):
            out.append(t)
            raw_of[t] = t
            continue
        s = "".join(spell[b] for b in t.replace("▁", " ").encode("utf-8"))
        if s in seen:
            raise ConvertError(f"tokenizer: tokens {seen[s]} and {i} have the same bytes")
        seen[s] = i
        raw_of[t] = s
        out.append(s)
    merges = []
    for mg in kv["tokenizer.ggml.merges"]:
        a, b = mg.split(" ")
        if a not in raw_of or b not in raw_of:
            raise ConvertError(f"tokenizer: merge {mg!r} outside the vocabulary")
        merges.append(raw_of[a] + " " + raw_of[b])
    kv["tokenizer.ggml.model"] = "gpt2"
    kv["tokenizer.ggml.pre"] = "gemma4"
    kv["tokenizer.ggml.tokens"] = out
    kv["tokenizer.ggml.merges"] = merges
    kv["tokenizer.ggml.add_bos_token"] = False   # the chat template writes <bos>


class Gemma4(Arch):
    name = "gemma4"
    side_sections = False      # no mtp/hc8/vision sections: the drafter is GGUF tensors under `assistant.`
    own_tokenizer = True       # the tokenizer section is written from the respelled kv (_respell)

    def add_assistant(self, model, path) -> None:
        """llama.cpp's gemma4-assistant GGUF into the source model, its tensors under `assistant.`."""
        from model_sections import ConvertError, SourceModel
        a = SourceModel([path])
        if a.files[0].metadata.get("general.architecture") != "gemma4-assistant":
            raise ConvertError(f"{path}: not a gemma4-assistant GGUF")
        model.paths += a.paths
        model.files += a.files
        model.sizes += a.sizes
        for n, w in a.where.items():
            model.where[ASSIST + n] = w

    def derive_kv(self, model, kv: dict) -> None:
        from model_sections import ConvertError
        P = "gemma4."
        n = int(kv[P + "block_count"])
        swa = [bool(x) for x in kv[P + "attention.sliding_window_pattern"]]
        if len(swa) != n:
            raise ConvertError("gemma4.attention.sliding_window_pattern: not one entry a layer")
        if kv.get(P + "expert_count"):
            raise ConvertError("a Gemma 4 with routed experts (26B A4B): not ported to GGUF blocks")
        full = [l for l in range(n) if not swa[l]]
        has_v = [f"blk.{l}.attn_v.weight" in model.where for l in full]
        if any(has_v) and not all(has_v):
            raise ConvertError("some full-attention layers have attn_v and some do not")
        kv[P + "attention.k_eq_v"] = not any(has_v)
        kv[P + "rope.partial_rotary_factor"] = self._partial(model, "rope_freqs.weight", int(kv[P + "attention.key_length"]))
        if (ASSIST + "rope_freqs.weight") in model.where:
            A = "gemma4-assistant."
            if self._partial(model, ASSIST + "rope_freqs.weight", int(kv[A + "attention.key_length"])) != \
                    kv[P + "rope.partial_rotary_factor"]:
                raise ConvertError("the assistant's rope_freqs differ from the model's")
            if int(kv[A + "embedding_length_out"]) != int(kv[P + "embedding_length"]):
                raise ConvertError("the assistant's output width is not the model's")
            # its queries read the model's caches with the model's rotary tables (src/models/gemma4/model.cpp)
            for k in ("rope.freq_base", "rope.freq_base_swa", "rope.dimension_count", "rope.dimension_count_swa",
                      "attention.key_length", "attention.key_length_swa", "attention.sliding_window"):
                if kv.get(A + k) != kv.get(P + k):
                    raise ConvertError(f"the assistant's {k} ({kv.get(A + k)}) is not the model's ({kv.get(P + k)})")
            for k in ("block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                      "attention.sliding_window_pattern"):
                kv[P + "assistant." + k] = kv[A + k]
            kv[P + "assistant.draft_tokens"] = self.draft_tokens
        _respell(kv)

    @staticmethod
    def _partial(model, name: str, head_dim: int) -> float:
        """rope_freqs [head_dim / 2]: 1 for a pair that turns, a huge factor for one that does not (llama.cpp's form of the
        checkpoint's partial rotary); the factor is the share that turns, which must be the first pairs."""
        from model_sections import ConvertError
        if name not in model.where:
            raise ConvertError(f"{name} is missing")
        f = np.frombuffer(model.bytes(name).tobytes(), np.float32)
        if f.size != head_dim // 2:
            raise ConvertError(f"{name}: {f.size} factors for a head of {head_dim}")
        turns = f == 1.0
        k = int(turns.sum())
        if k == 0 or not turns[:k].all() or (f[k:] < 1e4).any():
            raise ConvertError(f"{name}: not 1 for the first pairs and a huge factor for the rest")
        return k / f.size

    draft_tokens = 2

    def license(self, kv):
        lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        if kv.get("general.license.link"):
            lic["link"] = kv["general.license.link"]
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)


register(Gemma4())
