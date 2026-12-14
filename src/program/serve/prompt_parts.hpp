// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint (header-only, no GPU).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The last complete part of a stopped prompt. The session may have advanced past it, so its running state
/// must be mounted before its tokens can become a live conversation again.
template <class Checkpoint>
const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if (!c.ids.empty() && (best == nullptr || c.ids.size() > best->ids.size())) best = &c;
    return best;
}

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
/// A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS),
/// opens the first turn and is no boundary.  A turn token that opens the user turn only ends the system prompt there.
/// `system_role` (-1: none): a boundary that opens another system turn does not end the system prompt, so a run of
/// leading system turns (Qwen4's reasoning-effort turn before the client's own system prompt) is one system prompt and
/// the root sits at the end of the last of them.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens, int64_t system_role = -1) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    const int64_t from = reply_role >= 0 && ids.size() > 1 && ids[1] == turn_token ? 2 : 1;
    for (int64_t i = from; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            if (system_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == system_role) continue;
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the conversation's shortest (the system prompt,
/// which other requests may share), its longest (its next turn) and the longest of at most `msg_start` tokens (the
/// start of the prompt's last message: a request that sends that message again changed goes on from there; -1: the
/// longest short of the longest).  Includes a checkpoint whose length equals `live.size()`, which is where `in_slot`
/// admissions leave `live` when the turn checkpoint sits at `n - 1` before any decode step runs.  Moved, not copied: a
/// checkpoint is the model's whole running state, and the admission waits for its copy.  `out` gets them shortest first
/// (a chain's root leads it).
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out, int64_t msg_start = -1) {
    const size_t none = checks.size();
    std::vector<char> on_path(checks.size(), 0);
    size_t best = none, root = none;
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data())) {
            on_path[i] = 1;
            if (best == none || c.ids.size() > checks[best].ids.size()) best = i;
            if (root == none || c.ids.size() < checks[root].ids.size()) root = i;
        }
    }
    if (best == none) return;
    // the longest on the path short of `best` (and of `msg_start` tokens or fewer), other than the root
    const size_t cap = msg_start >= 0 ? (size_t) msg_start : checks[best].ids.size() - 1;
    size_t below = none;
    for (size_t i = 0; i < checks.size(); ++i)
        if (on_path[i] && i != root && i != best && checks[i].ids.size() <= cap &&
            checks[i].ids.size() < checks[best].ids.size() &&
            (below == none || checks[i].ids.size() > checks[below].ids.size()))
            below = i;
    std::vector<size_t> kept;
    if (root != best) kept.push_back(root);
    if (below != none) kept.push_back(below);
    kept.push_back(best);
    for (const size_t k : kept) out.push_back(std::move(checks[k]));
    std::sort(kept.begin(), kept.end());
    for (size_t k = kept.size(); k > 0; --k) checks.erase(checks.begin() + (std::ptrdiff_t) kept[k - 1]);   // the later first
}

/// Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there.
template <class Checkpoint, class IdsEqual>
void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

/// Moves checkpoints from `src` that are valid prefixes of (`live`, `live_imgs`) into `dst`, skipping duplicates,
/// and clears `src`. Used when slot 0 is parked so middle turn checkpoints kept in the solo chain travel with the
/// parked conversation and never outlive slot 0's KV cells as stale checkpoints.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
void merge_prefix_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst,
                              const std::vector<int32_t>& live, const std::vector<ImgKey>& live_imgs,
                              ImgsBelow imgs_below, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        if (c.ids.empty() || c.ids.size() > live.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), live.data())) continue;
        if (c.imgs != imgs_below(live_imgs, (int64_t) c.ids.size())) continue;
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

}  // namespace basalt::program::serve
