// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include <algorithm>

#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::read_prompt() {
    yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
    yielded_slot = -1;

    if (!prompt_begin()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }

    req_sp.greedy = req_temperature <= 0.0f;
    req_sp.temperature = req_temperature;
    req_sp.top_p = req_top_p;
    req_sp.top_k = req_top_k;
    req_sp.seed = req_seed_given ? req_seed
                                 : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    req_sp.draw_drafts = !req_seed_given;   // a given seed fixes the reply at any window (sampler.hpp)
    req_sp.min_p = req_min_p;
    req_sp.penalty_last_n = req_penalty_last_n;   // 0..kPenaltyWindowCap: request_parse refuses a wider window
    req_sp.penalty_repeat = req_penalty_repeat;
    req_sp.penalty_freq = req_penalty_freq;
    req_sp.penalty_present = req_penalty_present;
    req_sp.tfs_z = req_tfs;
    req_sp.typical_p = req_typical;
    req_sp.top_a = req_top_a;
    req_sp.xtc_prob = req_xtc_prob;
    req_sp.xtc_thresh = req_xtc_thresh;
    req_sp.dyna_low = req_dyna_low;
    req_sp.dyna_high = req_dyna_high;
    req_sp.dyna_exp = req_dyna_exp;
    req_sp.smooth_factor = req_smooth_factor;
    req_sp.smooth_curve = req_smooth_curve;
    req_sp.counter = 0;
    req_in_answer = true;
    if (runtime_.o.hanja_think_start >= 0 || runtime_.o.hanja_think_end >= 0) {
        for (size_t i = ids.size(); i > 0; --i) {
            const int64_t tid = ids[i - 1];
            if (runtime_.o.hanja_think_end >= 0 && tid == runtime_.o.hanja_think_end) { req_in_answer = true; break; }
            if (runtime_.o.hanja_think_start >= 0 && tid == runtime_.o.hanja_think_start) { req_in_answer = false; break; }
        }
    }
    req_sp.hanja_filter = req_hanja_filter && req_in_answer && !runtime_.o.hanja_mask.empty() && runtime_.o.hanja_penalty > 0.0f;
    if (const Flow flow = set_sampling(); flow != Flow::proceed) return flow;
    cancelled = false;
    // The prompt is read in two parts when it has a turn boundary past `resume`: up to the last <|im_start|>
    // (the conversation so far), a checkpoint there, then the new turn's header.  The next request of the same
    // chat renders the same history - but not always the same header or the thinking of this reply - so that
    // checkpoint is the one it reuses.
    // The ids past `reply=N` are the reply this request continues (a thinking budget closed, the reply goes on): no turn
    // begins in them, and a checkpoint there would push out the turn boundary the next turn of the chat needs.
    const int64_t turn_end = req_reply > 0 && req_reply < n ? req_reply : n;
    turn_at = -1;
    if (runtime_.o.prompt_cache > 0 && runtime_.o.turn_token >= 0)
        for (int64_t i = turn_end - 1; i > resume; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) { turn_at = i; break; }
    if (runtime_.o.prompt_cache > 0 && turn_checkpoint_at_last_token() && turn_at < 0 && turn_end - 1 > resume) turn_at = turn_end - 1;
    // (opt-in) a short turn of --tail-role-token's role right before the new assistant turn (the server's
    // trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another effort, or the
    // next turn of the chat - finds the conversation without it
    if (turn_at > 0 && runtime_.o.tail_role_token >= 0)
        for (int64_t i = turn_at - 1; i > resume; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) {
                if (ids[(size_t) i + 1] == runtime_.o.tail_role_token) turn_at = i;
                break;
            }
    // A prompt read from token 0 also stops at its first turn boundary: the end of the system prompt (with the
    // tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root, which
    // the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.  Only
    // for a system prompt of --prompt-cache-root tokens or more: a small one is cheaper to read again than the
    // extra part costs.
    root_at = runtime_.o.prompt_cache > 0 && (read_from == 0 || resumed_from0)
                  ? root_boundary(ids, turn_at, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root,
                                  runtime_.o.system_role_token)
                  : -1;
    // A prompt with pictures also stops right after the last picture's rows before the new turn: another question
    // about the same pictures (a new chat, or the turn asked again) then finds them read, in a checkpoint that
    // ends where the question begins.
    media_at = -1;
    if (runtime_.o.prompt_cache > 0 && !runtime_.req_imgs.empty()) {
        auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id); };
        int64_t end = runtime_.req_imgs.back().start;
        while (end < n && is_pad(ids[(size_t) end])) ++end;
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        // exactly where the picture's rows end: a model that reads a picture as one block of rows can stop a read only
        // at a picture's edge
        if (end > std::max(resume, root_at) && end < last) media_at = end;
    }
    // The read also stops at the start of the prompt's last message (the turn boundary before `turn_at`): a client
    // that sends that message again changed - edited, replaced after a stop, or with a partial reply put in before
    // it - shares everything up to there with this prompt and reads only the message, instead of the conversation
    // from the system prompt on (the running state cannot go back from the turn checkpoint).  Only when at least
    // --prompt-cache-root tokens since the read's previous stop come before it: a shorter stretch is cheaper to read
    // again than the extra part costs.
    last_msg_start = -1;
    if (runtime_.o.prompt_cache > 0 && runtime_.o.turn_token >= 0) {
        // the reply's header is the last turn boundary (a --tail-role-token turn right before it goes with it); the
        // message before it starts at the boundary below
        int64_t head = -1;
        for (int64_t i = turn_end - 1; i > 0; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) { head = i; break; }
        for (int64_t i = head - 1; i > 0; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) {
                if (runtime_.o.tail_role_token >= 0 && ids[(size_t) i + 1] == runtime_.o.tail_role_token) continue;
                last_msg_start = i;
                break;
            }
    }
    last_msg_at = -1;
    if (runtime_.o.prompt_cache_root > 0 && turn_at > last_msg_start && last_msg_start > 0) {
        const int64_t floor = std::max({resume, root_at, media_at});
        if (last_msg_start - floor >= runtime_.o.prompt_cache_root) last_msg_at = last_msg_start;
    }
    limit_parts();
    at = read_from;
    // the last window of the last windowed part carries the last prompt token too: the first generated
    // token is sampled from it, and the draft layer takes its rows like any accepted window
    fold_p0 = n - 1;
    defer_read = -1;
    prompt_parts_begin();
    for (const int64_t to : {root_at, media_at, last_msg_at, turn_at, n - 1}) {
        if (to <= at) continue;
        const Flow flow = read_to(to);
        if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
        if (flow != Flow::proceed) return flow;
    }
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
