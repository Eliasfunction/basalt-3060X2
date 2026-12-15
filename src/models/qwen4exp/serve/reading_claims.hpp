// basalt/models/qwen4exp/serve/reading_claims.hpp - the slots whose prompt read is open (upstream 2d1e09193, 8bee0f7bc).
//
// A read claims its slot at entry: the claim says whether this part is the request's first (the drafter learns the
// prompt then), and every access to the set is under one lock, so a read on another thread than the serving round
// cannot corrupt it. A read that fails rolls its claim back (the Guard): a stale entry would make the slot's next
// read skip its drafter's first-part setup. A completed read keeps its claim for read_finish.
#pragma once

#include <mutex>
#include <set>

namespace basalt::models::qwen4exp::serve {

class ReadingClaims {
public:
    // true when this call made the claim (the read is the slot's first part), false when a read already holds it
    bool claim(int slot) {
        std::lock_guard<std::mutex> g(mu_);
        return set_.insert(slot).second;
    }
    // the read at `slot` is over
    void finish(int slot) {
        std::lock_guard<std::mutex> g(mu_);
        set_.erase(slot);
    }
    // rolls a claim back on any exit that is not the read's success; a claim the Guard did not make never erases
    class Guard {
    public:
        Guard(ReadingClaims& claims, int slot, bool active) : claims_(claims), slot_(slot), active_(active) {}
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        ~Guard() {
            if (active_ && !keep_) claims_.finish(slot_);
        }
        void set_keep(bool keep) { keep_ = keep; }
    private:
        ReadingClaims& claims_;
        int slot_;
        bool active_;
        bool keep_ = false;
    };
private:
    std::mutex mu_;
    std::set<int> set_{};
};

}  // namespace basalt::models::qwen4exp::serve
