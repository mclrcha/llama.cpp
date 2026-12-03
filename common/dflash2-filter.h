#pragma once

#include <cstdint>

// Compare equal-width DFlash2 blocks. Sample both modes in ABBA order,
// then keep the faster mode for the rest of the window.
struct dflash2_filter_policy {
    bool preferred = false;
    // Give the context-specific starting mode one full window before probing.
    int initial_rounds = 256;
    int round = 0;
    int emitted[2] = {};
    double cost[2] = {};
    bool pending = false;
    int64_t started = 0;

    static constexpr int probe = 16;
    static constexpr int period = 256;

    bool filtered() const {
        return initial_rounds == 0 && round >= probe && round < 3*probe ? !preferred : preferred;
    }

    void start(int64_t timestamp) {
        started = timestamp;
        pending = true;
    }

    void finish(int tokens, int64_t timestamp) {
        if (!pending) {
            return;
        }
        pending = false;
        if (initial_rounds > 0) {
            --initial_rounds;
            return;
        }
        if (round < 4*probe) {
            const int arm = filtered();
            emitted[arm] += tokens;
            // A fixed seed uses equal cost per equal-width block, independent of host timing.
            cost[arm] += started > 0 && timestamp > started ? double(timestamp - started) : 1.0;
        }
        ++round;
        if (round == 4*probe) {
            // Keep the incumbent when the measured advantage is within three percent.
            if (emitted[!preferred]*cost[preferred] > 1.03*emitted[preferred]*cost[!preferred]) {
                preferred = !preferred;
            }
        }
        if (round == period) {
            round = 0;
            emitted[0] = emitted[1] = 0;
            cost[0] = cost[1] = 0;
        }
    }
};
