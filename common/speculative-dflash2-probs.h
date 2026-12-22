#pragma once

#include <cmath>
#include <vector>

// The confidence cutoff uses the full selector distribution. Min-p only changes
// the proposal returned to the rejection sampler after the step passes that cutoff.
inline bool common_dflash2_proposal_probs(const float * scores, int count, int best, float temperature,
        float factor, float confidence_min, float proposal_min_p, std::vector<float> & probs) {
    // A malformed selector or cutoff must stop the draft, never pass a zero-mass
    // distribution to the verifier. Validate before indexing scores[best].
    if (!scores || best < 0 || best >= count ||
            !(temperature > 0.0f && std::isfinite(temperature) && factor > 0.0f && std::isfinite(factor)) ||
            !(confidence_min >= 0.0f && confidence_min <= 1.0f) ||
            !(proposal_min_p >= 0.0f && proposal_min_p <= 1.0f)) {
        return false;
    }
    const float temp = temperature * factor;
    const bool regular = temp > 0.0f && std::isfinite(temp);
    probs.resize(count);
    float sum = 0.0f;
    for (int k = 0; k < count; ++k) {
        // Preserve the usual float arithmetic. A positive temperature can underflow
        // or overflow when scaled, in which case the ratio is still defined in double.
        const float delta = scores[k] - scores[best];
        probs[k] = regular && std::isfinite(delta) ? std::exp(delta / temp)
                : float(std::exp((double(scores[k]) - scores[best]) / (double(temperature) * factor)));
        sum += probs[k];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum) || 1.0f / sum < confidence_min) {
        return false;
    }
    if (proposal_min_p > 0.0f) {
        sum = 0.0f;
        for (auto & prob : probs) {
            if (prob < proposal_min_p) {
                prob = 0.0f;
            }
            sum += prob;
        }
    }
    for (auto & prob : probs) {
        prob /= sum;
    }
    return true;
}
