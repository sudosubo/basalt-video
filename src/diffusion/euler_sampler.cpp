#include "diffusion/euler_sampler.hpp"

#include <cmath>
#include <cstddef>

namespace basalt::diffusion {

float shift_sigma(float t, float shift) {
    return (shift * t) / (1.0f + (shift - 1.0f) * t);
}

std::vector<float> make_shifted_schedule(int steps, float shift) {
    std::vector<float> sched(static_cast<size_t>(steps) + 1);
    if (steps <= 0) return sched;
    for (int i = 0; i <= steps; ++i) {
        const float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sched[static_cast<size_t>(i)] = shift_sigma(raw, shift);
    }
    sched.back() = 0.0f;
    return sched;
}

void compute_sinusoidal_time_emb(const float* raw_t, int n_tokens, int time_dim, float* out_f32) {
    const int half = time_dim / 2;
    const double log10k = std::log(10000.0);
    std::vector<double> freqs(static_cast<size_t>(half));
    for (int j = 0; j < half; ++j) {
        freqs[static_cast<size_t>(j)] = std::exp(-log10k * static_cast<double>(j) / static_cast<double>(half));
    }
    for (int i = 0; i < n_tokens; ++i) {
        const double pos = static_cast<double>(raw_t[i]) * 1000.0;
        float* row = out_f32 + static_cast<size_t>(i) * time_dim;
        for (int j = 0; j < half; ++j) {
            const double ang = pos * freqs[static_cast<size_t>(j)];
            row[j] = static_cast<float>(std::cos(ang));
            row[half + j] = static_cast<float>(std::sin(ang));
        }
    }
}

void euler_step_latents(const float* v_pred, const uint8_t* modality, const uint8_t* hold_mask,
                        int n_tokens, int channels, float dt_video, float dt_audio, float* latents) {
    for (int i = 0; i < n_tokens; ++i) {
        const uint8_t m = modality[i];
        float dt = 0.0f;
        int active_ch = 0;
        if (m == kModVideo && (!hold_mask || hold_mask[i] == 0)) {
            dt = dt_video;
            active_ch = (channels < 48) ? channels : 48;
        } else if (m == kModAudio) {
            dt = dt_audio;
            active_ch = (channels < 64) ? channels : 64;
        }
        if (dt == 0.0f || active_ch <= 0) continue;
        float* x_row = latents + static_cast<size_t>(i) * channels;
        const float* v_row = v_pred + static_cast<size_t>(i) * channels;
        for (int c = 0; c < active_ch; ++c) {
            x_row[c] -= v_row[c] * dt;
        }
    }
}

}  // namespace basalt::diffusion
