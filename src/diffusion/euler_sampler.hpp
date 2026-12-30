#pragma once

#include <cstdint>
#include <vector>

namespace basalt::diffusion {

/// Modality IDs matching MAGI-2 transformer sequence tokens.
inline constexpr uint8_t kModVideo = 0;
inline constexpr uint8_t kModAudio = 1;
inline constexpr uint8_t kModText = 2;

struct DualEulerConfig {
    int steps = 6;
    float video_shift = 7.0f;
    float audio_shift = 3.0f;
    int time_dim = 64;
};

/// Flow-matching time shift: s * t / (1 + (s - 1) * t).
float shift_sigma(float t, float shift);

/// Build [steps + 1] shifted schedule from t=1.0 to t=0.0.
std::vector<float> make_shifted_schedule(int steps, float shift);

/// Match data_proxy.sinusoidal_embedding_1d(dim, position): position * 1000.0, [cos | sin].
void compute_sinusoidal_time_emb(const float* raw_t, int n_tokens, int time_dim, float* out_f32);

/// Apply Euler step x <- x - v * dt per modality (skipping text and I2V held tokens).
void euler_step_latents(const float* v_pred, const uint8_t* modality, const uint8_t* hold_mask,
                        int n_tokens, int channels, float dt_video, float dt_audio, float* latents);

}  // namespace basalt::diffusion
