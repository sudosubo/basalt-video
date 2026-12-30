#include "diffusion/euler_sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace basalt::diffusion;

bool test_schedule_and_time_emb() {
    const auto vid = make_shifted_schedule(6, 7.0f);
    const auto aud = make_shifted_schedule(6, 3.0f);
    if (vid.size() != 7 || aud.size() != 7) return false;
    if (std::abs(vid[0] - 1.0f) > 1e-6f || std::abs(vid[6]) > 1e-6f) return false;
    // t_raw = 5/6: 7*(5/6)/(1+6*(5/6)) = 35/36 = 0.9722222
    const float exp_v1 = (7.0f * (5.0f / 6.0f)) / (1.0f + 6.0f * (5.0f / 6.0f));
    const float exp_a1 = (3.0f * (5.0f / 6.0f)) / (1.0f + 2.0f * (5.0f / 6.0f));
    if (std::abs(vid[1] - exp_v1) > 1e-6f || std::abs(aud[1] - exp_a1) > 1e-6f) return false;

    const float raw_t[3] = {0.0f, vid[1], aud[2]};
    std::vector<float> emb(3 * 64);
    compute_sinusoidal_time_emb(raw_t, 3, 64, emb.data());
    // At t=0: first 32 = cos(0) = 1.0, next 32 = sin(0) = 0.0
    for (int j = 0; j < 32; ++j) {
        if (std::abs(emb[j] - 1.0f) > 1e-6f || std::abs(emb[32 + j]) > 1e-6f) return false;
    }
    // Check Euler update: x <- x - v * dt (video updates ch 0..47, audio updates ch 0..63, hold & text unchanged)
    std::vector<float> lat(4 * 64, 1.0f);
    std::vector<float> vpred(4 * 64, 2.0f);
    const uint8_t mod[4] = {kModVideo, kModVideo, kModAudio, kModText};
    const uint8_t hold[4] = {1, 0, 0, 0};
    euler_step_latents(vpred.data(), mod, hold, 4, 64, 0.25f, 0.5f, lat.data());
    // Token 0 (held video): unchanged 1.0
    if (std::abs(lat[0] - 1.0f) > 1e-6f) return false;
    // Token 1 (video): ch0 = 1 - 2*0.25 = 0.5, ch48 = unchanged 1.0
    if (std::abs(lat[64 + 0] - 0.5f) > 1e-6f || std::abs(lat[64 + 48] - 1.0f) > 1e-6f) return false;
    // Token 2 (audio): ch63 = 1 - 2*0.5 = 0.0
    if (std::abs(lat[2 * 64 + 63] - 0.0f) > 1e-6f) return false;
    // Token 3 (text): unchanged 1.0
    if (std::abs(lat[3 * 64 + 10] - 1.0f) > 1e-6f) return false;
    std::printf("[euler] schedule + sinusoidal_1d + masked step parity PASSED\n");
    return true;
}

}  // namespace

int main() {
    return test_schedule_and_time_emb() ? 0 : 1;
}
