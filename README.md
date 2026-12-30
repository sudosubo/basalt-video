# basalt-video

**Run the 482B MAGI-2 audio-video MoE DiT on a single 12 GB Blackwell GPU (`sm_120`).**

`basalt-video` adapts [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (Blackwell NVFP4 MoE engine) to execute the full 40-layer `mesmertech/MAGI-2-NVFP4` checkpoint (`254 GiB` `.basalt` pack, hidden size `6144`, dense layers `0/1/38/39`, 16-head MHL-MoE layers `2–37`) with a VRAM-pinned 6-step DMD2 Turbo LoRA, activation-first 3-tier cyclic streaming (`NVMe O_DIRECT -> pinned RAM -> VRAM`), cross-clip MoE batching (`--batch 1..4`), and an optional Audio-Guarded First-Block Cache (`--fbc`).

> **Attribution:** Built on top of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). All MAGI-2 math is implemented cleanly in C++/CUDA from first principles under `src/models/magi2/`, `src/streaming/`, and `src/diffusion/`.

## Architecture

- **Activation-first dynamic tier planner (`src/streaming/tier_planner.cpp`)** — reserves CUDA/cuBLAS context (`1024 MiB`), adapters, DMD2 LoRA (`108 MiB`), full activation arenas for `(batch, seq_len)`, and double-buffered streaming rings **before** opportunistically pinning dense or MoE non-expert weights. Runs `batch=4, S=17,000` (`68,000` tokens) inside `10.89 GiB` peak VRAM on a 12 GB card.
- **Decoupled 3-tier cyclic streamer (`src/streaming/cyclic_streamer.cpp`)** — 8-slot pinned-host `O_DIRECT` / `io_uring` staging ring feeding a 2-slot VRAM H2D ring overlapped with compute, backed by a static pinned-RAM prefix (`80–91/576` hot MoE heads on 62 GiB RAM).
- **MAGI-2 DiT kernels (`src/models/magi2/`)** — 4-stream mHC Sinkhorn-Knopp residual mixing (`mhc_ops.cu`, grid-stride safe past `65,535` tokens), Fourier RoPE & adapter/time overlays (`rope_ops.cu`), tiled Flash GQA (64Q/8KV, `head_dim=128`) with learned per-head attention sinks folded into online softmax (`gqa_sink_attn.cu`), configurable W4A12/W4A8 dense decomposition (`--dense-terms 2|3`, default `3`), and 16-head MHL-MoE dispatch (`mhl_moe.cu`, token-sliced `<= 8,500` tok/slice).
- **Disk-safe streaming packer (`tools/convert_magi2/convert_magi2.py`)** — converts all 41 NVFP4 shards (`254 GiB`) into an `O_DIRECT`-aligned `.basalt` pack (`272,277,439,530 bytes`, `784` dense tensors, `576` MoE head chunks). Optional `--prune-consumed-shards` verifies `SHA256SUMS` upfront and unlinks each shard after its final consumer stage finishes (enforcing a `--min-free-gib 15` watchdog), keeping peak extra disk usage under ~`7 GiB`.
- **VRAM-pinned DMD2 Turbo LoRA & dual-schedule Euler loop (`src/diffusion/`)** — rank-32 BF16 LoRA (`144` pairs, layers `2–37`, `108 MiB`), shifted video (`7.0`) and audio (`3.0`) flow-matching schedules.
- **Cross-clip MoE batching & Audio-Guarded FBC** — `--batch N` runs attention/mHC block-diagonally per clip while routing all `N` clips jointly through `MhlMoeRunner` in a single SSD sweep. `--fbc` skips redundant MoE sweeps on low-delta steps while guarding audio tokens (effective on 16–50 step schedules; 6-step DMD2 steps exceed `thresh=0.06` and stay active).
- **Isolated pre/post-DiT sidecar (`tools/magi2_sidecar.py`)** — runs prompt encoding (`encode`), `basalt-magi2` denoising (`run`), and `TurboVAED` + `EAR_VAE` + `ffmpeg` muxing (`decode`) in separate OS processes so the DiT gets 100% of host RAM and VRAM.

## Verified Full-Model 482B Benchmarks (RTX 5070 12 GB / 62 GiB DDR5 / NVMe)

Measured on the **real full 40-layer `magi2_nvfp4.basalt` (`254 GiB`)**, DMD2 v3 Turbo LoRA, `S=17,000`/clip, `--dense-terms 3`:

| Configuration | Steps | Total Tokens | `avg_step` | Total DiT Time | Time / Clip (6-step) | `dense` / `moe` / `nvme` / `h2d` (ms) | NVMe GB/s | Peak VRAM | Pinned RAM Heads |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `batch=1`, `--fbc off` | 6 | 17,000 | **`46.47 s`** | `278.81 s` (`4.65 min`) | `278.81 s` (`4.65 min`) | `1,605.3 / 44,820.6 / 36,813.4 / 20.3` | **`5.98 GB/s`** | `9.91 GiB` | `90/576` (`37.97 GiB`) |
| `batch=1`, `--fbc on`* | 6 | 17,000 | `47.24 s` | `283.42 s` (`4.72 min`) | `283.42 s` (`4.72 min`) | `1,606.8 / 44,852.7 / 36,820.4 / 20.5` | `5.97 GB/s` | `9.91 GiB` | `91/576` (`38.39 GiB`) |
| `batch=2`, `--fbc off` | 6 | 34,000 | **`63.60 s`** | `381.60 s` (`6.36 min`) | **`190.80 s` (`3.18 min`, `1.46×`)** | `3,226.6 / 60,289.3 / 37,130.5 / 19.1` | `5.97 GB/s` | `9.82 GiB` | `87/576` (`36.71 GiB`) |
| `batch=4`, `--fbc off` | 1 | 68,000 | **`101.19 s`** | `101.19 s` (1 step) | **`151.79 s` proj. (`2.53 min`, `1.84×`)** | `6,468.1 / 94,557.4 / 47,093.5 / 25.4` | `4.77 GB/s` | `10.89 GiB` | `80/576` (`33.75 GiB`) |

*\*On the aggressive 6-step DMD2 schedule, inter-step deltas (`delta_vid=0.1323..0.3105`, `delta_aud=0.2107..0.4047`) all exceeded default `thresh=0.06`, keeping all 6 steps active (`cos_sim=1.000000` vs `--fbc off`, `+0.77 s/step` snapshot overhead).*

- **End-to-end VAE decode + mux** (`lat_b1_off.safetensors` -> `smoke_6step_b1.mp4`, `480×272 @ 25 fps`, `117` frames, `4.68 s`, H.264 + 44.1 kHz stereo AAC): `TurboVAED` **`4.12 s`** + `EAR_VAE` **`0.99 s`** + `ffmpeg` **`0.45 s`** = **`5.81 s`** total.
- **Dense precision A/B (`batch=4, S=17,000`, 40-layer cyclic):** `--dense-terms 3` (default) `106.97 s` (`L2 cos_sim=0.997701`) vs `--dense-terms 2` `104.51 s` (`2.3%` faster, `L2 cos_sim=0.993736 < 0.995`). Default remains `3`.
- **Single-file text encoder note:** The `smoke_6step_b1.mp4` verification used deterministic synthetic text embeddings because the downloaded `qwen3.5_27b_w4a8_int.safetensors` (`18 GiB`) is a single-file ComfyUI W4A8 checkpoint rather than the BF16 HuggingFace `Qwen3_5Model` directory required by upstream `JointTextEncoder`.

## Numerical Parity (vs `SandAI-org/MAGI-2` + `nvfp4.py`)

| Check | `cos_sim` | `rel_l2` | Notes |
| --- | ---: | ---: | --- |
| 4-stream mHC (`inp` / `out`) | `0.999997` / `0.999997` | `0.002488` / `0.002644` | Sinkhorn-Knopp + `H_pre`/`H_post`/`H_res` |
| Flash GQA + learned sink (2-clip) | `0.999997` | `0.002286` | Block-diagonal, `pad_max=0.000000` |
| SwiGLU7 | `1.000000` | `0.000000` | Exact |
| Grid-limit safety (`n_tokens=70,000`) | — | — | `mhc_post_bf16` passes (`cudaSuccess`) |
| Layer-0 Dense (full block) | `0.999974` | `0.007313` | 3-term W4A12 dense decomposition |
| Layer-1 Dense (full block) | `0.999967` | `0.008344` | 3-term W4A12 dense decomposition |
| Layer-2 MHL-MoE (routed, `S=4096`) | `0.999946` | `0.010383` | 2-term W4A8 MoE |
| Layer-2 Full MoE Block | `0.997701` | `0.067798` | Attn + Shared/Modality FFN + 16-head MHL-MoE + mHC |
| DMD2 v3 Turbo LoRA (`L2.qkv`) | `0.999999` | `0.001661` | Rank 32, 144 BF16 pairs, `108.00 MiB` VRAM |
| `batch=2` slice 0 vs `batch=1` (Attn / L0) | `1.000000` / `1.000000` | `0.000000` | Exact block-diagonal isolation |
| `--fbc off` vs `--fbc on` (6-step real) | `1.000000` | `0.000000` | Audio guard + high-delta skip safety |

## Build & Run

Requirements: Linux x86-64, NVIDIA Blackwell GPU (`sm_120`), CUDA 13 toolkit, CMake 3.24+, GCC 13+, `liburing` (optional; falls back to `pread`), `ffmpeg`, and Python deps in [tools/requirements-sidecar.txt](tools/requirements-sidecar.txt).

```bash
# Configure, build, and test
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target basalt-magi2 test_dit_blocks_parity test_batch_fbc_parity
ctest --test-dir build -R "magi2_" --output-on-failure

# Convert full 41-shard MAGI-2-NVFP4 checkpoint (disk-safe single-NVMe mode)
python3 tools/convert_magi2/convert_magi2.py \
  --checkpoint /path/to/magi2-nvfp4 \
  --out magi2_nvfp4.basalt \
  --layers all --prune-consumed-shards --min-free-gib 15.0

# Run full 482B 6-step DMD2 Turbo LoRA inference on 12 GB VRAM
./build/basalt-magi2 \
  --pack magi2_nvfp4.basalt \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors \
  --steps 6 --video-shift 7.0 --audio-shift 3.0 \
  --batch 1 --seq-len 17000 --dense-terms 3 \
  --latents-out latents.safetensors --profile

# Decode video/audio latents + mux stereo 44.1 kHz MP4
python3 tools/magi2_sidecar.py decode \
  --latents-in latents.safetensors \
  --video-vae /path/to/turbo_vae \
  --audio-vae /path/to/ear_vae \
  --audio-stats /path/to/audio_latent_stats.safetensors \
  --magi2-ref /path/to/MAGI-2 \
  --out output.mp4 --check-mp4
```

## Documentation & Credits

- Architecture & byte-layout contract: [docs/ARCHITECTURE_MAGI2.md](docs/ARCHITECTURE_MAGI2.md)
- Third-party attribution: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Upstream engine: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
