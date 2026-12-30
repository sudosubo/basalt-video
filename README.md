# basalt-video

**Run the 482B MAGI-2 audio-video MoE DiT on a single 12 GB Blackwell GPU (`sm_120`).**

`basalt-video` adapts [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (Blackwell NVFP4 MoE engine) to execute `mesmertech/MAGI-2-NVFP4` (40 layers, hidden size 6144, dense layers `0/1/38/39`, 16-head MHL-MoE layers `2–37`) with a VRAM-pinned 6-step DMD2 Turbo LoRA, activation-first 3-tier cyclic streaming (`NVMe O_DIRECT -> pinned RAM -> VRAM`), cross-clip MoE batching (`--batch 1..4`), and an optional Audio-Guarded First-Block Cache (`--fbc`).

> **Attribution:** Built on top of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). All MAGI-2 math is implemented cleanly in C++/CUDA from first principles under `src/models/magi2/`, `src/streaming/`, and `src/diffusion/`.

## Architecture

- **Activation-first dynamic tier planner (`src/streaming/tier_planner.cpp`)** — reserves CUDA/cuBLAS context (`1024 MiB`), adapters, DMD2 LoRA (`108 MiB`), full activation arenas for `(batch, seq_len)`, and double-buffered streaming rings **before** opportunistically pinning dense or MoE non-expert weights. Prevents 12 GB OOM up to `batch=4, S=17,000` (`68,000` tokens).
- **Decoupled 3-tier cyclic streamer (`src/streaming/cyclic_streamer.cpp`)** — 8-slot pinned-host `O_DIRECT` / `io_uring` staging ring feeding a 2-slot VRAM H2D ring overlapped with compute. Uses a static pinned-RAM prefix for hot MoE heads (zero LRU thrashing).
- **MAGI-2 DiT kernels (`src/models/magi2/`)** — 4-stream mHC Sinkhorn-Knopp residual mixing (`mhc_ops.cu`), Fourier RoPE & adapter/time overlays (`rope_ops.cu`), tiled Flash GQA (64Q/8KV, `head_dim=128`) with learned per-head attention sinks folded into online softmax (`gqa_sink_attn.cu`), 3-term W4A12 dense projections, and 16-head MHL-MoE dispatch (`mhl_moe.cu`) with internal token slicing (`<= 8,500` tokens/slice).
- **VRAM-pinned DMD2 Turbo LoRA & dual-schedule Euler loop (`src/diffusion/`)** — applies rank-32 BF16 LoRA deltas (`144` pairs, layers `2–37`, `108 MiB`) alongside NVFP4 linear projections without repacking weights. Shifts video (`7.0`) and audio (`3.0`) flow-matching schedules independently.
- **Cross-clip MoE batching & Audio-Guarded FBC** — `--batch N` runs attention/mHC block-diagonally per clip while routing all `N` clips jointly through `MhlMoeRunner` in one SSD sweep. `--fbc` skips redundant MoE sweeps on low-delta steps while guarding audio tokens against spikes.
- **Isolated pre/post-DiT sidecar (`tools/magi2_sidecar.py`)** — runs prompt encoding (`encode`), `basalt-magi2` denoising (`run`), and video/audio VAE decoding + `ffmpeg` muxing (`decode`) in separate OS processes so the DiT gets 100% of host RAM and VRAM.

## Numerical Parity (vs `SandAI-org/MAGI-2` + `nvfp4.py`)

| Check | `cos_sim` | `rel_l2` | Notes |
| --- | ---: | ---: | --- |
| 4-stream mHC (`inp` / `out`) | `0.999997` / `0.999997` | `0.002488` / `0.002644` | Sinkhorn-Knopp + `H_pre`/`H_post`/`H_res` |
| Flash GQA + learned sink (2-clip) | `0.999997` | `0.002286` | Block-diagonal, `pad_max=0.000000` |
| SwiGLU7 | `1.000000` | `0.000000` | Exact |
| Layer-0 Dense (full block) | `0.999974` | `0.007313` | 3-term W4A12 dense decomposition |
| Layer-1 Dense (full block) | `0.999967` | `0.008344` | 3-term W4A12 dense decomposition |
| Layer-2 MHL-MoE (routed only, `S=4096`) | `0.999946` | `0.010383` | 2-term W4A8 MoE |
| Layer-2 Full MoE Block | `0.997701` | `0.067798` | Attn + Shared/Modality FFN + 16-head MHL-MoE + mHC |
| DMD2 v3 Turbo LoRA (`L2.qkv`) | `0.999999` | `0.001661` | Rank 32, 144 BF16 pairs, `108.00 MiB` VRAM |
| `batch=2` slice 0 vs `batch=1` (Attn / L0) | `1.000000` / `1.000000` | `0.000000` | Exact block-diagonal isolation |
| FBC Audio Guard | — | — | Quiet `dv=0.0078 da=0.0078` (HIT); spike `da=0.1016` (MISS) |

## RTX 5070 Benchmarks (12 GB VRAM / 62 GiB DDR5 / NVMe)

> **Measurement note:** All full 40-layer timings below are **40-layer cyclic projections** (`--bench-40layer-cyclic`) replaying real converted Layer 0/1/2 NVFP4 weights in `magi2_L0_L2_test.basalt` across 40 layers with real `O_DIRECT` cache-cold reads (measured while shards `32/41` continue downloading).

| Configuration (`S=17,000`/clip) | Total Tokens | Step Time | Projected 6-Step | Time / Clip / Step | `dense` / `moe` / `nvme` (ms) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `batch=1` (baseline) | 17,000 | `53.87 s` | `5.39 min` | `53.87 s` | `— / 52,218.9 / 46,312.0` | `—` |
| `batch=1` (overlapped pipeline) | 17,000 | `55.72 s`* | `5.57 min` | `55.72 s` | `1,604.4 / 54,070.3 / 50,149.9` | `7.88 GiB` |
| `batch=2` (cross-clip MoE) | 34,000 | **`67.95 s`** | `6.80 min` (2 clips) | **`33.98 s`** | `3,213.4 / 64,657.1 / 45,357.2` | `8.18 GiB` |
| `batch=4` (cross-clip MoE) | 68,000 | **`106.97 s`** | `10.70 min` (4 clips) | **`26.74 s`** (**2.08×**) | `6,446.7 / 100,355.9 / 60,025.6` | `10.81 GiB` |

*\*Stall gap (`moe - nvme`) dropped from `5,906.9 ms` to `3,920.4 ms` (~2.0 s/step saved); raw NVMe read time fluctuated during concurrent background shard downloads.*

- **Sustained Layer-2 streaming microbenchmark** (`16` heads, `7.248 GB`): **`6.21 GB/s`** NVMe `O_DIRECT -> Pinned RAM -> VRAM` (`1,167.15 ms`), **`25.63 GB/s`** `Pinned RAM -> VRAM` (`282.76 ms`).
- **2-step cyclic smoke run** (`S=256`, DMD2 LoRA): step 1 `54.36 s`, step 2 `52.49 s`, constant **`3.41 GiB`** VRAM (zero leaks).

## Build & Run

Requirements: Linux x86-64, NVIDIA Blackwell GPU (`sm_120`), CUDA 13 toolkit, CMake 3.24+, GCC 13+, `liburing` (optional; falls back to `pread`), and `ffmpeg` (for MP4 muxing).

```bash
# Configure and build magi2 targets
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target basalt-magi2 test_dit_blocks_parity test_batch_fbc_parity

# Run MAGI-2 test suite
ctest --test-dir build -R "magi2_" --output-on-failure

# Convert downloaded MAGI-2-NVFP4 shards into an O_DIRECT-aligned .basalt pack
python3 tools/convert_magi2/convert_magi2.py --src /path/to/magi2-nvfp4 --out magi2_nvfp4.basalt --verify

# Benchmark 40-layer cyclic sweep on RTX 5070
./build/basalt-magi2 \
  --pack magi2_L0_L2_test.basalt \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors \
  --bench-40layer-cyclic --batch 4 --seq-len 17000 --steps 1 --profile

# Full isolated sidecar pipeline (dry-run preview)
python3 tools/magi2_sidecar.py all \
  --prompt "A cinematic drone shot over misty mountains" \
  --pack magi2_nvfp4.basalt --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors \
  --out out.mp4 --allow-synthetic --dry-run
```

## Documentation & Credits

- Architecture & byte-layout contract: [docs/ARCHITECTURE_MAGI2.md](docs/ARCHITECTURE_MAGI2.md)
- Third-party attribution: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Upstream engine: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
