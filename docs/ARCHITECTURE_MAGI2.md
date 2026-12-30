# MAGI-2 Architecture & NVFP4 Byte-Layout Specification

Specification derived from `jesdga95/basalt` and `mesmertech/MAGI-2-NVFP4` tensor contracts.
- `basalt-video` (`upstream/HEAD` `3e8961f41db3afdb58dbabb6a46c82678f37f256`)
- `magi2-ref` (`SandAI-org/MAGI-2` `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c`)
- `weights/magi2-nvfp4/` (`model.safetensors.index.json`, `nvfp4.py`, shards `00001`–`00004`, `audio_latent_stats.safetensors`)
- `weights/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`

## 1. Environment & Toolchain Facts (`pop-os` / `workpc`)

- **GPU:** NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, compute capability `12.0` / `sm_120`, driver `595.104.02`)
- **CUDA:** `/usr/local/cuda/bin/nvcc` (`13.3.73`)
- **Host Compiler / Build:** `g++ 13.3.0`, `cmake 3.28.3`, `ninja`, `uv 0.12.19`, `aria2c`, `curl`
- **CPU RAM / Disk:** `62 GiB` usable DDR5 RAM, `548 GB` free NVMe on `/`
- **`liburing.h`:** Absent (`/usr/include/liburing.h` missing); Linux `basalt::platform::DirectFile` (`src/platform/direct_file_posix.cpp`) probes `<linux/io_uring.h>` via raw syscalls (`__NR_io_uring_setup` / `enter` / `register`) and falls back to `O_DIRECT` `pread` worker threads cleanly.

## 2. Ground-Truth Tensor Schema & Shard Measurements

`model.safetensors.index.json` lists **1,984 tensors** across **41 shards**, totaling **272,247,008,400 bytes (253.55 GiB)**.

| Shard(s) | Layer / Component | Tensors / Shard | Raw Bytes / Shard | Breakdown (Measured from Safetensors Headers) |
|---|---|---|---|---|
| `00001` | `pre_adapter` + `post_adapter` | 8 | 525,631,488 B (data) | `text_embedder.weight` F32 `[24576, 5120]` = 503,316,480 B; `audio_embedder` + `video_embedder` + `final_linear_{video,audio}` = 22,315,008 B |
| `00002`, `00003`, `00040`, `00041` | Dense `mm_layers` (`L0`, `L1`, `L38`, `L39`) | 26 | 719,736,348 B (data) | `non_expert_attn_mlp` (NVFP4, 3-modality stacked) = 705,429,852 B; `mhc_norms` (F32) = 14,306,496 B |
| `00004`–`00039` | MoE layers (`L2`–`L37`, 36 layers) | 52 | 7,467,845,320 B (data) | Routed `moe_mlp.W_{gate_up,down}` = 7,247,790,160 B (incl. 80 B `comfy_quant`); `router` = 8,404,992 B; non-expert attn/shared/modality/split/merge = 206,832,056 B; `mhc_norms` = 4,818,112 B |
| `audio_latent_stats.safetensors` | Audio VAE normalization | 2 | 512 B (data) | `mean` F32 `[64]`, `std` F32 `[64]` |
| `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` | DMD2 Turbo LoRA (rank 32, alpha 32.0, `dmd2_4step`, BF16) | 288 | 113,262,592 B (data) | 36 MoE layers (`L2`–`L37`) x 4 modules (`attention.linear_{qkv,proj}`, `mlp.shared_{gate_up,down}_proj`) x (`lora_A`, `lora_B`) |

### Exact Layer-2 Routed MoE Tensor Shapes (`model-00004-of-00041.safetensors`)

- `block.layers.2.mlp.moe_mlp.router.weight`: `F32 [4096, 512]` (8,388,608 B) — 16 heads x 256 experts x `d_head=512`
- `block.layers.2.mlp.moe_mlp.router.expert_bias`: `F32 [4096]` (16,384 B)
- `block.layers.2.mlp.moe_mlp.W_gate_up.weight`: `U8 [4096, 4096, 256]` (4,294,967,296 B) — `[E, 2*ff, d_head/2]` (`ff=2048`, `d_head=512`)
- `block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale`: `F8_E4M3 [4096, 4096, 32]` (536,870,912 B)
- `block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale_2`: `F32 [4096]` (16,384 B) — shared per-expert scale for gate & up
- `block.layers.2.mlp.moe_mlp.W_down.weight`: `U8 [4096, 512, 1024]` (2,147,483,648 B) — `[E, d_head, ff/2]`
- `block.layers.2.mlp.moe_mlp.W_down.weight_scale`: `F8_E4M3 [4096, 512, 128]` (268,435,456 B)
- `block.layers.2.mlp.moe_mlp.W_down.weight_scale_2`: `F32 [4096]` (16,384 B)

## 3. Byte-Layout Compatibility Matrix (`mesmertech/MAGI-2-NVFP4` vs Basalt)

Basalt provides two Blackwell (`sm_120`) NVFP4 storage contracts:
- **Routed MoE (`block_nvfp4`, ggml type 40):** Used by `basalt::prefill::fp4` (`src/prefill/moe_fp4.cu`, `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`). Each 64-element block is 36 bytes (`uint8_t d[4]` UE4M3 scales + `uint8_t qs[32]` E2M1 codes); each expert is `[gate | up | down | 16B FP32 tail {s_gate, s_up, s_down, 0}]` aligned to 144 bytes.
- **Dense Linears (`NVFP4_PLANES`, type 45):** Used by `basalt::kernels::nvfp4p` (`include/basalt/kernels/nvfp4_planes.hpp`) and `window_gemm_nvfp4.cu` (`codes [rows][K/2]` + cuBLAS-tiled `scales [rows * K / 16]` + separate `scale`).

| Dimension | `mesmertech/MAGI-2-NVFP4` (`nvfp4.py`) | Basalt `block_nvfp4` (MoE `moe_fp4`) & `NVFP4_PLANES` (Dense) | Status | Action / Contract |
|---|---|---|---|---|
| **E2M1 nibble packing** | `nvfp4.py:42`: `(code[..., ::2] << 4) | code[..., 1::2]` — even element `2j` in **high** nibble, odd `2j+1` in **low** nibble. | **Low-nibble-first**: `NVFP4_PLANES` has `2j` low, `2j+1` high (`nvfp4_planes.hpp:8`). `block_nvfp4` has `qs[8*s + j]` = `val[16*s+j]` low, `val[16*s+j+8]` high (`ggml_common.h:162`). | `PACK_TIME_TRANSFORM` | Swap nibbles `(b >> 4) | ((b & 0xF) << 4)` for dense `NVFP4_PLANES`; swap + re-pair `j` with `j+8` across 16-element sub-blocks for MoE `block_nvfp4`. |
| **Matrix orientation** | Row-major `[E, N_out, K_in]` (`nvfp4.py:1`). `W_gate_up` is `[4096, 4096, 256]`, `W_down` is `[4096, 512, 1024]`. | Row-major `[N_out, K_in]`, grouped per expert as `[gate | up | down | tail]`. | `DIRECT_MATCH` | No matrix transpose required. Concatenate `gate` (`[2048, 512]`), `up` (`[2048, 512]`), and `down` (`[512, 2048]`) per expert. |
| **Block scale group size** | 16 elements per FP8 scale (`nvfp4.py:32`). | 16 elements per FP8 scale (`QK_NVFP4_SUB = 16`, 4 sub-blocks per 64-element block). | `DIRECT_MATCH` | 1:1 scale count (`32` scales/row for `K=512`, `128` scales/row for `K=2048`). |
| **FP8 scale dtype** | `torch.float8_e4m3fn` (`E4M3FN`: max 448, `0x7F`/`0xFF` NaN; clamped non-negative in `[0, 448]`). | `UE4M3` (`nvfp4_scale_dev` / PTX `.ue4m3`: bit 7 ignored, `0x7F` treated as 0). Non-negative `E4M3FN` codes `0x00..0x7E` are bitwise identical. | `DIRECT_MATCH` | Converter asserts `(scale & 0x80) == 0` and `scale != 0x7F` to guarantee exact bitwise equivalence. |
| **Block scale swizzle** | `nvfp4.py:21-28`: cuBLAS 128x4 tile order `permute(0, 1, 4, 3, 2, 5)` -> `(r%32)*16 + ((r%128)//32)*4 + g%4`. | **Dense `NVFP4_PLANES`:** identical (`nvfp4_planes.hpp:35`). **MoE `block_nvfp4`:** untiled 4-scale header per 64-value block. | `DIRECT_MATCH` (Dense) / `PACK_TIME_TRANSFORM` (MoE) | Keep swizzled scales verbatim for dense `NVFP4_PLANES`; unswizzle 128x4 tiles to `[rows, K/16]` and pack 4 bytes per `block_nvfp4` for MoE. |
| **FP32 global tensor scales** | `W_gate_up.weight_scale_2` is `F32 [4096]` (one scale shared by gate & up); `W_down.weight_scale_2` is `F32 [4096]`. | 16-byte FP32 tail `{s_gate, s_up, s_down, 0}` at `tail_off` per expert blob (`moe_ffn.hpp:7`). | `PACK_TIME_TRANSFORM` | Emit `{w_gu_scale2[e], w_gu_scale2[e], w_dn_scale2[e], 0.0f}` at the end of each expert blob. |
| **Dims & alignment** | MoE: `d_head=512`, `d_expert=2048`. Dense: all dims multiples of 128/64 (`6144`, `8192`, `10240`, `16384`, `18432`, `30720`, `98304`). | `moe_fp4` requires `w_rows % 128 == 0`, `w_cols % 64 == 0`, `(w_cols/64 * 36) % 8 == 0`, blob stride aligned to 144 B (`lcm(36,16)`). | `DIRECT_MATCH` | `d_head=512`, `d_expert=2048` satisfy all multiples (`512%128==0`, `2048%128==0`, `row_bytes=288, 1152`). Expert blob = `1,769,488 B` -> `1,769,616 B` (144 B aligned); 256 experts/head = `453,021,696 B` (~432.03 MiB); padded to 4096 B per head (`453,025,792 B`) for `O_DIRECT`. |
| **16-head MHL-MoE routing & `swiglu7`** | `magi2.py:189-265`: 16 heads (`n=256` experts/head), sigmoid scores + `expert_bias` for top-8, L1-norm * `5.16`; `swiglu7_pair`: `clamp(g, max=7) * sigmoid(1.702*g) * (clamp(u, -7, 7) + 1)`. | `moe_fp4::plan_blocks` supports `n <= 1024` (matches `n=256` per head!). `flat_gate` (`moe_fp4_gemm.cuh:88`) implements `swiglu_limit` with `1.0*g` and `*u`, lacking `1.702` & `+1`. | `KERNEL_CHANGE_REQUIRED` | Implement 16-head sigmoid+bias top-8 router in `src/models/magi2/`; add isolated `bool swiglu7` branch in `basalt::prefill::fp4::Product` / `flat_gate`. |

## 4. Exact 12 GB VRAM + 64 GB RAM Memory Budget

Computed directly from the measured shard headers above (`basalt` `block_nvfp4` format):

### Totals Across Full 40-Layer Model + DMD2 LoRA
- **Pre/Post Adapters (`00001`):** `525,631,488 B` (`501.28 MiB`) — of which `text_embedder.weight` is `503,316,480 B` (`480.00 MiB`, run once pre-denoise and offloaded), leaving **`22,315,008 B` (`21.28 MiB`)** resident during denoising.
- **4 Dense `mm_layers` (`L0, L1, L38, L39`):** `4 * 719,736,348 B` = **`2,878,945,392 B` (`2,745.58 MiB` = `2.681 GiB`)**.
- **36 MoE Non-Expert Weights (`L2–L37`):** `36 * 220,055,160 B` = **`7,921,985,760 B` (`7,555.00 MiB` = `7.378 GiB`)** (`209.86 MiB/layer`).
- **DMD2 Turbo LoRA (`v3_4-6step`, BF16, rank 32):** **`113,262,592 B` (`108.02 MiB` = `0.105 GiB`)**.
- **36 MoE Routed Experts (`L2–L37`, 4096 experts/layer, `1,769,616 B/expert`):** `36 * 7,248,347,136 B` = **`260,940,496,896 B` (`243.02 GiB`)** (`6.7505 GiB/layer`, `432.03 MiB/head` across 16 heads).

### Tiered Placement Policy (RTX 5070 11.94 GiB VRAM + 62 GiB DDR5 RAM + NVMe)
Because all 4 dense layers + all 36 MoE non-expert blocks + LoRA total `10.185 GiB` (leaving insufficient room for activations + ring buffers on 12 GB), we apply static prefix pinning to non-expert blocks alongside the 2-slot MoE head ring:
1. **Always-Pinned VRAM (`~9.13 GiB` weights + `~1.25 GiB` rings = `~10.38 GiB`, leaving `~1.56 GiB` for CUDA context + activations; or pin `L2–L27` = `8.31 GiB` leaving `~2.38 GiB` for 720p/17k-token activations):**
   - `post_adapter` + `audio/video_embedder`: `21.28 MiB` (`0.021 GiB`)
   - DMD2 Turbo LoRA (all 288 tensors, `L2–L37`): `108.02 MiB` (`0.105 GiB`)
   - All 4 Dense `mm_layers` (`L0, L1, L38, L39`): `2,745.58 MiB` (`2.681 GiB`)
   - Static VRAM prefix of MoE non-expert blocks (`L2–L31`, 30 layers x `209.86 MiB`): `6,295.74 MiB` (`6.148 GiB`)
   - **2-slot VRAM Non-Expert Staging Buffer** (`L32–L37`): `2 * 209.86 MiB` = `419.72 MiB` (`0.410 GiB`)
   - **2-slot VRAM MoE-Head Ring Buffer** (1 head = 256 experts): `2 * 432.03 MiB` = `864.07 MiB` (`0.844 GiB`)
2. **Static Pinned-RAM Prefix (`~49.3 GiB` out of `62 GiB` DDR5 RAM, leaving `~12.7 GiB` for OS/engine/workspace):**
   - Streamed MoE non-expert layers (`L32–L37`, 6 layers): `1.23 GiB`
   - **7 full MoE layers routed experts (`L2–L8`, 112 heads):** `7 * 6.7505 GiB` = `47.25 GiB`
   - **2-slot Pinned Host Staging Ring** (`O_DIRECT` DMA target): `2 * 432.03 MiB` = `0.84 GiB`
3. **NVMe-Resident Tier (streamed per denoising step via `O_DIRECT` -> Pinned RAM -> `cudaMemcpyAsync`):**
   - Remaining **29 MoE layers (`L9–L37`, 464 heads)**: `29 * 6.7505 GiB` = **`195.76 GiB` per step** (**`1,174.6 GiB` across a 6-step DMD2 trajectory**).

## 5. `.basalt` MAGI-2 Pack Extension & 3-Stage Cyclic Streamer Design

- **`.basalt` Container:** Reuses Basalt's `BASALTMF` container (`SECTION_ALIGN = 2 MiB`, version 2 for single-file / partial test packs, version 3 multi-part for full 254 GiB packs).
- **Sections Added for `magi2`:**
  - `meta` (JSON): architecture config (`num_layers=40`, `hidden=6144`, `num_heads_q=64`, `num_heads_kv=8`, `head_dim=128`, `moe_heads=16`, `moe_experts=256`, `top_k=8`, `route_scale=5.16`, `d_head=512`, `d_expert=2048`), packed layer indices (supports partial packs e.g. `--layers 0,1,2`), and LoRA compatibility metadata.
  - `dense.index` + `dense`: 4096-byte aligned non-expert tensors (adapters, norms, mHC matrices, attention/MLP `NVFP4_PLANES`, routers).
  - `experts.layout` (JSON): per `(layer, head)` byte offset (4096-byte aligned inside `experts` section for zero-copy `O_DIRECT` reads), `expert_stride = 1,769,616 B`, `experts_per_head = 256`, `head_bytes = 453,021,696 B`, `head_aligned_bytes = 453,025,792 B`, SHA-256 digests.
  - `experts`: contiguous sequence of 4096-aligned MoE head blobs (`256` `block_nvfp4` experts per head).
- **3-Stage Cyclic Layer/Head Streamer (`src/streaming/`):**
  - **Tier 1 (NVMe -> Pinned Host Ring):** `basalt::platform::DirectFile` (`O_DIRECT`, `4096`-aligned offsets and `cudaHostAlloc` pinned staging slots) prefetches head `h + 1` (and next layer `L + 1`) asynchronously on a dedicated I/O worker thread.
  - **Tier 2 (Pinned RAM -> VRAM Ring):** Dedicated non-blocking `cudaMemcpyAsync` H2D stream copies the next head into the alternating slot `slot = idx & 1` of the 2-slot VRAM ring buffer, synchronized with lightweight `cudaEvent_t` barriers (`ready_for_compute[slot]`, `compute_done[slot]`) so H2D transfer overlaps 100% with `moe_fp4` compute on the compute stream.
  - **Static Prefix Policy:** Head indices `< pinned_heads` resolve directly to pre-allocated `cudaHostAlloc` pointers (zero NVMe read), while indices `>= pinned_heads` cycle deterministically through the host `O_DIRECT` staging slots (zero LRU thrashing).

## 6. `mHC` & Diffusion Schedule Notes

- `magi2.py:299-330` computes RMSNorm over `[T, 4*6144]` (`eps=1e-6`), projects to `24` logits (`+ bias`), applies `pre = sigmoid(pre)`, `post = 2*sigmoid(post)`, `m = softmax(res) + 1e-12`, and runs 20 Sinkhorn iterations (`dim=-2` then `dim=-1`). Basalt `mhc.cu` supports `n_embd = 6144` (`flat / kHcSplits / 4 = 768 <= kHcMaxV * kThreads`); minor Sinkhorn row/col order and `hc_eps` differences will be aligned in Milestone 2.
- Dual flow-matching Euler schedule (`pipeline.py:168-202`): `schedule = linspace(1.0, 0.0, steps + 1)`, `t_shifted = shift * t / (1 + (shift - 1) * t)` with `video_shift = 7.0`, `audio_shift = 3.0`, no CFG, `x <- x - v(x, t) * (t - t_next)`.
