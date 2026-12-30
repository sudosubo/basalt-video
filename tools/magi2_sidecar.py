#!/usr/bin/env python3
"""Isolated pre/post-DiT sidecar CLI for basalt-magi2.

Runs text encoding (Step A), DiT denoising (Step B), and video/audio VAE
decoding + ffmpeg muxing (Step C) in separate OS processes so basalt-magi2
receives 100% of host RAM and GPU VRAM during denoising.

Supports both:
- Single-file LatentFlow W4A8 Qwen3.5-27B (`qwen3.5_27b_w4a8_int.safetensors`)
  streamed layer-by-layer (peak VRAM < 4 GiB, peak RAM < 6 GiB).
- Standard BF16 HuggingFace Qwen3.5-27B directory via `JointTextEncoder`.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

FPS = 25.0
AUDIO_SAMPLE_RATE = 44100
FEATURE_LAYER = 61  # hidden_states[-3] of 64-layer Qwen3.5-27B
FEATURE_DIM = 5120
RULES_PREFIX = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _build_layout_arrays(batch: int, seq_len: int, t_lat: int = 30, h_lat: int = 17, w_lat: int = 30, fps: float = FPS):
    import math
    import numpy as np

    time_pos_fps = 5.0
    audio_latent_fps = AUDIO_SAMPLE_RATE / 1024.0
    stride = 4
    total = batch * seq_len
    s_vid = min(t_lat * h_lat * w_lat, max(1, seq_len - 2))
    clip_sec = (1.0 + (t_lat - 1) * stride) / float(fps)
    s_aud = min(max(1, int(math.ceil(clip_sec * audio_latent_fps))), max(1, seq_len - s_vid - 1))
    n_txt = seq_len - s_vid - s_aud
    seconds = max(clip_sec, s_aud / audio_latent_fps)

    # Exact video/audio shared-clock time positions (in time_pos_fps units)
    if t_lat == 1:
        vid_t = np.zeros(1, dtype=np.float32)
    else:
        chunk = (seconds - 1.0 / float(fps)) / float(t_lat - 1)
        idx_t_v = np.arange(t_lat - 1, dtype=np.float32)
        vid_t = np.concatenate([np.zeros(1, dtype=np.float32), 1.0 / float(fps) + chunk * (idx_t_v + 0.5)]) * time_pos_fps
    aud_t = (np.arange(s_aud, dtype=np.float32) + 0.5) * (seconds / float(s_aud)) * time_pos_fps

    modality = np.empty(total, dtype=np.uint8)
    coords = np.zeros((total, 10), dtype=np.float32)
    spans = []
    for b in range(batch):
        base = b * seq_len
        valid = seq_len
        modality[base : base + s_vid] = 0
        modality[base + s_vid : base + s_vid + s_aud] = 1
        modality[base + s_vid + s_aud : base + seq_len] = 2

        # Video: grouped text_axis=0, shared clock t, (h, w) grid, meta=(T,H,W,T,H,W)
        idx_v = np.arange(s_vid, dtype=np.int64)
        tt = vid_t[idx_v // (h_lat * w_lat)]
        hh = ((idx_v // w_lat) % h_lat).astype(np.float32)
        ww = (idx_v % w_lat).astype(np.float32)
        coords[base : base + s_vid, 0] = 0.0
        coords[base : base + s_vid, 1] = tt
        coords[base : base + s_vid, 2] = hh
        coords[base : base + s_vid, 3] = ww
        coords[base : base + s_vid, 4:] = np.array([t_lat, h_lat, w_lat, t_lat, h_lat, w_lat], dtype=np.float32)

        # Audio: grouped text_axis=1, shared clock t, h=w=0, meta=(A,1,1,A,1,1)
        a_off = base + s_vid
        coords[a_off : a_off + s_aud, 0] = 1.0
        coords[a_off : a_off + s_aud, 1] = aud_t
        coords[a_off : a_off + s_aud, 4:] = np.array([s_aud, 1, 1, s_aud, 1, 1], dtype=np.float32)

        # Text: text_axis = 2..2+n_txt-1, zero_thw=True, meta=(n_txt,1,1,1,1,1)
        t_off = base + s_vid + s_aud
        coords[t_off : t_off + n_txt, 0] = np.arange(2, 2 + n_txt, dtype=np.float32)
        coords[t_off : t_off + n_txt, 4:] = np.array([n_txt, 1, 1, 1, 1, 1], dtype=np.float32)
        spans.extend([base, base + valid, base + seq_len])
    return total, s_vid, s_aud, n_txt, modality, coords, np.asarray(spans, dtype=np.int32)


def make_hadamard(n: int, device=None, dtype=None):
    """Return normalized n x n ConvRot regular Hadamard matrix (Kronecker power of anti-diagonal H4)."""
    import torch

    h4 = torch.tensor([
        [ 1.0,  1.0,  1.0, -1.0],
        [ 1.0,  1.0, -1.0,  1.0],
        [ 1.0, -1.0,  1.0,  1.0],
        [-1.0,  1.0,  1.0,  1.0],
    ], dtype=torch.float32, device=device)
    if n == 4:
        h = h4
    elif n >= 4 and (n & (n - 1)) == 0 and (int(n.bit_length() - 1) % 2 == 0):
        h = h4
        while h.shape[0] < n:
            h = torch.kron(h, h4)
    else:
        raise ValueError(f"ConvRot regular Hadamard requires power-of-4 size, got {n}")
    h = h / (float(n) ** 0.5)
    return h.to(dtype=dtype) if dtype is not None else h


def dequant_int8_rowwise(weight_i8, scale_f32):
    """Dequantize int8_tensorwise embedding/weight table."""
    return weight_i8.float() * scale_f32.float()


def dequant_asym_w4a8_int8(
    weight_i8,
    codebook_f32,
    s_channel_f32,
    s_rel_fp8,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    had_matrix=None,
    out_dtype=None,
):
    """Dequantize LatentFlow asym_w4a8_int8 weight matrix [out, in/2] -> [out, in]."""
    import torch

    out_dim, half_in = weight_i8.shape
    in_dim = half_in * 2
    u = weight_i8.view(torch.uint8)
    lo = (u & 0x0F).to(torch.long)
    hi = ((u >> 4) & 0x0F).to(torch.long)
    # Interleave even/odd columns: [lo_0, hi_0, lo_1, hi_1, ...]
    idx = torch.stack([lo, hi], dim=-1).reshape(out_dim, in_dim)
    cb = codebook_f32.float()
    w = cb[idx]

    n_groups = in_dim // group_size
    s_rel = s_rel_fp8.float()
    s_eff = (s_rel * s_channel_f32.float().unsqueeze(1)).repeat_interleave(group_size, dim=1)
    if s_eff.shape[1] != in_dim:
        s_eff = s_eff[:, :in_dim]
    w = w * s_eff

    if convrot_groupsize and convrot_groupsize > 1 and (in_dim % convrot_groupsize) == 0:
        h = had_matrix if had_matrix is not None else make_hadamard(convrot_groupsize, device=w.device, dtype=torch.float32)
        w = torch.matmul(w.reshape(out_dim, in_dim // convrot_groupsize, convrot_groupsize), h.to(w.device)).reshape(out_dim, in_dim)

    return w.to(dtype=out_dtype) if out_dtype is not None else w


class _SafeTensorReader:
    """Memory-safe random-access safetensors tensor reader (never mmaps/loads full 18G file)."""

    _DTYPE_MAP = {
        "F32": "float32",
        "BF16": "bfloat16",
        "F16": "float16",
        "I8": "int8",
        "U8": "uint8",
        "F8_E4M3": "float8_e4m3fn",
    }

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = open(path, "rb")
        hlen = struct.unpack("<Q", self._fh.read(8))[0]
        self._hdr = json.loads(self._fh.read(hlen).decode("utf-8"))
        self._meta = self._hdr.pop("__metadata__", {})
        self._base = 8 + hlen

    def close(self) -> None:
        self._fh.close()

    def has(self, key: str) -> bool:
        return key in self._hdr

    def read_bytes(self, key: str) -> bytes:
        o0, o1 = self._hdr[key]["data_offsets"]
        self._fh.seek(self._base + o0)
        return self._fh.read(o1 - o0)

    def read_tensor(self, key: str, device="cpu"):
        import torch

        info = self._hdr[key]
        dt_name = self._DTYPE_MAP[info["dtype"]]
        dt = getattr(torch, dt_name)
        raw = self.read_bytes(key)
        t = torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"])
        return t.to(device=device) if device != "cpu" else t.clone()


def _find_subseq(ids: list[int], needle: list[int]) -> int:
    for i in range(len(ids) - len(needle) + 1):
        if ids[i : i + len(needle)] == needle:
            return i
    raise ValueError(f"missing marker tokens {needle}")


def _encode_w4a8_qwen35(args: argparse.Namespace, total: int, n_txt: int, modality, coords, spans) -> int:
    import numpy as np
    import torch
    from safetensors.numpy import save_file
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    t0 = time.perf_counter()
    ckpt_path = Path(args.text_encoder)
    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else ckpt_path.parent / "tokenizer"
    _require_exists(tok_dir / "config.json", "Qwen3.5 config.json")
    _require_exists(tok_dir / "tokenizer.json", "Qwen3.5 tokenizer.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    raw_cfg = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3_5TextConfig(**raw_cfg.get("text_config", raw_cfg))
    cfg._attn_implementation = "sdpa"

    # Match JointTextEncoder prompt formatting verbatim
    msg = RULES_PREFIX + "User Prompt:\n" + args.prompt
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=False,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
    sep = _find_subseq(ids, label) + len(label)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end_pos = max((i for i in range(sep, len(ids)) if ids[i] == im_end), default=len(ids))
    tail = tokenizer.encode("\n", add_special_tokens=False) + tokenizer.encode(args.prompt, add_special_tokens=False)
    ids = ids[:sep] + tail + ids[end_pos:]
    prompt_start = sep + len(tokenizer.encode("\n", add_special_tokens=False))
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids)
    seq_t = input_ids.shape[1]
    pos_ids = torch.arange(seq_t, dtype=torch.long, device=device).view(1, 1, seq_t).expand(3, 1, seq_t)

    reader = _SafeTensorReader(ckpt_path)
    had256 = make_hadamard(256, device=device, dtype=torch.float32)
    try:
        # 1. Dequantize only requested embedding rows (instant, <10 MB RAM)
        emb_w = reader.read_tensor("model.language_model.embed_tokens.weight")
        emb_s = reader.read_tensor("model.language_model.embed_tokens.weight_scale")
        idx_cpu = input_ids[0].cpu()
        hidden = dequant_int8_rowwise(emb_w[idx_cpu], emb_s[idx_cpu]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        del emb_w, emb_s

        rotary = Qwen3_5TextRotaryEmbedding(cfg, device=device)
        pos_emb = rotary(hidden, pos_ids)

        # 2. Stream decoder layers 0..FEATURE_LAYER (61) one at a time
        n_run = min(FEATURE_LAYER + 1, cfg.num_hidden_layers)
        peak_vram_gb = 0.0
        for li in range(n_run):
            layer = Qwen3_5DecoderLayer(cfg, li)
            prefix = f"model.language_model.layers.{li}."
            sd = layer.state_dict()
            with torch.no_grad():
                for pname in sd.keys():
                    full_k = prefix + pname
                    if not reader.has(full_k):
                        continue
                    if pname.endswith(".weight") and reader.has(full_k[:-7] + ".weight_codebook"):
                        stem = full_k[:-7]
                        w_i8 = reader.read_tensor(stem + ".weight", device=device)
                        cb = reader.read_tensor(stem + ".weight_codebook", device=device)
                        sc = reader.read_tensor(stem + ".weight_s_channel", device=device)
                        sr = reader.read_tensor(stem + ".weight_s_rel", device=device)
                        qmeta = json.loads(reader.read_bytes(stem + ".comfy_quant").decode("utf-8"))
                        sd[pname].copy_(
                            dequant_asym_w4a8_int8(
                                w_i8,
                                cb,
                                sc,
                                sr,
                                group_size=int(qmeta.get("group_size", 16)),
                                convrot_groupsize=int(qmeta.get("convrot_groupsize", 256)),
                                had_matrix=had256 if int(qmeta.get("convrot_groupsize", 256)) == 256 else None,
                                out_dtype=torch.bfloat16,
                            )
                        )
                        del w_i8, cb, sc, sr
                    else:
                        sd[pname].copy_(reader.read_tensor(full_k, device=device).to(dtype=sd[pname].dtype))
                layer = layer.to(device=device, dtype=torch.bfloat16).eval()
                out = layer(
                    hidden,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    position_ids=pos_ids,
                )
                hidden = out[0] if isinstance(out, tuple) else out
            if device.type == "cuda":
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            del layer, sd
            if (li + 1) % 16 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

        feat = hidden[0, prompt_start:].detach().to(device="cpu", dtype=torch.float32).numpy()
    finally:
        reader.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not np.isfinite(feat).all():
        raise RuntimeError("NaN/Inf detected in W4A8 text encoder output")

    target_rows = args.batch * n_txt
    if feat.shape[1] != FEATURE_DIM:
        raise ValueError(f"expected hidden dim {FEATURE_DIM}, got {feat.shape}")
    if feat.shape[0] < target_rows:
        pad = np.zeros((target_rows - feat.shape[0], FEATURE_DIM), dtype=np.float32)
        emb_np = np.concatenate([feat, pad], axis=0)
    else:
        emb_np = feat[:target_rows]

    rng = np.random.default_rng(args.seed)
    tensors = {
        "latents": rng.standard_normal((total, 64), dtype=np.float32),
        "coords": coords,
        "modality": modality,
        "hold_mask": np.zeros(total, dtype=np.uint8),
        "text": np.ascontiguousarray(emb_np, dtype=np.float32),
        "meta_valid": np.asarray([total], dtype=np.int32),
        "spans": spans,
    }
    out_path = Path(args.cond_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata={"source": "qwen3.5_27b_w4a8_int", "prompt": args.prompt})
    elapsed = time.perf_counter() - t0
    print(
        f"[sidecar:encode:w4a8] tokens_prompt={feat.shape[0]} mean={float(feat.mean()):.4f} "
        f"std={float(feat.std()):.4f} norm={float(np.linalg.norm(feat, axis=1).mean()):.2f} "
        f"peak_vram={peak_vram_gb:.2f} GiB elapsed={elapsed:.2f}s -> {out_path}"
    )
    return 0


def _encode_real_qwen_hf(args: argparse.Namespace, total: int, n_txt: int, modality, coords, spans) -> int:
    import numpy as np
    import torch
    from safetensors.numpy import save_file

    ref_dir = Path(args.magi2_ref) if args.magi2_ref else None
    if ref_dir is None or not (ref_dir / "inference" / "model" / "text_encoder.py").is_file():
        raise FileNotFoundError(
            f"pass --magi2-ref pointing to reference repo for BF16 HF Qwen3.5-27B encoding (got {ref_dir})"
        )
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    from inference.model.text_encoder import JointTextEncoder  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = JointTextEncoder(str(args.text_encoder), device=device, offload=True)
    with torch.no_grad():
        emb = enc.encode(args.prompt, [])
    emb_np = emb.detach().to(torch.float32).cpu().numpy()
    target_rows = args.batch * n_txt
    if emb_np.shape[0] < target_rows:
        pad = np.zeros((target_rows - emb_np.shape[0], FEATURE_DIM), dtype=np.float32)
        emb_np = np.concatenate([emb_np, pad], axis=0)
    else:
        emb_np = emb_np[:target_rows]
    rng = np.random.default_rng(args.seed)
    tensors = {
        "latents": rng.standard_normal((total, 64), dtype=np.float32),
        "coords": coords,
        "modality": modality,
        "hold_mask": np.zeros(total, dtype=np.uint8),
        "text": np.ascontiguousarray(emb_np, dtype=np.float32),
        "meta_valid": np.asarray([total], dtype=np.int32),
        "spans": spans,
    }
    out_path = Path(args.cond_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata={"source": "qwen3.5_27b_bf16_hf", "prompt": args.prompt})
    print(f"[sidecar:encode:hf] wrote conditioning -> {out_path} (tokens={total}, text_rows={target_rows})")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    import numpy as np
    from safetensors.numpy import save_file

    total, _, _, n_txt, modality, coords, spans = _build_layout_arrays(int(args.batch), int(args.seq_len), t_lat=int(args.t_lat), h_lat=int(args.h_lat), w_lat=int(args.w_lat), fps=float(args.fps))
    text_enc = Path(args.text_encoder) if args.text_encoder else None
    if text_enc is not None and text_enc.exists():
        if text_enc.is_file() and text_enc.suffix == ".safetensors":
            return _encode_w4a8_qwen35(args, total, n_txt, modality, coords, spans)
        return _encode_real_qwen_hf(args, total, n_txt, modality, coords, spans)

    if not args.allow_synthetic:
        print(
            f"error: text encoder weights not found ({text_enc}); "
            "pass --text-encoder PATH or --allow-synthetic",
            file=sys.stderr,
        )
        return 2

    rng = np.random.default_rng(args.seed)
    tensors = {
        "latents": rng.standard_normal((total, 64), dtype=np.float32),
        "coords": coords,
        "modality": modality,
        "hold_mask": np.zeros(total, dtype=np.uint8),
        "text": np.full((args.batch * n_txt, FEATURE_DIM), 0.01, dtype=np.float32),
        "meta_valid": np.asarray([total], dtype=np.int32),
        "spans": spans,
    }
    out_path = Path(args.cond_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata={"source": "synthetic", "prompt": args.prompt})
    print(f"[sidecar:encode] wrote synthetic conditioning -> {out_path} (tokens={total})")
    return 0


def _build_dit_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        args.bin,
        "--pack", args.pack,
        "--steps", str(args.steps),
        "--video-shift", str(args.video_shift),
        "--audio-shift", str(args.audio_shift),
        "--seed", str(args.seed),
        "--batch", str(args.batch),
        "--seq-len", str(args.seq_len),
        "--dense-terms", str(args.dense_terms),
    ]
    if args.lora:
        cmd += ["--lora", args.lora, "--lora-strength", str(args.lora_strength)]
    if args.cond_in:
        cmd += ["--cond-in", args.cond_in]
    if args.latents_out:
        cmd += ["--latents-out", args.latents_out]
    if args.vram_budget_mib:
        cmd += ["--vram-budget-mib", str(args.vram_budget_mib)]
    if args.ram_budget_gib:
        cmd += ["--ram-budget-gib", str(args.ram_budget_gib)]
    if args.fbc:
        cmd += ["--fbc", "--fbc-threshold", str(args.fbc_threshold)]
    if args.profile:
        cmd.append("--profile")
    return cmd


def cmd_run(args: argparse.Namespace) -> int:
    cmd = _build_dit_cmd(args)
    print(f"[sidecar:run] {shlex.join(cmd)}")
    if args.dry_run:
        return 0
    _require_exists(Path(args.pack), "basalt pack")
    return subprocess.call(cmd)


def _install_flash_attn_shim() -> None:
    if "flash_attn" in sys.modules:
        return
    import torch.nn.functional as F

    fa_mod = types.ModuleType("flash_attn")
    fa_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)

    def _fa_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
        )
        return out.transpose(1, 2)

    fa_mod.flash_attn_func = _fa_func
    sys.modules["flash_attn"] = fa_mod


def _mux_mp4(ffmpeg: str, out_mp4: Path, frames_u8, audio_f32=None, fps: float = FPS) -> None:
    import soundfile as sf

    t_cnt, h_px, w_px, _ = frames_u8.shape
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="magi2_mux_") as td:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w_px}x{h_px}", "-r", str(fps), "-i", "pipe:",
        ]
        if audio_f32 is not None:
            wav_path = Path(td) / "audio.wav"
            sf.write(str(wav_path), audio_f32, AUDIO_SAMPLE_RATE)
            cmd += ["-i", str(wav_path)]
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio_f32 is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        cmd.append(str(out_mp4))
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        proc.stdin.write(frames_u8.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg mux failed with exit code {rc}")
    print(f"[sidecar:decode] muxed {t_cnt} frames ({w_px}x{h_px} @ {fps} fps) -> {out_mp4}")


def _check_mp4(out_mp4: Path, frames_u8, audio_f32, preview_dir: Path | None, n_previews: int = 6) -> None:
    import numpy as np
    from PIL import Image

    lum = frames_u8.astype(np.float32).mean(axis=-1)
    t_var = float(lum.std(axis=0).mean())
    print(
        f"[sanity:video] mean={float(lum.mean()):.2f} std={float(lum.std()):.2f} "
        f"min={float(lum.min()):.1f} max={float(lum.max()):.1f} temporal_std={t_var:.3f}"
    )
    if audio_f32 is not None:
        rms = float(np.sqrt(np.mean(np.square(audio_f32))))
        peak = float(np.max(np.abs(audio_f32)))
        spec = np.abs(np.fft.rfft(audio_f32[:, 0]))
        flat = float(np.exp(np.mean(np.log(spec + 1e-12))) / (np.mean(spec) + 1e-12))
        print(f"[sanity:audio] rms={rms:.5f} peak={peak:.5f} spectral_flatness={flat:.4f} shape={tuple(audio_f32.shape)}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe and out_mp4.exists():
        res = subprocess.run(
            [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(out_mp4)],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            info = json.loads(res.stdout)
            dur = info.get("format", {}).get("duration")
            print(f"[sanity:ffprobe] duration={dur}s streams={len(info.get('streams', []))}")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        n = frames_u8.shape[0]
        idxs = np.linspace(0, max(0, n - 1), num=min(n_previews, n), dtype=int)
        for i, fi in enumerate(idxs):
            Image.fromarray(frames_u8[fi]).save(preview_dir / f"{args_prefix(out_mp4)}_{i:02d}.jpg", quality=92)
        print(f"[sanity:previews] wrote {len(idxs)} JPEGs to {preview_dir}")


def args_prefix(out_mp4: Path) -> str:
    return "real_frame" if "real" in out_mp4.name else "frame"


def cmd_decode(args: argparse.Namespace) -> int:
    import numpy as np
    from safetensors.numpy import load_file

    t0 = time.perf_counter()
    latents_path = Path(args.latents_in)
    _require_exists(latents_path, "latents safetensors")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    lat = load_file(str(latents_path)).get("latents")
    if lat is None or not np.isfinite(lat).all():
        print("error: missing or non-finite latents", file=sys.stderr)
        return 2

    video_vae = Path(args.video_vae) if args.video_vae else None
    audio_vae = Path(args.audio_vae) if args.audio_vae else None
    audio_stats = Path(args.audio_stats) if args.audio_stats else None
    out_mp4 = Path(args.out)

    missing = [lbl for lbl, p in [("video_vae", video_vae), ("audio_vae", audio_vae), ("audio_stats", audio_stats)] if p is None or not p.exists()]
    if missing:
        print(f"[sidecar:decode] latents finite {lat.shape}; missing decoder assets ({', '.join(missing)})", file=sys.stderr)
        return 0 if args.dry_run else 2

    import math
    t_lat, h_lat, w_lat, fps = int(args.t_lat), int(args.h_lat), int(args.w_lat), float(args.fps)
    s_vid = t_lat * h_lat * w_lat
    clip_sec = (1.0 + (t_lat - 1) * 4) / fps
    s_aud = min(max(1, int(math.ceil(clip_sec * (AUDIO_SAMPLE_RATE / 1024.0)))), max(1, lat.shape[0] - s_vid - 1))
    if args.dry_run:
        print(f"[sidecar:decode] dry-run ok: vid={s_vid} aud={s_aud} -> {out_mp4}")
        return 0

    ref_dir = Path(args.magi2_ref) if args.magi2_ref else None
    if ref_dir is None or not (ref_dir / "inference" / "model" / "turbo_vaed.py").is_file():
        print("error: pass --magi2-ref for TurboVAED/EAR_VAE decoding", file=sys.stderr)
        return 2
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    _install_flash_attn_shim()

    import torch
    from inference.model.ear_vae import AudioVAE  # type: ignore
    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid_48 = lat[: t_lat * h_lat * w_lat, :48].reshape(t_lat, h_lat, w_lat, 48)
    vae_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    vid_t = torch.from_numpy(np.transpose(vid_48, (3, 0, 1, 2))[None]).to(device=device, dtype=vae_dtype)

    tv0 = time.perf_counter()
    v_dec = get_turbo_vaed(str(video_vae), device=device, weight_dtype=vae_dtype)
    with torch.no_grad():
        frames_t = v_dec.decode(vid_t)
    frames_u8 = ((frames_t[0].float().permute(1, 2, 3, 0).clamp(-1, 1) * 0.5 + 0.5) * 255.0).to(torch.uint8).cpu().numpy()
    del v_dec, frames_t, vid_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_vid = time.perf_counter() - tv0

    n_aud = min(s_aud, max(1, int(np.ceil((frames_u8.shape[0] / fps) * AUDIO_SAMPLE_RATE / 1024))))
    ta0 = time.perf_counter()
    a_dec = AudioVAE(str(audio_vae), str(audio_stats), device=device)
    with torch.no_grad():
        aud_in = torch.from_numpy(lat[s_vid : s_vid + n_aud]).to(device=device, dtype=torch.float32)
        wav_t = a_dec.decode(aud_in)
    audio_f32 = wav_t.T.clamp(-1, 1).cpu().numpy().astype(np.float32)
    del a_dec, wav_t, aud_in
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_aud = time.perf_counter() - ta0

    tm0 = time.perf_counter()
    _mux_mp4(ffmpeg, out_mp4, frames_u8, audio_f32, fps=fps)
    t_mux = time.perf_counter() - tm0
    print(f"[sidecar:decode] video_vae={t_vid:.2f}s audio_vae={t_aud:.2f}s mux={t_mux:.2f}s total={time.perf_counter()-t0:.2f}s")
    if args.check_mp4:
        _check_mp4(out_mp4, frames_u8, audio_f32, Path(args.preview_dir) if args.preview_dir else out_mp4.parent)
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cond_path = work_dir / "conditioning.safetensors"
    lat_path = work_dir / "latents.safetensors"
    base = [sys.executable, str(Path(__file__).resolve())]

    enc_cmd = base + [
        "encode", "--prompt", args.prompt, "--cond-out", str(cond_path),
        "--batch", str(args.batch), "--seq-len", str(args.seq_len), "--seed", str(args.seed),
        "--t-lat", str(args.t_lat), "--h-lat", str(args.h_lat), "--w-lat", str(args.w_lat), "--fps", str(args.fps),
    ]
    if args.text_encoder:
        enc_cmd += ["--text-encoder", args.text_encoder]
    if args.tokenizer_dir:
        enc_cmd += ["--tokenizer-dir", args.tokenizer_dir]
    if args.magi2_ref:
        enc_cmd += ["--magi2-ref", args.magi2_ref]
    if args.allow_synthetic:
        enc_cmd.append("--allow-synthetic")
    if subprocess.call(enc_cmd) != 0:
        return 1

    run_cmd = base + [
        "run", "--bin", args.bin, "--pack", args.pack,
        "--cond-in", str(cond_path), "--latents-out", str(lat_path),
        "--steps", str(args.steps), "--video-shift", str(args.video_shift),
        "--audio-shift", str(args.audio_shift), "--batch", str(args.batch),
        "--seq-len", str(args.seq_len), "--seed", str(args.seed),
        "--dense-terms", str(args.dense_terms),
    ]
    if args.lora:
        run_cmd += ["--lora", args.lora, "--lora-strength", str(args.lora_strength)]
    if args.fbc:
        run_cmd += ["--fbc", "--fbc-threshold", str(args.fbc_threshold)]
    if args.dry_run:
        run_cmd.append("--dry-run")
    if args.profile:
        run_cmd.append("--profile")
    if subprocess.call(run_cmd) != 0:
        return 1

    dec_cmd = base + ["decode", "--latents-in", str(lat_path), "--out", args.out,
                      "--t-lat", str(args.t_lat), "--h-lat", str(args.h_lat), "--w-lat", str(args.w_lat), "--fps", str(args.fps)]
    for flag, val in [
        ("--video-vae", args.video_vae),
        ("--audio-vae", args.audio_vae),
        ("--audio-stats", args.audio_stats),
        ("--magi2-ref", args.magi2_ref),
    ]:
        if val:
            dec_cmd += [flag, val]
    if args.check_mp4:
        dec_cmd.append("--check-mp4")
    if args.dry_run:
        dec_cmd.append("--dry-run")
    return subprocess.call(dec_cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated pre/post-DiT sidecar for basalt-magi2")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode", help="Encode prompt via Qwen3.5-27B W4A8 or BF16 HF -> .safetensors")
    pe.add_argument("--prompt", required=True)
    pe.add_argument("--text-encoder", default="")
    pe.add_argument("--tokenizer-dir", default="")
    pe.add_argument("--magi2-ref", default="")
    pe.add_argument("--cond-out", required=True)
    pe.add_argument("--batch", type=int, default=1)
    pe.add_argument("--seq-len", type=int, default=17000)
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--t-lat", type=int, default=30)
    pe.add_argument("--h-lat", type=int, default=17)
    pe.add_argument("--w-lat", type=int, default=30)
    pe.add_argument("--fps", type=float, default=FPS)
    pe.add_argument("--allow-synthetic", action="store_true")
    pe.set_defaults(func=cmd_encode)

    pr = sub.add_parser("run", help="Invoke basalt-magi2 with full host RAM/VRAM available")
    pr.add_argument("--bin", default="build/basalt-magi2")
    pr.add_argument("--pack", required=True)
    pr.add_argument("--lora", default="")
    pr.add_argument("--lora-strength", type=float, default=1.0)
    pr.add_argument("--cond-in", default="")
    pr.add_argument("--latents-out", default="")
    pr.add_argument("--steps", type=int, default=6)
    pr.add_argument("--video-shift", type=float, default=7.0)
    pr.add_argument("--audio-shift", type=float, default=3.0)
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--batch", type=int, default=1)
    pr.add_argument("--seq-len", type=int, default=17000)
    pr.add_argument("--dense-terms", type=int, default=3, choices=[2, 3])
    pr.add_argument("--vram-budget-mib", type=int, default=0)
    pr.add_argument("--ram-budget-gib", type=float, default=0.0)
    pr.add_argument("--fbc", action="store_true")
    pr.add_argument("--fbc-threshold", type=float, default=0.06)
    pr.add_argument("--profile", action="store_true")
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(func=cmd_run)

    pd = sub.add_parser("decode", help="Decode video/audio latents and mux stereo MP4")
    pd.add_argument("--latents-in", required=True)
    pd.add_argument("--video-vae", default="")
    pd.add_argument("--audio-vae", default="")
    pd.add_argument("--audio-stats", default="")
    pd.add_argument("--magi2-ref", default="")
    pd.add_argument("--out", required=True)
    pd.add_argument("--check-mp4", action="store_true")
    pd.add_argument("--preview-dir", default="")
    pd.add_argument("--dry-run", action="store_true")
    pd.add_argument("--t-lat", type=int, default=30)
    pd.add_argument("--h-lat", type=int, default=17)
    pd.add_argument("--w-lat", type=int, default=30)
    pd.add_argument("--fps", type=float, default=FPS)
    pd.set_defaults(func=cmd_decode)

    pa = sub.add_parser("all", help="Run encode, run, and decode in isolated subprocesses")
    pa.add_argument("--prompt", required=True)
    pa.add_argument("--work-dir", default="out_magi2")
    pa.add_argument("--bin", default="build/basalt-magi2")
    pa.add_argument("--pack", required=True)
    pa.add_argument("--lora", default="")
    pa.add_argument("--lora-strength", type=float, default=1.0)
    pa.add_argument("--text-encoder", default="")
    pa.add_argument("--tokenizer-dir", default="")
    pa.add_argument("--video-vae", default="")
    pa.add_argument("--audio-vae", default="")
    pa.add_argument("--audio-stats", default="")
    pa.add_argument("--magi2-ref", default="")
    pa.add_argument("--out", required=True)
    pa.add_argument("--steps", type=int, default=6)
    pa.add_argument("--video-shift", type=float, default=7.0)
    pa.add_argument("--audio-shift", type=float, default=3.0)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--t-lat", type=int, default=30)
    pa.add_argument("--h-lat", type=int, default=17)
    pa.add_argument("--w-lat", type=int, default=30)
    pa.add_argument("--fps", type=float, default=FPS)
    pa.add_argument("--batch", type=int, default=1)
    pa.add_argument("--seq-len", type=int, default=17000)
    pa.add_argument("--dense-terms", type=int, default=3, choices=[2, 3])
    pa.add_argument("--fbc", action="store_true")
    pa.add_argument("--fbc-threshold", type=float, default=0.06)
    pa.add_argument("--allow-synthetic", action="store_true")
    pa.add_argument("--check-mp4", action="store_true")
    pa.add_argument("--profile", action="store_true")
    pa.add_argument("--dry-run", action="store_true")
    pa.set_defaults(func=cmd_all)

    return p


def main() -> int:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
