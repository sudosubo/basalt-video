#!/usr/bin/env python3
"""Isolated pre/post-DiT sidecar CLI for basalt-magi2.

Runs text encoding (Step A), DiT denoising (Step B), and video/audio VAE
decoding + ffmpeg muxing (Step C) in separate OS processes so basalt-magi2
receives 100% of host RAM and GPU VRAM during denoising.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _write_placeholder_or_encode(args: argparse.Namespace) -> int:
    import numpy as np
    from safetensors.numpy import save_file

    out_path = Path(args.cond_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text_enc = Path(args.text_encoder) if args.text_encoder else None
    if text_enc is None or not text_enc.exists():
        if not args.allow_synthetic:
            print(
                f"error: text encoder weights not found ({text_enc}); "
                "pass --text-encoder PATH or --allow-synthetic",
                file=sys.stderr,
            )
            return 2
        rng = np.random.default_rng(args.seed)
        seq_len = int(args.seq_len)
        batch = int(args.batch)
        total = batch * seq_len
        s_vid = (seq_len * 9) // 10
        s_aud = (seq_len * 6) // 100
        n_txt = seq_len - s_vid - s_aud
        modality = np.empty(total, dtype=np.uint8)
        coords = np.zeros((total, 10), dtype=np.float32)
        for b in range(batch):
            base = b * seq_len
            modality[base : base + s_vid] = 0
            modality[base + s_vid : base + s_vid + s_aud] = 1
            modality[base + s_vid + s_aud : base + seq_len] = 2
            idx = np.arange(seq_len, dtype=np.float32)
            coords[base : base + seq_len, 0] = idx
            coords[base : base + seq_len, 1] = idx % 24.0
            coords[base : base + seq_len, 2] = (idx // 24.0) % 32.0
            coords[base : base + seq_len, 3] = (idx // 768.0) % 32.0
            coords[base : base + seq_len, 4:] = np.array([24, 32, 32, 24, 32, 32], dtype=np.float32)
        tensors = {
            "latents": rng.standard_normal((total, 64), dtype=np.float32),
            "coords": coords,
            "modality": modality,
            "hold_mask": np.zeros(total, dtype=np.uint8),
            "text": np.full((batch * n_txt, 5120), 0.01, dtype=np.float32),
        }
        save_file(tensors, str(out_path), metadata={"source": "synthetic", "prompt": args.prompt})
        print(f"[sidecar:encode] wrote synthetic conditioning -> {out_path} (tokens={total})")
        return 0

    try:
        import torch  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
    except ImportError as exc:
        print(f"error: prompt encoding requires torch and transformers ({exc})", file=sys.stderr)
        return 2

    print(
        f"[sidecar:encode] text encoder present at {text_enc}; "
        "wire model-specific Qwen3.5-27B W4A8 checkpoint loader to emit conditioning tensor dict.",
        file=sys.stderr,
    )
    return 1


def cmd_encode(args: argparse.Namespace) -> int:
    return _write_placeholder_or_encode(args)


def _build_dit_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        args.bin,
        "--pack",
        args.pack,
        "--steps",
        str(args.steps),
        "--video-shift",
        str(args.video_shift),
        "--audio-shift",
        str(args.audio_shift),
        "--seed",
        str(args.seed),
        "--batch",
        str(args.batch),
        "--seq-len",
        str(args.seq_len),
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


def cmd_decode(args: argparse.Namespace) -> int:
    latents_path = Path(args.latents_in)
    _require_exists(latents_path, "latents safetensors")
    video_vae = Path(args.video_vae) if args.video_vae else None
    audio_vae = Path(args.audio_vae) if args.audio_vae else None
    audio_stats = Path(args.audio_stats) if args.audio_stats else None
    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    missing = []
    if video_vae is None or not video_vae.exists():
        missing.append(f"video_vae={video_vae}")
    if audio_vae is None or not audio_vae.exists():
        missing.append(f"audio_vae={audio_vae}")
    if audio_stats is None or not audio_stats.exists():
        missing.append(f"audio_stats={audio_stats}")
    if missing:
        print(
            f"[sidecar:decode] missing decoder assets ({", ".join(missing)}); "
            f"expected ffmpeg mux command -> {out_mp4}",
            file=sys.stderr,
        )
        if args.dry_run:
            return 0
        return 2

    print(
        f"[sidecar:decode] latents={latents_path} video_vae={video_vae} "
        f"audio_vae={audio_vae} stats={audio_stats} out={out_mp4} (ffmpeg={ffmpeg})"
    )
    if args.dry_run:
        return 0
    print(
        "[sidecar:decode] VAE checkpoint paths verified; invoke MAGI-2-TurboVAED + "
        "EAR_VAE decoders and mux stereo 44.1 kHz audio with ffmpeg -c:v libx264 -c:a aac.",
        file=sys.stderr,
    )
    return 1


def cmd_all(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cond_path = work_dir / "conditioning.safetensors"
    lat_path = work_dir / "latents.safetensors"

    base = [sys.executable, str(Path(__file__).resolve())]
    enc_cmd = base + [
        "encode",
        "--prompt",
        args.prompt,
        "--cond-out",
        str(cond_path),
        "--batch",
        str(args.batch),
        "--seq-len",
        str(args.seq_len),
        "--seed",
        str(args.seed),
    ]
    if args.text_encoder:
        enc_cmd += ["--text-encoder", args.text_encoder]
    if args.allow_synthetic:
        enc_cmd.append("--allow-synthetic")
    if subprocess.call(enc_cmd) != 0:
        return 1

    run_cmd = base + [
        "run",
        "--bin",
        args.bin,
        "--pack",
        args.pack,
        "--cond-in",
        str(cond_path),
        "--latents-out",
        str(lat_path),
        "--steps",
        str(args.steps),
        "--video-shift",
        str(args.video_shift),
        "--audio-shift",
        str(args.audio_shift),
        "--batch",
        str(args.batch),
        "--seq-len",
        str(args.seq_len),
        "--seed",
        str(args.seed),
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

    dec_cmd = base + [
        "decode",
        "--latents-in",
        str(lat_path),
        "--out",
        args.out,
    ]
    if args.video_vae:
        dec_cmd += ["--video-vae", args.video_vae]
    if args.audio_vae:
        dec_cmd += ["--audio-vae", args.audio_vae]
    if args.audio_stats:
        dec_cmd += ["--audio-stats", args.audio_stats]
    if args.dry_run:
        dec_cmd.append("--dry-run")
    return subprocess.call(dec_cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated pre/post-DiT sidecar for basalt-magi2")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode", help="Encode prompt via Qwen3.5-27B W4A8 -> .safetensors")
    pe.add_argument("--prompt", required=True)
    pe.add_argument("--text-encoder", default="")
    pe.add_argument("--cond-out", required=True)
    pe.add_argument("--batch", type=int, default=1)
    pe.add_argument("--seq-len", type=int, default=17000)
    pe.add_argument("--seed", type=int, default=42)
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
    pd.add_argument("--out", required=True)
    pd.add_argument("--dry-run", action="store_true")
    pd.set_defaults(func=cmd_decode)

    pa = sub.add_parser("all", help="Run encode, run, and decode in isolated subprocesses")
    pa.add_argument("--prompt", required=True)
    pa.add_argument("--work-dir", default="out_magi2")
    pa.add_argument("--bin", default="build/basalt-magi2")
    pa.add_argument("--pack", required=True)
    pa.add_argument("--lora", default="")
    pa.add_argument("--lora-strength", type=float, default=1.0)
    pa.add_argument("--text-encoder", default="")
    pa.add_argument("--video-vae", default="")
    pa.add_argument("--audio-vae", default="")
    pa.add_argument("--audio-stats", default="")
    pa.add_argument("--out", required=True)
    pa.add_argument("--steps", type=int, default=6)
    pa.add_argument("--video-shift", type=float, default=7.0)
    pa.add_argument("--audio-shift", type=float, default=3.0)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--batch", type=int, default=1)
    pa.add_argument("--seq-len", type=int, default=17000)
    pa.add_argument("--fbc", action="store_true")
    pa.add_argument("--fbc-threshold", type=float, default=0.06)
    pa.add_argument("--allow-synthetic", action="store_true")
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
