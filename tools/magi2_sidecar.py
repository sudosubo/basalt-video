#!/usr/bin/env python3
"""Isolated pre/post-DiT sidecar CLI for basalt-magi2.

Runs text encoding (Step A), DiT denoising (Step B), and video/audio VAE
decoding + ffmpeg muxing (Step C) in separate OS processes so basalt-magi2
receives 100% of host RAM and GPU VRAM during denoising.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FPS = 25.0
AUDIO_SAMPLE_RATE = 44100


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _build_layout_arrays(batch: int, seq_len: int):
    import numpy as np

    total = batch * seq_len
    s_vid = (seq_len * 9) // 10
    s_aud = (seq_len * 6) // 100
    n_txt = seq_len - s_vid - s_aud
    modality = np.empty(total, dtype=np.uint8)
    coords = np.zeros((total, 10), dtype=np.float32)
    spans = []
    for b in range(batch):
        base = b * seq_len
        valid = max(1, seq_len - 32)
        modality[base : base + s_vid] = 0
        modality[base + s_vid : base + s_vid + s_aud] = 1
        modality[base + s_vid + s_aud : base + seq_len] = 2
        idx = np.arange(seq_len, dtype=np.float32)
        coords[base : base + seq_len, 0] = idx
        coords[base : base + seq_len, 1] = idx % 24.0
        coords[base : base + seq_len, 2] = (idx // 24.0) % 32.0
        coords[base : base + seq_len, 3] = (idx // 768.0) % 32.0
        coords[base : base + seq_len, 4:] = np.array([24, 32, 32, 24, 32, 32], dtype=np.float32)
        spans.extend([base, base + valid, base + seq_len])
    return total, n_txt, modality, coords, np.asarray(spans, dtype=np.int32)


def _encode_real_qwen(args: argparse.Namespace, total: int, n_txt: int, modality, coords, spans):
    import numpy as np
    import torch
    from safetensors.numpy import save_file

    ref_dir = Path(args.magi2_ref) if args.magi2_ref else None
    if ref_dir is None or not (ref_dir / "inference" / "model" / "text_encoder.py").is_file():
        raise FileNotFoundError(
            f"pass --magi2-ref pointing to reference repo for real Qwen3.5-27B W4A8 encoding (got {ref_dir})"
        )
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    from inference.model.text_encoder import JointTextEncoder  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = JointTextEncoder(str(args.text_encoder), device=device, offload=True)
    with torch.no_grad():
        emb = enc.encode(args.prompt)
    if isinstance(emb, (tuple, list)):
        emb = emb[0]
    emb_np = emb.detach().to(torch.float32).cpu().numpy()
    target_rows = args.batch * n_txt
    if emb_np.ndim == 3:
        emb_np = emb_np.reshape(-1, emb_np.shape[-1])
    if emb_np.shape[1] != 5120:
        raise ValueError(f"expected hidden dim 5120 from text encoder, got {emb_np.shape}")
    if emb_np.shape[0] < target_rows:
        pad = np.zeros((target_rows - emb_np.shape[0], 5120), dtype=np.float32)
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
    save_file(tensors, str(out_path), metadata={"source": "qwen3.5_27b_w4a8", "prompt": args.prompt})
    print(f"[sidecar:encode] wrote conditioning -> {out_path} (tokens={total}, text_rows={target_rows})")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    import numpy as np
    from safetensors.numpy import save_file

    total, n_txt, modality, coords, spans = _build_layout_arrays(int(args.batch), int(args.seq_len))
    text_enc = Path(args.text_encoder) if args.text_encoder else None
    if text_enc is not None and text_enc.exists():
        return _encode_real_qwen(args, total, n_txt, modality, coords, spans)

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
        "text": np.full((args.batch * n_txt, 5120), 0.01, dtype=np.float32),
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
        "--dense-terms",
        str(args.dense_terms),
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
        cmd += [
            "-c:v", "libx264", "-crf", "17", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-bf", "0",
        ]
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


def _check_mp4(out_mp4: Path, frames_u8, audio_f32, preview_dir: Path | None) -> None:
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
        print(f"[sanity:audio] rms={rms:.5f} peak={peak:.5f} shape={tuple(audio_f32.shape)}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe and out_mp4.exists():
        res = subprocess.run(
            [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(out_mp4)],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            info = json.loads(res.stdout)
            print(f"[sanity:ffprobe] duration={info.get('format', {}).get('duration')}s streams={len(info.get('streams', []))}")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        n = frames_u8.shape[0]
        idxs = np.linspace(0, max(0, n - 1), num=min(4, n), dtype=int)
        for i, fi in enumerate(idxs):
            Image.fromarray(frames_u8[fi]).save(preview_dir / f"frame_{i:02d}.jpg", quality=92)
        print(f"[sanity:previews] wrote {len(idxs)} JPEGs to {preview_dir}")


def cmd_decode(args: argparse.Namespace) -> int:
    import numpy as np
    from safetensors.numpy import load_file

    latents_path = Path(args.latents_in)
    _require_exists(latents_path, "latents safetensors")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    data = load_file(str(latents_path))
    if "latents" not in data:
        print(f"error: missing latents tensor in {latents_path}", file=sys.stderr)
        return 2
    lat = data["latents"]
    if not np.isfinite(lat).all():
        print("error: NaN/Inf detected in output latents", file=sys.stderr)
        return 2

    video_vae = Path(args.video_vae) if args.video_vae else None
    audio_vae = Path(args.audio_vae) if args.audio_vae else None
    audio_stats = Path(args.audio_stats) if args.audio_stats else None
    out_mp4 = Path(args.out)

    missing = []
    if video_vae is None or not video_vae.exists():
        missing.append(f"video_vae={video_vae}")
    if audio_vae is None or not audio_vae.exists():
        missing.append(f"audio_vae={audio_vae}")
    if audio_stats is None or not audio_stats.exists():
        missing.append(f"audio_stats={audio_stats}")
    if missing:
        print(
            f"[sidecar:decode] latents finite {lat.shape}; missing decoder assets ({", ".join(missing)})",
            file=sys.stderr,
        )
        return 0 if args.dry_run else 2

    stats = load_file(str(audio_stats))
    a_mean = stats["mean"].astype(np.float32)
    a_std = stats["std"].astype(np.float32)
    s_vid = (lat.shape[0] * 9) // 10
    s_aud = (lat.shape[0] * 6) // 100
    vid_lat = lat[:s_vid]
    aud_lat = lat[s_vid : s_vid + s_aud] * a_std[None, :] + a_mean[None, :]
    if not (np.isfinite(vid_lat).all() and np.isfinite(aud_lat).all()):
        print("error: NaN/Inf after audio unnormalization", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"[sidecar:decode] dry-run ok: vid_lat={vid_lat.shape} aud_lat={aud_lat.shape} -> {out_mp4}")
        return 0

    ref_dir = Path(args.magi2_ref) if args.magi2_ref else None
    if ref_dir is None or not (ref_dir / "inference" / "model" / "turbo_vaed.py").is_file():
        print("error: pass --magi2-ref pointing to reference repo for TurboVAED/EAR_VAE decoding", file=sys.stderr)
        return 2
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))

    import torch
    from inference.model.ear_vae import AudioVAE  # type: ignore
    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    v_dec = get_turbo_vaed(str(video_vae), device=device)
    with torch.no_grad():
        vid_t = torch.from_numpy(vid_lat).to(device=device, dtype=torch.bfloat16)
        frames = v_dec.decode(vid_t)
    frames_u8 = frames.detach().clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()

    a_dec = AudioVAE(str(audio_vae), device=device)
    with torch.no_grad():
        aud_t = torch.from_numpy(aud_lat.T[None, :, :]).to(device=device, dtype=torch.float32)
        audio = a_dec.decode(aud_t)
    audio_f32 = audio.detach().squeeze(0).T.cpu().numpy().astype(np.float32)

    _mux_mp4(ffmpeg, out_mp4, frames_u8, audio_f32, fps=FPS)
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
    ]
    if args.text_encoder:
        enc_cmd += ["--text-encoder", args.text_encoder]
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

    dec_cmd = base + ["decode", "--latents-in", str(lat_path), "--out", args.out]
    if args.video_vae:
        dec_cmd += ["--video-vae", args.video_vae]
    if args.audio_vae:
        dec_cmd += ["--audio-vae", args.audio_vae]
    if args.audio_stats:
        dec_cmd += ["--audio-stats", args.audio_stats]
    if args.magi2_ref:
        dec_cmd += ["--magi2-ref", args.magi2_ref]
    if args.check_mp4:
        dec_cmd.append("--check-mp4")
    if args.dry_run:
        dec_cmd.append("--dry-run")
    return subprocess.call(dec_cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated pre/post-DiT sidecar for basalt-magi2")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode", help="Encode prompt via Qwen3.5-27B W4A8 -> .safetensors")
    pe.add_argument("--prompt", required=True)
    pe.add_argument("--text-encoder", default="")
    pe.add_argument("--magi2-ref", default="")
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
    pa.add_argument("--magi2-ref", default="")
    pa.add_argument("--out", required=True)
    pa.add_argument("--steps", type=int, default=6)
    pa.add_argument("--video-shift", type=float, default=7.0)
    pa.add_argument("--audio-shift", type=float, default=3.0)
    pa.add_argument("--seed", type=int, default=42)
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
