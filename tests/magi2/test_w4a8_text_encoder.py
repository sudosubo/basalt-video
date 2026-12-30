#!/usr/bin/env python3
"""Unit tests for W4A8 text encoder dequant math and conditioning schema."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import torch
from safetensors.numpy import load_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import magi2_sidecar as ms  # noqa: E402


def test_hadamard_and_w4a8_dequant() -> None:
    torch.manual_seed(0)
    out_dim, in_dim, gsize, rot = 64, 512, 16, 256
    h = ms.make_hadamard(rot, dtype=torch.float32)
    ident = h @ h.T
    assert torch.allclose(ident, torch.eye(rot), atol=1e-5), "Hadamard must be orthogonal"

    cb = torch.linspace(-0.98, 0.98, 16, dtype=torch.float32)
    idx = torch.randint(0, 16, (out_dim, in_dim), dtype=torch.long)
    lo = idx[:, 0::2].to(torch.uint8)
    hi = idx[:, 1::2].to(torch.uint8)
    packed = (lo | (hi << 4)).view(torch.int8)
    s_ch = torch.rand(out_dim, dtype=torch.float32) * 0.001 + 0.0002
    s_rel = (torch.randint(1, 8, (out_dim, in_dim // gsize), dtype=torch.int32).float() * 16.0).to(torch.float8_e4m3fn)

    got = ms.dequant_asym_w4a8_int8(packed, cb, s_ch, s_rel, group_size=gsize, convrot_groupsize=rot, had_matrix=h)

    # Independent reference
    ref = cb[idx] * (s_rel.float() * s_ch[:, None]).repeat_interleave(gsize, dim=1)
    ref = torch.matmul(ref.reshape(out_dim, in_dim // rot, rot), h).reshape(out_dim, in_dim)
    cos = float(torch.nn.functional.cosine_similarity(got.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item())
    assert cos >= 0.999999, f"W4A8 dequant cos_sim={cos}"

    # Rowwise int8 embedding dequant
    emb_i8 = torch.randint(-127, 127, (16, 32), dtype=torch.int8)
    emb_s = torch.rand(16, 1, dtype=torch.float32) * 0.01
    got_e = ms.dequant_int8_rowwise(emb_i8, emb_s)
    ref_e = emb_i8.float() * emb_s
    assert torch.allclose(got_e, ref_e, atol=1e-7)
    print(f"[test_w4a8_text_encoder] dequant cos_sim={cos:.6f} (PASS)")


def test_conditioning_schema() -> None:
    total, s_vid, s_aud, n_txt, mod, coords, spans = ms._build_layout_arrays(1, 15548)
    assert total == 15548
    assert s_vid == 15300 and s_aud == 202 and n_txt == 46
    assert mod.shape == (15548,) and coords.shape == (15548, 10) and spans.shape == (3,)
    assert int((mod == 0).sum()) == s_vid and int((mod == 1).sum()) == s_aud and int((mod == 2).sum()) == n_txt
    assert float(coords[:15300, 0].max()) == 0.0
    assert float(coords[15300:15502, 0].min()) == 1.0 and float(coords[15300:15502, 0].max()) == 1.0
    assert float(coords[15502:, 0].min()) == 2.0
    assert float(coords[:15300, 2].max()) == 16.0
    assert float(coords[:15300, 3].max()) == 29.0
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "cond.safetensors"
        ns = ms.build_parser().parse_args([
            "encode", "--prompt", "test", "--cond-out", str(out), "--seq-len", "15548", "--allow-synthetic",
        ])
        assert ms.cmd_encode(ns) == 0
        d = load_file(str(out))
        for k in ("latents", "coords", "modality", "hold_mask", "text", "meta_valid", "spans"):
            assert k in d, f"missing key {k}"
        assert d["text"].shape == (46, 5120) and np.isfinite(d["text"]).all()
    print("[test_w4a8_text_encoder] conditioning schema PASS")


if __name__ == "__main__":
    test_hadamard_and_w4a8_dequant()
    test_conditioning_schema()
