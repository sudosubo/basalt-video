#!/usr/bin/env python3
"""Unit tests for convert_magi2.py --prune-consumed-shards and low-disk guard."""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONVERTER = REPO_ROOT / "tools" / "convert_magi2" / "convert_magi2.py"


def _write_safetensors(path: pathlib.Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _make_synth_ckpt(ckpt_dir: pathlib.Path, write_sums: bool = True, corrupt: bool = False) -> list[pathlib.Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Minimal dense tensors for layer 0 recognized by build_dense_plan (no adapters)
    t1 = {
        "block.layers.0.attention.pre_norm.weight": np.linspace(0, 1, 64, dtype=np.float32),
        "block.layers.0.attention.q_norm.weight": np.ones(16, dtype=np.float32),
    }
    t2 = {
        "block.layers.0.attention.k_norm.weight": np.full(16, 2.0, dtype=np.float32),
        "block.layers.0.attention.sinks": np.zeros(8, dtype=np.float32),
    }
    s1 = ckpt_dir / "model-00001-of-00002.safetensors"
    s2 = ckpt_dir / "model-00002-of-00002.safetensors"
    _write_safetensors(s1, t1)
    _write_safetensors(s2, t2)
    wmap = {k: s1.name for k in t1}
    wmap.update({k: s2.name for k in t2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2),
        encoding="utf-8",
    )
    if write_sums:
        d1 = ("0" * 64) if corrupt else _sha256(s1)
        d2 = _sha256(s2)
        (ckpt_dir / "SHA256SUMS").write_text(f"{d1}  {s1.name}\n{d2}  {s2.name}\n", encoding="utf-8")
    return [s1, s2]


def _run_conv(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CONVERTER), *args], capture_output=True, text=True)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="magi2_prune_test_") as td:
        root = pathlib.Path(td)

        # 1. Missing SHA256SUMS must fail
        c_nosum = root / "nosum"
        _make_synth_ckpt(c_nosum, write_sums=False)
        r = _run_conv("--checkpoint", str(c_nosum), "--out", str(root / "a.basalt"), "--layers", "0", "--no-adapters", "--prune-consumed-shards")
        assert r.returncode != 0, "expected failure without SHA256SUMS"

        # 2. Bad SHA256 must fail and leave shards intact
        c_bad = root / "badsum"
        s_bad = _make_synth_ckpt(c_bad, write_sums=True, corrupt=True)
        r = _run_conv("--checkpoint", str(c_bad), "--out", str(root / "b.basalt"), "--layers", "0", "--no-adapters", "--prune-consumed-shards")
        assert r.returncode != 0, "expected failure on bad SHA256"
        assert all(p.exists() for p in s_bad), "shards must not be deleted on bad SHA256"

        # 3. Output inside source dir must fail
        c_in = root / "inside"
        _make_synth_ckpt(c_in, write_sums=True)
        r = _run_conv("--checkpoint", str(c_in), "--out", str(c_in / "out.basalt"), "--layers", "0", "--no-adapters", "--prune-consumed-shards")
        assert r.returncode != 0, "expected failure when output is inside source dir"

        # 4. Low-disk guard must fail cleanly and leave no partial file
        out_low = root / "low.basalt"
        r = _run_conv("--checkpoint", str(c_in), "--out", str(out_low), "--layers", "0", "--no-adapters", "--min-free-gib", "999999")
        assert r.returncode != 0, "expected failure on low-disk guard"
        assert not out_low.exists() and not list(root.glob("*.partial")), "partial file must be cleaned up"

        # 5. Byte-identical output: normal vs --prune-consumed-shards
        c_norm = root / "norm"
        c_prune = root / "prune"
        _make_synth_ckpt(c_norm, write_sums=True)
        shutil.copytree(c_norm, c_prune)

        out_norm = root / "norm.basalt"
        out_prune = root / "prune.basalt"
        r1 = _run_conv("--checkpoint", str(c_norm), "--out", str(out_norm), "--layers", "0", "--no-adapters")
        assert r1.returncode == 0, f"normal conversion failed: {r1.stderr}\n{r1.stdout}"
        r2 = _run_conv("--checkpoint", str(c_prune), "--out", str(out_prune), "--layers", "0", "--no-adapters", "--prune-consumed-shards")
        assert r2.returncode == 0, f"prune conversion failed: {r2.stderr}\n{r2.stdout}"

        assert not (c_prune / "model-00001-of-00002.safetensors").exists(), "shard 1 should be pruned"
        assert not (c_prune / "model-00002-of-00002.safetensors").exists(), "shard 2 should be pruned"
        assert out_norm.read_bytes() == out_prune.read_bytes(), "pruned pack must be byte-identical"

    print("[test_convert_prune] PASS: sha256 gate, low-disk guard, exact pruning, byte-identical pack")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
