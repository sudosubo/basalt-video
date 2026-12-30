#!/usr/bin/env python3
"""Streaming converter from mesmertech/MAGI-2-NVFP4 safetensors shards to a .basalt pack.

Supports partial layer selection (e.g. --layers 0,1,2) as well as full 40-layer packs,
using bounded host RAM by streaming one dense tensor / one MoE head (256 experts) at a time.
Every dense tensor and every MoE head chunk is 4096-byte aligned for O_DIRECT streaming.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import struct
import sys
import uuid

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import model_file as MF  # noqa: E402

PAGE_ALIGN = 4096
EXPERT_TAIL_BYTES = 16
EXPERT_BLOB_ALIGN = 144


def align_up(n: int, a: int = PAGE_ALIGN) -> int:
    return (n + a - 1) // a * a


def read_safetensors_header(path: pathlib.Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def swap_nibbles(arr: np.ndarray) -> np.ndarray:
    """Convert high-nibble-first (even<<4 | odd) bytes to low-nibble-first (even | odd<<4)."""
    u = np.asarray(arr, dtype=np.uint8)
    return (((u >> np.uint8(4)) & np.uint8(0x0F)) | ((u & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)


def untile_cublas_scales(tiled: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Invert nvfp4.py._tile: [rows, cols] cuBLAS 128x4 swizzled uint8 -> plain [rows, cols] uint8."""
    if rows % 128 != 0 or cols % 4 != 0:
        raise ValueError(f"untile_cublas_scales expects rows%128==0 and cols%4==0, got ({rows}, {cols})")
    blocks = np.ascontiguousarray(tiled, dtype=np.uint8).reshape(rows // 128, cols // 4, 32, 4, 4)
    plain = blocks.transpose(0, 3, 2, 1, 4).reshape(rows, cols)
    return np.ascontiguousarray(plain, dtype=np.uint8)


def validate_ue4m3_scales(scales: np.ndarray, label: str) -> None:
    if ((scales & np.uint8(0x80)) != 0).any() or (scales == np.uint8(0x7F)).any():
        raise ValueError(f"{label}: invalid E4M3FN/UE4M3 scale byte (negative or NaN 0x7F)")


def pack_block_nvfp4_rows(codes_low: np.ndarray, scales_plain: np.ndarray) -> np.ndarray:
    """Pack low-nibble-first codes [rows, K//2] and plain scales [rows, K//16] into Basalt block_nvfp4 (36B/64 vals)."""
    rows, half_k = codes_low.shape
    cols = half_k * 2
    if cols % 64 != 0 or scales_plain.shape != (rows, cols // 16):
        raise ValueError(f"pack_block_nvfp4_rows: mismatch codes {codes_low.shape} vs scales {scales_plain.shape}")
    nb = cols // 64
    c32 = np.ascontiguousarray(codes_low, dtype=np.uint8).view(np.uint32).reshape(rows, nb, 4, 2)
    lo, hi = c32[..., 0], c32[..., 1]
    ev = (lo & np.uint32(0x0F0F0F0F)) | ((hi & np.uint32(0x0F0F0F0F)) << np.uint32(4))
    od = ((lo >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) | (hi & np.uint32(0xF0F0F0F0))
    out = np.empty((rows, nb, 36), dtype=np.uint8)
    out[..., :4] = scales_plain.reshape(rows, nb, 4)
    q = out[..., 4:].reshape(rows, nb, 4, 4, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 4, 4)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 4, 4)
    return out.reshape(rows, nb * 36)


def expert_blob_bytes(d_head: int = 512, d_expert: int = 2048) -> tuple[int, int]:
    gu_row = (d_head // 64) * 36
    dn_row = (d_expert // 64) * 36
    raw = (2 * d_expert) * gu_row + d_head * dn_row + EXPERT_TAIL_BYTES
    aligned = align_up(raw, EXPERT_BLOB_ALIGN)
    return raw, aligned



def load_sha256sums(ckpt_dir: pathlib.Path) -> dict[str, str]:
    sum_path = ckpt_dir / "SHA256SUMS"
    if not sum_path.is_file():
        raise FileNotFoundError(f"--prune-consumed-shards requires {sum_path} (or pass --skip-sha256)")
    sums: dict[str, str] = {}
    for line in sum_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def verify_shard_sha256(path: pathlib.Path, expected: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    got = h.hexdigest().lower()
    if got != expected.lower():
        raise RuntimeError(f"SHA256 mismatch for {path.name}: got {got}, expected {expected}")


def check_free_space(target_dir: pathlib.Path, min_free_gib: float, label: str) -> None:
    free_b = shutil.disk_usage(target_dir).free
    min_b = int(min_free_gib * (1024 ** 3))
    if free_b < min_b:
        raise RuntimeError(
            f"low disk space before {label}: {free_b / (1024 ** 3):.2f} GiB free < {min_free_gib:.2f} GiB guard"
        )


def _fsync_writer(writer) -> None:
    for attr in ("f", "_f", "file", "_file"):
        fh = getattr(writer, attr, None)
        if fh is not None and hasattr(fh, "flush") and hasattr(fh, "fileno"):
            fh.flush()
            os.fsync(fh.fileno())
            return


def build_shard_last_stage(
    sr: ShardReader, dense_plan: list[dict], moe_layers: list[int]
) -> tuple[set[str], dict[str, tuple[int, int]]]:
    required_shards: set[str] = set()
    last_stage: dict[str, tuple[int, int]] = {}
    for idx, item in enumerate(dense_plan):
        keys = (
            [f"{item['stem']}.weight", f"{item['stem']}.weight_scale", f"{item['stem']}.weight_scale_2"]
            if item["kind"] == "NVFP4_PLANES"
            else [item["name"]]
        )
        for k in keys:
            sh = sr.weight_map[k]
            required_shards.add(sh)
            last_stage[sh] = (0, idx)
    for l in moe_layers:
        p = f"block.layers.{l}.mlp.moe_mlp"
        keys = [
            f"{p}.W_gate_up.weight", f"{p}.W_gate_up.weight_scale", f"{p}.W_gate_up.weight_scale_2",
            f"{p}.W_down.weight", f"{p}.W_down.weight_scale", f"{p}.W_down.weight_scale_2",
        ]
        for k in keys:
            sh = sr.weight_map[k]
            required_shards.add(sh)
            last_stage[sh] = (1, l)
    return required_shards, last_stage


def _prune_for_stage(
    sr: ShardReader, stage: tuple[int, int], last_stage: dict[str, tuple[int, int]],
    pruned: set[str], writer=None,
) -> None:
    victims = sorted(sh for sh, st in last_stage.items() if st == stage and sh not in pruned)
    if not victims:
        return
    if writer is not None:
        _fsync_writer(writer)
    for sh in victims:
        path = sr.ckpt_dir / sh
        if path.exists():
            path.unlink()
            print(f"[prune] removed consumed shard {sh}")
        sr.headers.pop(sh, None)
        pruned.add(sh)


class ShardReader:
    def __init__(self, ckpt_dir: pathlib.Path):
        self.ckpt_dir = ckpt_dir
        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def _hdr(self, shard_name: str) -> tuple[int, dict]:
        if shard_name not in self.headers:
            self.headers[shard_name] = read_safetensors_header(self.ckpt_dir / shard_name)
        return self.headers[shard_name]

    def has(self, key: str) -> bool:
        return key in self.weight_map and (self.ckpt_dir / self.weight_map[key]).is_file()

    def meta(self, key: str) -> tuple[str, list[int], str, int, int]:
        shard = self.weight_map[key]
        base, hdr = self._hdr(shard)
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        return shard, info["shape"], info["dtype"], base + off0, off1 - off0

    def read_bytes(self, key: str) -> bytes:
        shard, _, _, abs_off, nbytes = self.meta(key)
        with open(self.ckpt_dir / shard, "rb") as f:
            f.seek(abs_off)
            return f.read(nbytes)

    def read_array(self, key: str, np_dtype) -> np.ndarray:
        shard, shape, _, abs_off, nbytes = self.meta(key)
        arr = np.fromfile(self.ckpt_dir / shard, dtype=np_dtype, count=nbytes // np.dtype(np_dtype).itemsize, offset=abs_off)
        return arr.reshape(shape)

    def read_slice(self, key: str, np_dtype, elem_offset: int, elem_count: int) -> np.ndarray:
        shard, _, _, abs_off, _ = self.meta(key)
        item = np.dtype(np_dtype).itemsize
        with open(self.ckpt_dir / shard, "rb") as f:
            f.seek(abs_off + elem_offset * item)
            buf = f.read(elem_count * item)
        return np.frombuffer(buf, dtype=np_dtype)


def parse_layers_arg(val: str) -> list[int]:
    if val.strip().lower() == "all":
        return list(range(40))
    layers = sorted({int(x.strip()) for x in val.split(",") if x.strip()})
    for l in layers:
        if l < 0 or l >= 40:
            raise ValueError(f"layer index out of range [0, 39]: {l}")
    return layers


def build_dense_plan(sr: ShardReader, layers: list[int], include_adapters: bool) -> list[dict]:
    items = []
    prefixes = []
    if include_adapters and sr.has("pre_adapter.video_embedder.weight"):
        prefixes.extend(["pre_adapter.", "post_adapter."])
    for l in layers:
        prefixes.append(f"block.layers.{l}.")

    keys = sorted(k for k in sr.weight_map if any(k.startswith(p) for p in prefixes))
    seen_nvfp4 = set()
    for k in keys:
        if ".moe_mlp.W_" in k or k.endswith(".comfy_quant"):
            continue
        if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
            base_k = k.rsplit(".", 1)[0]
            if f"{base_k}.weight" in sr.weight_map and f"{base_k}.comfy_quant" in sr.weight_map:
                continue
        if k.endswith(".weight") and f"{k[:-7]}.comfy_quant" in sr.weight_map:
            stem = k[:-7]
            if stem in seen_nvfp4:
                continue
            seen_nvfp4.add(stem)
            cq = json.loads(sr.read_bytes(f"{stem}.comfy_quant").decode("utf-8"))
            if cq.get("format") != "nvfp4":
                raise ValueError(f"{stem}: unsupported comfy_quant format {cq}")
            _, shape_w, _, _, nb_w = sr.meta(k)
            _, shape_s, _, _, nb_s = sr.meta(f"{stem}.weight_scale")
            rows, half_k = shape_w
            cols = half_k * 2
            if rows % 128 != 0 or cols % 64 != 0 or shape_s != [rows, cols // 16]:
                raise ValueError(f"{stem}: unexpected NVFP4 shapes weight={shape_w} scale={shape_s}")
            items.append({
                "name": k,
                "stem": stem,
                "kind": "NVFP4_PLANES",
                "shape": [rows, cols],
                "bytes": nb_w + nb_s,
            })
        else:
            _, shape, dtype, _, nbytes = sr.meta(k)
            items.append({
                "name": k,
                "kind": dtype,
                "shape": shape,
                "bytes": nbytes,
            })
    return items


def stream_dense_section(sr: ShardReader, plan: list[dict], index_out: list[dict], on_item=None, before_item=None):
    offset = 0
    for idx, item in enumerate(plan):
        if before_item is not None:
            before_item((0, idx), item['name'])
        if item["kind"] == "NVFP4_PLANES":
            stem = item["stem"]
            codes = sr.read_array(f"{stem}.weight", np.uint8)
            scales = sr.read_array(f"{stem}.weight_scale", np.uint8)
            validate_ue4m3_scales(scales, stem)
            s2 = float(sr.read_array(f"{stem}.weight_scale_2", np.float32).item())
            codes_low = swap_nibbles(codes)
            payload = codes_low.tobytes() + scales.tobytes()
        else:
            payload = sr.read_bytes(item["name"])
            s2 = None

        assert len(payload) == item["bytes"]
        pad = align_up(len(payload)) - len(payload)
        index_out.append({
            "name": item["name"],
            "dtype": item["kind"],
            "shape": item["shape"],
            "offset": offset,
            "bytes": len(payload),
            "scale": s2,
        })
        yield payload
        if pad:
            yield b"\x00" * pad
        offset += len(payload) + pad
        if on_item is not None:
            on_item((0, idx))


def stream_experts_section(sr: ShardReader, layers: list[int], layout_out: dict, on_layer=None, before_layer=None):
    d_head, d_expert, n_heads, n_exp_per_head = 512, 2048, 16, 256
    raw_blob, exp_stride = expert_blob_bytes(d_head, d_expert)
    head_raw = n_exp_per_head * exp_stride
    head_aligned = align_up(head_raw, PAGE_ALIGN)
    head_pad = head_aligned - head_raw

    layout_out["expert_stride"] = exp_stride
    layout_out["expert_raw_bytes"] = raw_blob
    layout_out["experts_per_head"] = n_exp_per_head
    layout_out["num_heads"] = n_heads
    layout_out["d_head"] = d_head
    layout_out["d_expert"] = d_expert
    layout_out["head_bytes"] = head_raw
    layout_out["head_aligned_bytes"] = head_aligned
    layout_out["chunks"] = []

    offset = 0
    for l in layers:
        if l in (0, 1, 38, 39):
            continue
        if before_layer is not None:
            before_layer((1, l), f'L{l}')
        p = f"block.layers.{l}.mlp.moe_mlp"
        gu_w_k = f"{p}.W_gate_up.weight"
        gu_s_k = f"{p}.W_gate_up.weight_scale"
        gu_s2_k = f"{p}.W_gate_up.weight_scale_2"
        dn_w_k = f"{p}.W_down.weight"
        dn_s_k = f"{p}.W_down.weight_scale"
        dn_s2_k = f"{p}.W_down.weight_scale_2"

        gu_s2 = sr.read_array(gu_s2_k, np.float32)
        dn_s2 = sr.read_array(dn_s2_k, np.float32)

        for h in range(n_heads):
            e0 = h * n_exp_per_head
            gu_w_cnt = n_exp_per_head * (2 * d_expert) * (d_head // 2)
            gu_s_cnt = n_exp_per_head * (2 * d_expert) * (d_head // 16)
            dn_w_cnt = n_exp_per_head * d_head * (d_expert // 2)
            dn_s_cnt = n_exp_per_head * d_head * (d_expert // 16)

            gu_w = sr.read_slice(gu_w_k, np.uint8, e0 * (2 * d_expert) * (d_head // 2), gu_w_cnt).reshape(
                n_exp_per_head, 2 * d_expert, d_head // 2
            )
            gu_s_tiled = sr.read_slice(gu_s_k, np.uint8, e0 * (2 * d_expert) * (d_head // 16), gu_s_cnt).reshape(
                n_exp_per_head, 2 * d_expert, d_head // 16
            )
            dn_w = sr.read_slice(dn_w_k, np.uint8, e0 * d_head * (d_expert // 2), dn_w_cnt).reshape(
                n_exp_per_head, d_head, d_expert // 2
            )
            dn_s_tiled = sr.read_slice(dn_s_k, np.uint8, e0 * d_head * (d_expert // 16), dn_s_cnt).reshape(
                n_exp_per_head, d_head, d_expert // 16
            )

            gu_w_low = swap_nibbles(gu_w)
            dn_w_low = swap_nibbles(dn_w)

            gu_s_blocks = np.ascontiguousarray(gu_s_tiled).reshape(
                n_exp_per_head, (2 * d_expert) // 128, (d_head // 16) // 4, 32, 4, 4
            )
            gu_s_plain = np.ascontiguousarray(gu_s_blocks.transpose(0, 1, 4, 3, 2, 5)).reshape(
                n_exp_per_head, 2 * d_expert, d_head // 16
            )
            dn_s_blocks = np.ascontiguousarray(dn_s_tiled).reshape(
                n_exp_per_head, d_head // 128, (d_expert // 16) // 4, 32, 4, 4
            )
            dn_s_plain = np.ascontiguousarray(dn_s_blocks.transpose(0, 1, 4, 3, 2, 5)).reshape(
                n_exp_per_head, d_head, d_expert // 16
            )

            validate_ue4m3_scales(gu_s_plain, f"L{l}H{h}.W_gate_up")
            validate_ue4m3_scales(dn_s_plain, f"L{l}H{h}.W_down")

            gu_blk = pack_block_nvfp4_rows(
                gu_w_low.reshape(n_exp_per_head * 2 * d_expert, d_head // 2),
                gu_s_plain.reshape(n_exp_per_head * 2 * d_expert, d_head // 16),
            ).reshape(n_exp_per_head, 2 * d_expert * (d_head // 64) * 36)
            dn_blk = pack_block_nvfp4_rows(
                dn_w_low.reshape(n_exp_per_head * d_head, d_expert // 2),
                dn_s_plain.reshape(n_exp_per_head * d_head, d_expert // 16),
            ).reshape(n_exp_per_head, d_head * (d_expert // 64) * 36)

            head_buf = np.zeros((n_exp_per_head, exp_stride), dtype=np.uint8)
            gu_bytes = gu_blk.shape[1]
            dn_bytes = dn_blk.shape[1]
            head_buf[:, :gu_bytes] = gu_blk
            head_buf[:, gu_bytes : gu_bytes + dn_bytes] = dn_blk

            tails = np.zeros((n_exp_per_head, 4), dtype=np.float32)
            tails[:, 0] = gu_s2[e0 : e0 + n_exp_per_head]
            tails[:, 1] = gu_s2[e0 : e0 + n_exp_per_head]
            tails[:, 2] = dn_s2[e0 : e0 + n_exp_per_head]
            head_buf[:, gu_bytes + dn_bytes : gu_bytes + dn_bytes + 16] = tails.view(np.uint8)

            payload = head_buf.tobytes()
            digest = hashlib.sha256(payload).hexdigest()
            layout_out["chunks"].append({
                "layer": l,
                "head": h,
                "offset": offset,
                "bytes": len(payload),
                "aligned_bytes": head_aligned,
                "sha256": digest,
            })
            yield payload
            if head_pad:
                yield b"\x00" * head_pad
            offset += head_aligned
        if on_layer is not None:
            on_layer((1, l))


def verify_pack(pack_path: pathlib.Path, ckpt_dir: pathlib.Path | None = None) -> None:
    mf = MF.ModelFile(str(pack_path))
    for name in mf.names():
        if not mf.verify(name):
            raise RuntimeError(f"section SHA-256 mismatch: {name}")
    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("arch") != "magi2":
        raise RuntimeError(f"unexpected arch: {meta.get('arch')}")
    dense_index = json.loads(mf.read("dense.index").decode("utf-8"))
    _, dense_off, _ = mf.at("dense")
    for ent in dense_index:
        abs_off = dense_off + ent["offset"]
        if abs_off % PAGE_ALIGN != 0:
            raise RuntimeError(f"dense tensor {ent['name']} not 4096-aligned: {abs_off}")

    chunks_count = 0
    if "experts.layout" in mf.names():
        el = json.loads(mf.read("experts.layout").decode("utf-8"))
        chunks_count = len(el.get("chunks", []))
        exp_path, exp_off, _ = mf.at("experts")
        with open(exp_path, "rb") as f:
            for ch in el["chunks"]:
                abs_off = exp_off + ch["offset"]
                if abs_off % PAGE_ALIGN != 0:
                    raise RuntimeError(f"expert chunk L{ch['layer']}H{ch['head']} not 4096-aligned: {abs_off}")
                f.seek(abs_off)
                data = f.read(ch["bytes"])
                got = hashlib.sha256(data).hexdigest()
                if got != ch["sha256"]:
                    raise RuntimeError(f"chunk L{ch['layer']}H{ch['head']} SHA-256 mismatch")

        if ckpt_dir is not None and el["chunks"]:
            sr = ShardReader(ckpt_dir)
            ch0 = el["chunks"][0]
            l, h = ch0["layer"], ch0["head"]
            e = h * el["experts_per_head"]
            stride = el["expert_stride"]
            d_head, d_expert = el["d_head"], el["d_expert"]
            with open(exp_path, "rb") as f:
                f.seek(exp_off + ch0["offset"])
                blob = np.frombuffer(f.read(stride), dtype=np.uint8)
            gu_row_b = (d_head // 64) * 36
            dn_row_b = (d_expert // 64) * 36
            tail = blob[2 * d_expert * gu_row_b + d_head * dn_row_b : 2 * d_expert * gu_row_b + d_head * dn_row_b + 16].view(np.float32)
            s_gu_src = float(sr.read_array(f"block.layers.{l}.mlp.moe_mlp.W_gate_up.weight_scale_2", np.float32)[e])
            s_dn_src = float(sr.read_array(f"block.layers.{l}.mlp.moe_mlp.W_down.weight_scale_2", np.float32)[e])
            if abs(float(tail[0]) - s_gu_src) > 1e-12 or abs(float(tail[1]) - s_gu_src) > 1e-12 or abs(float(tail[2]) - s_dn_src) > 1e-12:
                raise RuntimeError(f"L{l}E{e} tail scale mismatch: {tail} vs ({s_gu_src}, {s_dn_src})")
            blk0 = blob[:36]
            sc_blk = blk0[:4]
            qs_blk = blk0[4:]
            vals_pack = np.empty(64, dtype=np.float32)
            e2m1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=np.float32)
            e4m3 = np.array([(((i >> 3) and (2.0 ** ((i >> 3) - 7)) * (1.0 + (i & 7) / 8.0)) or ((i & 7) / 512.0)) for i in range(128)], dtype=np.float32)
            for sb in range(4):
                sc_v = e4m3[int(sc_blk[sb]) & 0x7F]
                for j in range(8):
                    b = int(qs_blk[8 * sb + j])
                    vals_pack[16 * sb + j] = e2m1[b & 0xF] * sc_v * tail[0]
                    vals_pack[16 * sb + j + 8] = e2m1[b >> 4] * sc_v * tail[0]
            src_codes = sr.read_slice(f"block.layers.{l}.mlp.moe_mlp.W_gate_up.weight", np.uint8, e * 2 * d_expert * (d_head // 2), 32)
            src_sc_full = sr.read_slice(f"block.layers.{l}.mlp.moe_mlp.W_gate_up.weight_scale", np.uint8, e * 2 * d_expert * (d_head // 16), 2 * d_expert * (d_head // 16)).reshape(2 * d_expert, d_head // 16)
            src_sc_plain = untile_cublas_scales(src_sc_full, 2 * d_expert, d_head // 16)[0, :4]
            vals_src = np.empty(64, dtype=np.float32)
            for i in range(32):
                b = int(src_codes[i])
                vals_src[2 * i] = e2m1[b >> 4] * e4m3[int(src_sc_plain[(2 * i) // 16])] * s_gu_src
                vals_src[2 * i + 1] = e2m1[b & 0xF] * e4m3[int(src_sc_plain[(2 * i + 1) // 16])] * s_gu_src
            if not np.allclose(vals_pack, vals_src, rtol=0.0, atol=1e-7):
                raise RuntimeError("round-trip dequant spot check failed on L2 E0 row 0!")

    print(f"verify ok: {pack_path} ({len(dense_index)} dense tensors, {chunks_count} MoE head chunks)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert MAGI-2-NVFP4 safetensors shards to a .basalt pack.")
    ap.add_argument("--checkpoint", type=pathlib.Path, help="Directory with model.safetensors.index.json and shards")
    ap.add_argument("--out", type=pathlib.Path, help="Output .basalt pack path")
    ap.add_argument("--layers", default="all", help="Comma-separated layer list (e.g. 0,1,2) or 'all'")
    ap.add_argument("--no-adapters", action="store_true", help="Skip pre_adapter / post_adapter even if present")
    ap.add_argument("--verify", type=pathlib.Path, help="Verify an existing .basalt pack")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    ap.add_argument("--prune-consumed-shards", action="store_true", help="Verify SHA256 upfront and unlink shards once fully consumed")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip upfront SHA256 verification when pruning (unsafe; testing only)")
    ap.add_argument("--min-free-gib", type=float, default=15.0, help="Abort cleanly if free space on output filesystem drops below this (default 15.0 GiB)")
    args = ap.parse_args()

    if args.verify is not None:
        verify_pack(args.verify, args.checkpoint)
        return 0

    if args.checkpoint is None or args.out is None:
        ap.error("--checkpoint and --out are required unless --verify is used")

    layers = parse_layers_arg(args.layers)
    sr = ShardReader(args.checkpoint)
    dense_plan = build_dense_plan(sr, layers, include_adapters=not args.no_adapters)
    moe_layers = [l for l in layers if l not in (0, 1, 38, 39)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.prune_consumed_shards:
        ckpt_resolved = args.checkpoint.resolve()
        out_resolved = args.out.resolve()
        if out_resolved == ckpt_resolved or ckpt_resolved in out_resolved.parents:
            raise ValueError(f"--prune-consumed-shards refuses output inside source dir: {out_resolved}")
        req_shards, last_stage = build_shard_last_stage(sr, dense_plan, moe_layers)
        if not args.skip_sha256:
            sums = load_sha256sums(args.checkpoint)
            for sh in sorted(req_shards):
                if sh not in sums:
                    raise KeyError(f"shard {sh} missing from SHA256SUMS")
                verify_shard_sha256(args.checkpoint / sh, sums[sh])
            print(f"[prune] verified SHA256 for {len(req_shards)} required shards")
    else:
        last_stage = {}

    pruned: set[str] = set()
    partial = args.out.with_name(f".{args.out.name}.{uuid.uuid4().hex}.partial")
    try:
        w = MF.ModelWriter(str(partial), exclusive=True)
        before_cb = lambda _st, lbl: check_free_space(args.out.parent, args.min_free_gib, lbl)
        after_cb = (lambda st: _prune_for_stage(sr, st, last_stage, pruned, w)) if args.prune_consumed_shards else None
        dense_index = []
        w.add_chunks("dense", stream_dense_section(sr, dense_plan, dense_index, on_item=after_cb, before_item=before_cb))
        w.add_bytes("dense.index", json.dumps(dense_index, indent=2).encode("utf-8"))

        experts_layout = {}
        if moe_layers:
            w.add_chunks("experts", stream_experts_section(sr, moe_layers, experts_layout, on_layer=after_cb, before_layer=before_cb))
            w.add_bytes("experts.layout", json.dumps(experts_layout, indent=2).encode("utf-8"))

        meta = {
            "arch": "magi2",
            "format": "basalt-magi2-v1",
            "layers": layers,
            "moe_layers": moe_layers,
            "has_adapters": not args.no_adapters and sr.has("pre_adapter.video_embedder.weight"),
            "config": {
                "num_layers": 40,
                "hidden_size": 6144,
                "head_dim": 128,
                "num_heads_q": 64,
                "num_heads_kv": 8,
                "num_stream": 4,
                "intermediate_size": 16384,
                "split_merge_intermediate_size": 8192,
                "moe_heads": 16,
                "moe_experts": 256,
                "moe_top_k": 8,
                "route_scale": 5.16,
                "d_head": 512,
                "d_expert": 2048,
            },
        }
        w.add_bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
        w.close()
        if args.force:
            os.replace(partial, args.out)
        else:
            if args.out.exists():
                raise FileExistsError(f"{args.out} exists (use --force)")
            os.replace(partial, args.out)
    finally:
        if partial.exists():
            partial.unlink()

    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    verify_pack(args.out, None if args.prune_consumed_shards else args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
