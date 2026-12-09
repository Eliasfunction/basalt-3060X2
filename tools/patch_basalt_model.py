#!/usr/bin/env python3
"""Unified idempotent in-place patcher for Basalt Qwen4-35B-A3B .basalt packs.

Subcommands:
  mtp    Download official Qwen4-35B-A3B MTP-v2 (e45bb952) weights via HTTP Range,
         build q2_0 mtp/{dense,dense.index,experts} sections, and patch in-place.
  mlfix  Download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA (v3.1) + BF16 lm_head
         via HTTP Range, merge, and patch head_i8 (v0.7.1) or gguf output.weight (Q8_0).

Both subcommands verify SHA-256 before & after patching, back up the original 64 KiB
header, and are safe to re-run (idempotent).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
CONVERT_DIR = SCRIPT_DIR / "convert"
if str(CONVERT_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERT_DIR))

import model_file  # noqa: E402

# Official Qwen4-35B-A3B MTP-v2 revision & expected SHA-256 of mtp/experts
MTP_V2_REPO = "Qwen/Qwen4-35B-A3B"
MTP_V2_REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
MTP_V2_EXPERTS_SHA = "6b8dae3e347b57abb63917562ae4262d826c4974b9879c8612ea9075f3728c8b"

# MLfix v3.1 LoRA & expected head_i8 SHA-256 (for v0.7.1 packs)
MLFIX_REPO = "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA"
MLFIX_HEAD_I8_SHA = "754ba4b850996939b695ab761a323fc1a70b70d02985a3d5392f6465f5bb304c"
LM_HEAD_SHARD = "model-00032-of-00033.safetensors"
MLFIX_Q8_OUTPUT_SHA = "3ad8a49dd81024b868578267e479aff80853a364a8e68a1f1e66afef418581a1"


def _hf_headers(token: str | None, extra: dict | None = None) -> dict:
    h = {"User-Agent": "basalt-setup/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if extra:
        h.update(extra)
    return h


def _http_get_bytes(url: str, token: str | None, byte_range: tuple[int, int] | None = None, timeout: int = 120) -> bytes:
    extra = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else None
    req = urllib.request.Request(url, headers=_hf_headers(token, extra))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _http_download_file(url: str, dst: Path, token: str | None, byte_range: tuple[int, int] | None = None) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    extra = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else None
    req = urllib.request.Request(url, headers=_hf_headers(token, extra))
    got = 0
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as out:
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
    os.replace(tmp, dst)
    return got


def _sha_hex(v) -> str:
    return v if isinstance(v, str) else v.hex()


def _ensure_mtp_v2_sections(cache_dir: Path, token: str | None) -> dict[str, Path]:
    sec_dir = cache_dir / "mtp_v2_sections"
    paths = {
        "mtp/dense": sec_dir / "mtp_dense",
        "mtp/dense.index": sec_dir / "mtp_dense.index",
        "mtp/experts": sec_dir / "mtp_experts",
    }
    if all(p.is_file() for p in paths.values()):
        exp_sha = hashlib.sha256(paths["mtp/experts"].read_bytes()).hexdigest()
        if exp_sha == MTP_V2_EXPERTS_SHA:
            print(f"[mtp] Reusing cached MTP-v2 sections in {sec_dir}")
            return paths

    raw_dir = cache_dir / "mtp_v2_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "mtp-manifest.json"

    if not manifest_path.is_file():
        print(f"[mtp] Fetching index from {MTP_V2_REPO}@{MTP_V2_REV[:8]}...")
        idx_url = f"https://huggingface.co/{MTP_V2_REPO}/raw/{MTP_V2_REV}/model.safetensors.index.json"
        idx = json.loads(_http_get_bytes(idx_url, token).decode("utf-8"))
        wm = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
        shards = sorted(set(wm.values()))
        manifest = {"tensors": {}}

        for shard in shards:
            s_url = f"https://huggingface.co/{MTP_V2_REPO}/resolve/{MTP_V2_REV}/{shard}"
            hdr_len = struct.unpack("<Q", _http_get_bytes(s_url, token, (0, 7)))[0]
            hdr = json.loads(_http_get_bytes(s_url, token, (8, 8 + hdr_len - 1)).decode("utf-8"))
            base = 8 + hdr_len
            for tname, tshard in wm.items():
                if tshard != shard:
                    continue
                info = hdr[tname]
                s0, s1 = info["data_offsets"]
                out_file = raw_dir / f"{tname}.bin"
                expected = s1 - s0
                if not (out_file.is_file() and out_file.stat().st_size == expected):
                    print(f"[mtp] Downloading {tname} ({expected / (1024**2):.1f} MiB)...")
                    got = _http_download_file(s_url, out_file, token, (base + s0, base + s1 - 1))
                    if got != expected:
                        raise RuntimeError(f"Short read for {tname}: {got} != {expected}")
                manifest["tensors"][tname] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "file": out_file.name,
                    "bytes": expected,
                }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[mtp] Downloaded {len(manifest['tensors'])} mtp.* tensors into {raw_dir}")

    print("[mtp] Building q2_0 mtp/{dense,dense.index,experts} sections...")
    import model_sections  # noqa: E402

    sec_dir.mkdir(parents=True, exist_ok=True)
    mtp = model_sections.Mtp(str(raw_dir), quant="q2_0")
    with open(paths["mtp/dense"], "wb") as f:
        for ch in mtp.dense_chunks():
            f.write(ch)
    paths["mtp/dense.index"].write_bytes(mtp.dense_index())
    workers = min(8, os.cpu_count() or 4)
    with multiprocessing.Pool(workers) as pool, open(paths["mtp/experts"], "wb") as f:
        for ch in mtp.expert_chunks(pool):
            f.write(ch)

    got_sha = hashlib.sha256(paths["mtp/experts"].read_bytes()).hexdigest()
    if got_sha != MTP_V2_EXPERTS_SHA:
        raise RuntimeError(f"Built mtp/experts sha mismatch: {got_sha} != {MTP_V2_EXPERTS_SHA}")
    print(f"[mtp] Built & verified MTP-v2 sections in {sec_dir}")
    return paths


def cmd_mtp(args) -> int:
    model_path = Path(args.model).resolve()
    mf = model_file.ModelFile(str(model_path))
    if "mtp/experts" not in mf.sections:
        print(f"[mtp] SKIP: {model_path.name} has no mtp/experts section")
        return 0

    cur_exp_sha = _sha_hex(mf.sections["mtp/experts"][2])
    if cur_exp_sha == MTP_V2_EXPERTS_SHA:
        print(f"[mtp] ALREADY PATCHED: {model_path.name} (mtp/experts sha256={cur_exp_sha[:16]}...)")
        return 0

    if args.check:
        print(f"[mtp] UNPATCHED: {model_path.name} (mtp/experts sha256={cur_exp_sha[:16]}... != {MTP_V2_EXPERTS_SHA[:16]}...)")
        return 0

    sec_paths = _ensure_mtp_v2_sections(Path(args.cache_dir), args.hf_token)
    for sec, sp in sec_paths.items():
        if sec not in mf.sections:
            raise RuntimeError(f"{model_path.name} missing section {sec}")
        _, dst_sz, _ = mf.sections[sec]
        src_sz = sp.stat().st_size
        if src_sz != dst_sz:
            raise RuntimeError(
                f"{model_path.name}: {sec} size mismatch (new={src_sz} != existing={dst_sz}). "
                "New v0.7.1 --one-copy packs already ship with MTP-v2 built in."
            )

    backup_dir = model_path.parent / f"mtp_v1_backup_{model_path.stem}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    with open(model_path, "r+b") as f:
        hdr = bytearray(f.read(65536))
        hdr_bak = backup_dir / "header_pre_mtp_v2.bin"
        if not hdr_bak.exists():
            hdr_bak.write_bytes(hdr)
            print(f"[mtp] Backed up 64 KiB header to {hdr_bak}")

        expected = {}
        for sec, sp in sec_paths.items():
            off, size, old_sha = mf.sections[sec]
            data = sp.read_bytes()
            new_sha_b = hashlib.sha256(data).digest()
            old_sha_b = bytes.fromhex(_sha_hex(old_sha))
            if old_sha_b != new_sha_b:
                cnt = hdr.count(old_sha_b)
                if cnt != 1:
                    raise RuntimeError(f"{sec}: expected 1 sha match in header, found {cnt}")
                pos = hdr.find(old_sha_b)
                hdr[pos : pos + 32] = new_sha_b
            f.seek(off)
            f.write(data)
            expected[sec] = new_sha_b.hex()
            print(f"[mtp] Patched {sec} ({size} B) sha256={new_sha_b.hex()[:16]}...")

        f.seek(0)
        f.write(hdr)
        f.flush()
        os.fsync(f.fileno())

    mf2 = model_file.ModelFile(str(model_path))
    for sec, exp in expected.items():
        hdr_h = _sha_hex(mf2.sections[sec][2])
        act_h = hashlib.sha256(mf2.read(sec)).hexdigest()
        if not (hdr_h == exp == act_h):
            raise RuntimeError(f"Read-back verify failed for {sec}")
    print(f"[mtp] VERIFIED OK: {model_path.name} updated to MTP-v2")
    return 0


def _ensure_mlfix_assets(cache_dir: Path, token: str | None) -> tuple[Path, Path, Path]:
    mdir = cache_dir / "mlfix_v31"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg_p = mdir / "adapter_config.json"
    ada_p = mdir / "adapter_model.safetensors"
    lm_p = mdir / "lm_head.bf16.bin"

    if not cfg_p.is_file():
        print(f"[mlfix] Downloading adapter_config.json from {MLFIX_REPO}...")
        _http_download_file(f"https://huggingface.co/{MLFIX_REPO}/resolve/main/peft/adapter_config.json", cfg_p, token)
    if not ada_p.is_file():
        print(f"[mlfix] Downloading adapter_model.safetensors from {MLFIX_REPO}...")
        _http_download_file(f"https://huggingface.co/{MLFIX_REPO}/resolve/main/peft/adapter_model.safetensors", ada_p, token)

    expected_lm_bytes = 248320 * 2048 * 2
    if not (lm_p.is_file() and lm_p.stat().st_size == expected_lm_bytes):
        print(f"[mlfix] Fetching BF16 lm_head.weight (~970 MiB) via HTTP Range from {MTP_V2_REPO}...")
        s_url = f"https://huggingface.co/{MTP_V2_REPO}/resolve/main/{LM_HEAD_SHARD}"
        hdr_len = struct.unpack("<Q", _http_get_bytes(s_url, token, (0, 7)))[0]
        hdr = json.loads(_http_get_bytes(s_url, token, (8, 8 + hdr_len - 1)).decode("utf-8"))
        info = hdr["lm_head.weight"]
        s0, s1 = info["data_offsets"]
        base = 8 + hdr_len
        got = _http_download_file(s_url, lm_p, token, (base + s0, base + s1 - 1))
        if got != expected_lm_bytes:
            raise RuntimeError(f"Short read for lm_head.weight: {got} != {expected_lm_bytes}")
    else:
        print(f"[mlfix] Reusing cached lm_head.bf16.bin in {mdir}")

    return cfg_p, ada_p, lm_p


def _load_lora_ab(cfg_p: Path, ada_p: Path):
    import numpy as np

    acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])
    with open(ada_p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        tensors = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dt, shape = info["dtype"], info["shape"]
            s0, s1 = info["data_offsets"]
            f.seek(base + s0)
            raw = f.read(s1 - s0)
            if dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            else:
                raise RuntimeError(f"Unsupported adapter dtype {dt}")
            tensors[name] = arr
    lora_a = next(v for k, v in tensors.items() if "lora_A" in k)
    lora_b = next(v for k, v in tensors.items() if "lora_B" in k)
    return lora_a, lora_b, scale


def cmd_mlfix(args) -> int:
    import numpy as np

    model_path = Path(args.model).resolve()
    mf = model_file.ModelFile(str(model_path))
    has_head_i8 = "head_i8" in mf.sections

    if has_head_i8:
        off, size, old_sha = mf.sections["head_i8"]
        old_hex = _sha_hex(old_sha)
        if old_hex == MLFIX_HEAD_I8_SHA:
            print(f"[mlfix] ALREADY PATCHED (head_i8): {model_path.name} sha256={old_hex[:16]}...")
            return 0
        if args.check:
            print(f"[mlfix] UNPATCHED (head_i8): {model_path.name} sha256={old_hex[:16]}...")
            return 0

        import checkpoint as ck_mod  # noqa: E402

        cfg_p, ada_p, lm_p = _ensure_mlfix_assets(Path(args.cache_dir), args.hf_token)
        lora_a, lora_b, scale = _load_lora_ab(cfg_p, ada_p)
        N, K = 248320, 2048
        assert size == N * K + N * 4
        w_bf16 = np.memmap(lm_p, dtype="<u2", mode="r", shape=(N, K))
        out_codes = bytearray(N * K)
        out_scales = np.empty(N, dtype="<f4")
        t0 = time.time()
        for r0 in range(0, N, 8192):
            r1 = min(N, r0 + 8192)
            x = (w_bf16[r0:r1].astype(np.uint32) << 16).view(np.float32)
            x = np.ascontiguousarray(x + (lora_b[r0:r1] @ lora_a) * scale, dtype=np.float32)
            q, sc = ck_mod.i8_quantize(x, "fp32")
            out_codes[r0 * K : r1 * K] = q.tobytes()
            out_scales[r0:r1] = sc
        new_data = bytes(out_codes) + out_scales.tobytes()
        new_sha_b = hashlib.sha256(new_data).digest()
        print(f"[mlfix] Built merged head_i8 in {time.time() - t0:.1f}s (sha256={new_sha_b.hex()[:16]}...)")

        backup_dir = model_path.parent / f"mlfix_backup_{model_path.stem}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        with open(model_path, "r+b") as f:
            hdr = bytearray(f.read(65536))
            hdr_bak = backup_dir / "header_pre_mlfix31.bin"
            if not hdr_bak.exists():
                hdr_bak.write_bytes(hdr)
            old_b = bytes.fromhex(old_hex)
            assert hdr.count(old_b) == 1
            pos = hdr.find(old_b)
            hdr[pos : pos + 32] = new_sha_b
            f.seek(off)
            f.write(new_data)
            f.seek(0)
            f.write(hdr)
            f.flush()
            os.fsync(f.fileno())
        mf2 = model_file.ModelFile(str(model_path))
        act = hashlib.sha256(mf2.read("head_i8")).hexdigest()
        assert _sha_hex(mf2.sections["head_i8"][2]) == new_sha_b.hex() == act
        print(f"[mlfix] VERIFIED OK (head_i8): {model_path.name}")
        return 0

    # Legacy / Q8 pack: patch output.weight (Q8_0) inside gguf section
    if "gguf" not in mf.sections or "meta" not in mf.sections:
        print(f"[mlfix] SKIP: {model_path.name} has neither head_i8 nor gguf+meta")
        return 0
    meta = json.loads(mf.read("meta").decode("utf-8"))
    ow = meta.get("tensors", {}).get("output.weight")
    if not ow or ow.get("type") != "Q8_0" or ow.get("shape") != [2048, 248320]:
        print(f"[mlfix] SKIP: {model_path.name} output.weight is not Qwen4 Q8_0 ({ow})")
        return 0

    gguf_off, gguf_sz, old_gguf_sha = mf.sections["gguf"]
    old_gguf_hex = _sha_hex(old_gguf_sha)
    ow_abs = gguf_off + ow["offset"]
    ow_bytes = ow["bytes"]
    assert ow_bytes == 540344320

    with open(model_path, "rb") as f:
        f.seek(ow_abs)
        cur_ow_sha = hashlib.sha256(f.read(ow_bytes)).hexdigest()
    if cur_ow_sha == MLFIX_Q8_OUTPUT_SHA:
        print(f"[mlfix] ALREADY PATCHED (Q8_0 output.weight): {model_path.name} (sha256={cur_ow_sha[:16]}...)")
        return 0
    if args.check:
        print(f"[mlfix] UNPATCHED (Q8_0 output.weight): {model_path.name} (cur={cur_ow_sha[:16]}... != want={MLFIX_Q8_OUTPUT_SHA[:16]}...)")
        return 0

    # Cache the merged Q8_0 output.weight so patching multiple models is instant
    q8_cache = Path(args.cache_dir) / "mlfix_v31" / "output_weight_mlfix31.q8_0.bin"
    if not (q8_cache.is_file() and q8_cache.stat().st_size == ow_bytes):
        cfg_p, ada_p, lm_p = _ensure_mlfix_assets(Path(args.cache_dir), args.hf_token)
        lora_a, lora_b, scale = _load_lora_ab(cfg_p, ada_p)
        N, K = 248320, 2048
        w_bf16 = np.memmap(lm_p, dtype="<u2", mode="r", shape=(N, K))
        q8_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        out_q8 = np.empty((N, K // 32), dtype=q8_dtype)
        t0 = time.time()
        for r0 in range(0, N, 8192):
            r1 = min(N, r0 + 8192)
            x = (w_bf16[r0:r1].astype(np.uint32) << 16).view(np.float32)
            x = x + (lora_b[r0:r1] @ lora_a) * scale
            blk = x.reshape(r1 - r0, K // 32, 32)
            amax = np.max(np.abs(blk), axis=2)
            d = (amax / 127.0).astype("<f2")
            d32 = d.astype(np.float32)
            inv = np.where(d32 != 0.0, 1.0 / d32, 0.0)
            qs = np.clip(np.rint(blk * inv[:, :, None]), -127, 127).astype(np.int8)
            out_q8["d"][r0:r1] = d
            out_q8["qs"][r0:r1] = qs
        q8_cache.parent.mkdir(parents=True, exist_ok=True)
        q8_cache.write_bytes(out_q8.tobytes())
        print(f"[mlfix] Built merged Q8_0 output.weight in {time.time() - t0:.1f}s")

    want_sha = hashlib.sha256(q8_cache.read_bytes()).hexdigest()
    with open(model_path, "rb") as f:
        f.seek(ow_abs)
        cur_ow_sha = hashlib.sha256(f.read(ow_bytes)).hexdigest()
    if cur_ow_sha == want_sha:
        print(f"[mlfix] ALREADY PATCHED (Q8_0 output.weight): {model_path.name} (sha256={cur_ow_sha[:16]}...)")
        return 0
    if args.check:
        print(f"[mlfix] UNPATCHED (Q8_0 output.weight): {model_path.name} (cur={cur_ow_sha[:16]}... != want={want_sha[:16]}...)")
        return 0

    raw_q8 = q8_cache.read_bytes()
    backup_dir = model_path.parent / f"mlfix_backup_{model_path.stem}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    with open(model_path, "r+b") as f:
        hdr = bytearray(f.read(65536))
        hdr_bak = backup_dir / "header_pre_mlfix31.bin"
        if not hdr_bak.exists():
            hdr_bak.write_bytes(hdr)
            print(f"[mlfix] Backed up 64 KiB header to {hdr_bak}")
        f.seek(ow_abs)
        f.write(raw_q8)
        f.flush()

        print(f"[mlfix] Recomputing gguf SHA-256 ({gguf_sz / (1024**3):.2f} GiB)...")
        t1 = time.time()
        h = hashlib.sha256()
        f.seek(gguf_off)
        rem = gguf_sz
        while rem > 0:
            b = f.read(min(16 * 1024 * 1024, rem))
            if not b:
                raise RuntimeError("Unexpected EOF hashing gguf")
            h.update(b)
            rem -= len(b)
        new_gguf_b = h.digest()
        print(f"[mlfix] New gguf sha256={new_gguf_b.hex()[:16]}... ({time.time() - t1:.1f}s)")

        old_b = bytes.fromhex(old_gguf_hex)
        assert hdr.count(old_b) == 1
        pos = hdr.find(old_b)
        hdr[pos : pos + 32] = new_gguf_b
        f.seek(0)
        f.write(hdr)
        f.flush()
        os.fsync(f.fileno())

    mf2 = model_file.ModelFile(str(model_path))
    assert _sha_hex(mf2.sections["gguf"][2]) == new_gguf_b.hex()
    print(f"[mlfix] VERIFIED OK (Q8_0 output.weight): {model_path.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Idempotent MTP-v2 / MLfix v3.1 patcher for Qwen4-35B-A3B .basalt packs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mtp", "mlfix"):
        p = sub.add_parser(name)
        p.add_argument("model", help="Path to .basalt model file")
        p.add_argument("--cache-dir", default="/tmp/basalt_setup_cache", help="Cache directory for downloaded tensors")
        p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Optional HuggingFace token")
        p.add_argument("--check", action="store_true", help="Read-only check without modifying files")
    args = ap.parse_args()
    if args.cmd == "mtp":
        return cmd_mtp(args)
    return cmd_mlfix(args)


if __name__ == "__main__":
    raise SystemExit(main())
