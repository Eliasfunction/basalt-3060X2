#!/usr/bin/env python3
"""Promote all Hangul tokens in a .basalt model's mtp/draft_vocab into n_base.

Basalt's MTP drafter screens the leading sorted prefix (n_base) on every draft
step, while tail tokens are only added dynamically when they appear in the
prompt. Promoting all Hangul tokens from tail into n_base keeps the exact same
section byte size and token set while improving Korean speculative decode speed.

Usage:
  python3 tools/patch_ko_draft_vocab.py MODEL.basalt --check
  sudo python3 tools/patch_ko_draft_vocab.py MODEL.basalt --apply [--backup-dir DIR]
  sudo python3 tools/patch_ko_draft_vocab.py MODEL.basalt --restore --backup-dir DIR
"""
import argparse
import hashlib
import json
import os
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import model_file


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_U2B = {v: k for k, v in bytes_to_unicode().items()}


def decode_tok(t: str) -> str:
    try:
        return bytes(_U2B[c] for c in t).decode("utf-8", errors="ignore")
    except Exception:
        return t


def is_hangul(s: str) -> bool:
    return any("\uAC00" <= c <= "\uD7A3" or "\u3131" <= c <= "\u318E" for c in s)


def split_n_base(ids):
    n_base = len(ids)
    for i in range(1, len(ids)):
        if ids[i] < ids[i - 1]:
            n_base = i
            break
    return n_base


def analyze(path: str):
    mf = model_file.ModelFile(path)
    if "mtp/draft_vocab" not in mf.sections:
        raise RuntimeError(f"{path} has no mtp/draft_vocab section")
    off, size, sha = mf.sections["mtp/draft_vocab"]
    dv_raw = mf.read("mtp/draft_vocab")
    vocab = json.loads(mf.read("tokenizer/vocab.json").decode("utf-8"))
    inv = {v: k for k, v in vocab.items()}
    ids = struct.unpack(f"<{len(dv_raw) // 4}i", dv_raw)
    n_base = split_n_base(ids)
    base_ko = [tid for tid in ids[:n_base] if tid in inv and is_hangul(decode_tok(inv[tid]))]
    tail_ko = [tid for tid in ids[n_base:] if tid in inv and is_hangul(decode_tok(inv[tid]))]
    return mf, off, size, sha, dv_raw, ids, n_base, base_ko, tail_ko


def main():
    ap = argparse.ArgumentParser(description="Inspect/patch Korean Hangul coverage in .basalt mtp/draft_vocab")
    ap.add_argument("model", help="Path to .basalt model file")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only inspection")
    mode.add_argument("--apply", action="store_true", help="Promote all Hangul tokens into n_base in-place")
    mode.add_argument("--restore", action="store_true", help="Restore header + draft_vocab from backup-dir")
    ap.add_argument("--backup-dir", default=None, help="Backup directory (default: <model_dir>/draft_vocab_backup)")
    args = ap.parse_args()

    backup_dir = args.backup_dir or os.path.join(os.path.dirname(os.path.abspath(args.model)), "draft_vocab_backup")

    if args.restore:
        hdr_bak = os.path.join(backup_dir, "header.bin")
        dv_bak = os.path.join(backup_dir, "orig_draft_vocab.bin")
        if not (os.path.isfile(hdr_bak) and os.path.isfile(dv_bak)):
            sys.exit(f"Backup files not found in {backup_dir} (need header.bin and orig_draft_vocab.bin)")
        mf = model_file.ModelFile(args.model)
        off, size, _ = mf.sections["mtp/draft_vocab"]
        with open(hdr_bak, "rb") as f:
            hdr = f.read()
        with open(dv_bak, "rb") as f:
            dv = f.read()
        assert len(hdr) == 65536 and len(dv) == size
        with open(args.model, "r+b") as f:
            f.seek(0)
            f.write(hdr)
            f.seek(off)
            f.write(dv)
            f.flush()
        print(f"Restored original header and mtp/draft_vocab from {backup_dir}")
        return

    mf, off, size, old_sha, dv_raw, ids, n_base, base_ko, tail_ko = analyze(args.model)
    print(f"Model: {args.model}")
    print(f"  total={len(ids)}, n_base={n_base}, tail={len(ids) - n_base}")
    print(f"  Hangul in n_base={len(base_ko)}, Hangul in tail={len(tail_ko)}")

    if args.check:
        if len(tail_ko) == 0:
            print("Status: ALREADY PATCHED (all Hangul tokens are in n_base)")
        else:
            print(f"Status: UNPATCHED ({len(tail_ko)} Hangul tokens are in tail)")
        return

    if len(tail_ko) == 0:
        print("Already patched; nothing to do.")
        return

    os.makedirs(backup_dir, exist_ok=True)
    tail_ko_set = set(tail_ko)
    new_base = sorted(set(ids[:n_base]) | tail_ko_set)
    new_tail = sorted(tid for tid in ids[n_base:] if tid not in tail_ko_set)
    assert new_tail and new_tail[0] < new_base[-1], "Expected strict break between n_base and tail"
    new_ids = new_base + new_tail
    assert len(new_ids) == len(ids) and set(new_ids) == set(ids)

    new_raw = struct.pack(f"<{len(new_ids)}i", *new_ids)
    new_sha = hashlib.sha256(new_raw).digest()
    old_sha_bytes = bytes.fromhex(old_sha) if isinstance(old_sha, str) else old_sha
    assert len(new_raw) == size

    with open(args.model, "r+b") as f:
        hdr = bytearray(f.read(65536))
        pos = hdr.find(old_sha_bytes)
        if pos == -1 or hdr.find(old_sha_bytes, pos + 1) != -1:
            sys.exit("Error: could not uniquely locate mtp/draft_vocab SHA-256 in header")

        hdr_bak = os.path.join(backup_dir, "header.bin")
        dv_bak = os.path.join(backup_dir, "orig_draft_vocab.bin")
        if not os.path.exists(hdr_bak):
            with open(hdr_bak, "wb") as bf:
                bf.write(hdr)
        if not os.path.exists(dv_bak):
            with open(dv_bak, "wb") as bf:
                bf.write(dv_raw)

        hdr[pos : pos + 32] = new_sha
        f.seek(0)
        f.write(hdr)
        f.seek(off)
        f.write(new_raw)
        f.flush()

    mf2 = model_file.ModelFile(args.model)
    dv2 = mf2.read("mtp/draft_vocab")
    assert hashlib.sha256(dv2).digest() == new_sha
    ids2 = struct.unpack(f"<{len(dv2) // 4}i", dv2)
    nb2 = split_n_base(ids2)
    print(f"SUCCESS: n_base {n_base} -> {nb2} (+{len(tail_ko)} Hangul), tail={len(ids2) - nb2}")
    print(f"Backups saved in: {backup_dir}")


if __name__ == "__main__":
    main()
