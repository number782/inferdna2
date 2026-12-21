#!/usr/bin/env python3
"""r72 vision probe helper: inspect mmproj + text GGUF metadata/tokens (read-only)."""
import sys, json, struct
from gguf import GGUFReader

MMPROJ = r"S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf"
TEXT = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"

def val(field):
    v = field.contents()
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("utf-8")
        except Exception:
            return f"<bytes len={len(v)}>"
    return v

def dump_mmproj():
    r = GGUFReader(MMPROJ, "r")
    print("=== MMPROJ metadata (full) ===")
    for k in r.fields:
        if k.startswith("GGUF."):
            continue
        v = val(r.fields[k])
        if isinstance(v, str) and len(v) > 300:
            v = v[:300] + f"...<len={len(v)}>"
        print(f"{k} = {v!r}")
    print("\n=== MMPROJ tensor name -> shape/dtype (all non-blk) ===")
    for t in r.tensors:
        if not t.name.startswith("v.blk."):
            print(t.name, list(t.shape), t.tensor_type.name, t.n_bytes)
    print("\n=== MMPROJ blk sample (blk.0) ===")
    for t in r.tensors:
        if t.name.startswith("v.blk.0."):
            print(t.name, list(t.shape), t.tensor_type.name, t.n_bytes)

def dump_text():
    r = GGUFReader(TEXT, "r")
    print("\n=== TEXT metadata keys (vision/clip/mm/image/media/patch related) ===")
    keys = sorted(r.fields.keys())
    for k in keys:
        if k.startswith("GGUF."):
            continue
        kl = k.lower()
        if any(s in kl for s in ("vision", "clip", "mmproj", "image", "media", "patch", "audio", "video")):
            v = val(r.fields[k])
            if isinstance(v, str) and len(v) > 300:
                v = v[:300] + f"...<len={len(v)}>"
            print(f"{k} = {v!r}")
    print("\n=== TEXT all metadata keys ===")
    for k in keys:
        if not k.startswith("GGUF."):
            print(" ", k)
    print("\n=== TEXT tensors with vision/clip/mm/media/patch in name ===")
    for t in r.tensors:
        nl = t.name.lower()
        if any(s in nl for s in ("vision", "clip", "mmproj", "image", "media", "patch", "audio", "video")):
            print(t.name, list(t.shape), t.tensor_type.name)
    tokens = r.fields["tokenizer.ggml.tokens"].contents()
    types = r.fields["tokenizer.ggml.token_type"].contents()
    print(f"\n=== TEXT tokens: total={len(tokens)}, special(type!=1)={sum(1 for t in types if t != 1)} ===")
    hits = []
    for i, (tok, ty) in enumerate(zip(tokens, types)):
        if ty != 1:
            tl = tok.lower()
            if any(s in tl for s in ("image", "patch", "video", "media", "vision", "clip", "audio", "mm", "picture", "photo", "visual", "ground", "box", "start", "end", "eot", "eom", "begin", "reserved")):
                hits.append((i, ty, tok))
    for i, ty, tok in hits:
        print(f"  {i:6d} type={ty} {tok!r}")
    print("\n=== TEXT tokenizer special token ids ===")
    for k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
              "tokenizer.ggml.padding_token_id", "tokenizer.ggml.sep_token_id", "tokenizer.ggml.unknown_token_id",
              "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_sep_token",
              "tokenizer.ggml.model", "tokenizer.ggml.pre"):
        if k in r.fields:
            print(f"  {k} = {val(r.fields[k])!r}")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("mmproj", "all"):
        dump_mmproj()
    if which in ("text", "all"):
        dump_text()
