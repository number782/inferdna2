# Round 75: full metadata + tensor inventory dump for the downloaded Muse-Glimmer-1.5
# DFlash2 draft GGUF. Read-only; writes tools/ref/r75_dflash_gguf_raw.txt and
# tools/ref/r75_dflash_gguf.txt. Works on GGUF v1-v3; handles all metadata value
# types, skips tensor payloads.
import struct, sys, json, os

PATH = sys.argv[1] if len(sys.argv) > 1 else r"S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
OUT_RAW = sys.argv[2] if len(sys.argv) > 2 else r"S:\work\inf\tools\ref\r75_dflash_gguf_raw.txt"
OUT_SUM = sys.argv[3] if len(sys.argv) > 3 else r"S:\work\inf\tools\ref\r75_dflash_gguf.txt"

# ggml_type ids (include/ggml.h)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 31: "TQ1_0",
    32: "TQ2_0", 34: "MXFP4", 35: "Q1_0",
}
# (block_elems, bytes_per_block) for size estimation
TYPE_BYTES = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36), "IQ4_NL": (32, 18),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50), "IQ3_S": (256, 110), "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136), "IQ1_M": (256, 56), "TQ1_0": (256, 54),
    "TQ2_0": (256, 66), "MXFP4": (32, 17), "I8": (1, 1), "I16": (1, 2),
    "I32": (1, 4), "I64": (1, 8),
}
VALUE_TYPES = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
    7: "bool", 8: "str", 9: "array", 10: "u64", 11: "i64", 12: "f64",
}


def read_gguf(path, collect_big=False):
    f = open(path, "rb")
    rd = f.read
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", rd(24))
    assert magic == b"GGUF", magic

    def rstr():
        n, = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf8", "replace")

    def rval(t):
        if t == 8:
            return rstr()
        if t == 0:
            return rd(1)[0]
        if t == 1:
            return struct.unpack("<b", rd(1))[0]
        if t == 2:
            return struct.unpack("<H", rd(2))[0]
        if t == 3:
            return struct.unpack("<h", rd(2))[0]
        if t == 4:
            return struct.unpack("<I", rd(4))[0]
        if t == 5:
            return struct.unpack("<i", rd(4))[0]
        if t == 6:
            return struct.unpack("<f", rd(4))[0]
        if t == 7:
            return bool(rd(1)[0])
        if t == 10:
            return struct.unpack("<Q", rd(8))[0]
        if t == 11:
            return struct.unpack("<q", rd(8))[0]
        if t == 12:
            return struct.unpack("<d", rd(8))[0]
        if t == 9:
            et, n = struct.unpack("<IQ", rd(12))
            if et == 8:
                # strings: summarize unless small
                vals = []
                if n <= 64 or collect_big:
                    for _ in range(n):
                        vals.append(rstr())
                    return {"__array_str__": True, "n": n, "first": vals[:32], "all": vals if n <= 64 else None}
                for _ in range(n):
                    m, = struct.unpack("<Q", rd(8))
                    rd(m)
                return {"__array_str__": True, "n": n, "first": None, "all": None}
            elif et in (0, 1, 7):
                b = rd(n)
                if et == 7:
                    return [bool(x) for x in b] if n <= 64 else {"__array_num__": True, "n": n, "first": [bool(x) for x in b[:16]]}
                return list(b) if n <= 64 else {"__array_num__": True, "n": n, "first": list(b[:16])}
            elif et in (2, 3):
                if n <= 32:
                    return list(struct.unpack("<%d%s" % (n, "H" if et == 2 else "h"), rd(2 * n)))
                rd(2 * n)
                return {"__array_num__": True, "n": n}
            elif et in (4, 5, 6):
                if n <= 32:
                    return list(struct.unpack("<%d%s" % (n, {4: "I", 5: "i", 6: "f"}[et]), rd(4 * n)))
                rd(4 * n)
                return {"__array_num__": True, "n": n}
            elif et in (10, 11, 12):
                if n <= 32:
                    return list(struct.unpack("<%d%s" % (n, {10: "Q", 11: "q", 12: "d"}[et]), rd(8 * n)))
                rd(8 * n)
                return {"__array_num__": True, "n": n}
            raise Exception("array elem type %d" % et)
        raise Exception("value type %d" % t)

    meta = []
    for _ in range(nkv):
        k = rstr()
        t, = struct.unpack("<I", rd(4))
        v = rval(t)
        meta.append((k, VALUE_TYPES.get(t, str(t)), v, t))

    tensors = []
    for _ in range(nt):
        name = rstr()
        nd, = struct.unpack("<I", rd(4))
        dims = struct.unpack("<%dQ" % nd, rd(8 * nd))
        ty, = struct.unpack("<I", rd(4))
        off, = struct.unpack("<Q", rd(8))
        tensors.append({"name": name, "dims": list(dims), "type_id": ty,
                        "type": GGML_TYPES.get(ty, "T%d" % ty), "offset": off})
    data_off = f.tell()
    # GGUF data section is aligned; compute from offsets + tensor sizes
    f.close()
    return ver, meta, tensors, data_off


def fmt_val(k, t, v, t_id):
    if isinstance(v, dict) and v.get("__array_str__"):
        if v["n"] <= 64 and v["all"] is not None:
            return "array[str] len=%d %r" % (v["n"], v["all"])
        return "array[str] len=%d first=%r" % (v["n"], v["first"])
    if isinstance(v, dict) and v.get("__array_num__"):
        return "array len=%d first=%r" % (v["n"], v.get("first"))
    return repr(v)


def main():
    ver, meta, tensors, data_off = read_gguf(PATH)
    raw = []
    raw.append("FILE: %s" % PATH)
    raw.append("GGUF version: %d; tensor count: %d; KV count: %d; data offset: %d" % (ver, len(tensors), len(meta), data_off))
    raw.append("")
    raw.append("== METADATA (all %d keys) ==" % len(meta))
    kv = {}
    for k, tn, v, t_id in meta:
        raw.append("%s [%s] = %s" % (k, tn, fmt_val(k, tn, v, t_id)))
        kv[k] = v

    raw.append("")
    raw.append("== TENSORS (%d) ==" % len(tensors))
    groups = {}
    total_params = 0
    total_bytes_est = 0
    type_counts = {}
    for t in tensors:
        n = 1
        for d in t["dims"]:
            n *= d
        blk, bpb = TYPE_BYTES.get(t["type"], (1, 0))
        nbytes = (n // blk) * bpb if blk else 0
        t["params"] = n
        t["nbytes"] = nbytes
        total_params += n
        total_bytes_est += nbytes
        type_counts[t["type"]] = type_counts.get(t["type"], 0) + 1
        raw.append("%-42s dims=%-24s type=%-8s params=%-10d bytes~=%d" % (
            t["name"], str(t["dims"]), t["type"], n, nbytes))
    raw.append("")
    raw.append("total params (all tensors, incl. any embedding/head): %d" % total_params)
    raw.append("total bytes est from tensor table: %d" % total_bytes_est)
    raw.append("type counts: %r" % type_counts)

    open(OUT_RAW, "w", encoding="utf-8", newline="\n").write("\n".join(raw) + "\n")

    # --- summary ---
    s = []
    s.append("FILE: %s" % PATH)
    s.append("size on disk: %d bytes (%.3f GiB)" % (os.path.getsize(PATH), os.path.getsize(PATH) / 2**30))
    s.append("GGUF version=%d; tensor count=%d; KV count=%d; data offset=%d" % (ver, len(tensors), len(meta), data_off))
    s.append("")
    s.append("== selected metadata (DFlash/Muse/tokenizer/model) ==")
    for k, tn, v, t_id in meta:
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
                 "tokenizer.ggml.scores", "tokenizer.chat_template"):
            if k == "tokenizer.chat_template":
                sv = v if isinstance(v, str) else ""
                s.append("%s [%s] = str len=%d sha-ish=%r..." % (k, tn, len(sv), sv[:120].replace("\n", "\\n")))
            else:
                s.append("%s [%s] = %s" % (k, tn, fmt_val(k, tn, v, t_id)[:200]))
            continue
        s.append("%s [%s] = %s" % (k, tn, fmt_val(k, tn, v, t_id)))
    s.append("")
    s.append("== tensor inventory grouped ==")

    def group(name):
        if name.startswith("blk."):
            try:
                idx = int(name.split(".")[1])
            except Exception:
                return "other"
            return "blk.%d" % idx
        if name.startswith("fc."):
            return "fc"
        if name.startswith("enc."):
            return "enc"
        if name.startswith("selector"):
            return "selector"
        if name.startswith("token_embd") or name.startswith("output") or name.startswith("output_norm"):
            return "embed/head/norm"
        return "other"

    by = {}
    for t in tensors:
        by.setdefault(group(t["name"]), []).append(t)

    def sortkey(g):
        if g.startswith("blk."):
            return (0, int(g.split(".")[1]))
        order = {"fc": (1, 0), "enc": (2, 0), "selector": (3, 0), "embed/head/norm": (4, 0)}
        return order.get(g, (5, 0))

    for g in sorted(by, key=sortkey):
        ts = by[g]
        tp = sum(t["params"] for t in ts)
        tb = sum(t["nbytes"] for t in ts)
        s.append("")
        s.append("[%s] %d tensors, params=%d, bytes~=%d" % (g, len(ts), tp, tb))
        for t in ts:
            s.append("  %-40s dims=%-22s type=%-8s params=%-10d" % (t["name"], str(t["dims"]), t["type"], t["params"]))
    s.append("")
    s.append("== totals ==")
    s.append("total params (incl. any vocab-projected tensors): %d (%.3f B)" % (total_params, total_params / 1e9))
    s.append("total bytes est: %d (%.3f GiB)" % (total_bytes_est, total_bytes_est / 2**30))
    s.append("type counts: %r" % type_counts)
    s.append("")
    s.append("== DFlash2 structural markers (substring match) ==")
    names = [t["name"] for t in tensors]
    for pat in ("fc.weight", "token_embd", "output.weight", "output_norm.weight",
                "enc.output_norm.weight", "enc.", "selector_predecessor", "selector_successor",
                "selector_hidden", "d2t", "markov", "attn_conv_base", "attn_conv_proj",
                "ffn_conv_base", "ffn_conv_proj", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_norm.weight",
                "blk.0.ffn_norm.weight", "blk.0.attn_q_norm", "blk.0.attn_k_norm",
                "ctx_mix", "ctx_norm", "attn_k_ctx", "attn_v_ctx"):
        if pat in ("output.weight", "token_embd"):
            hit = [n for n in names if n == pat]  # exact: avoid attn_output.weight false positive
        else:
            hit = [n for n in names if pat in n]
        s.append("  %-28s %s" % (pat, ("PRESENT(%d): %s" % (len(hit), ", ".join(hit[:6]))) if hit else "absent"))

    # memory model (F16 KV, f32 taps)
    import math
    s.append("")
    s.append("== memory model (runtime estimates) ==")
    h = kv.get("dflash.embedding_length", 6656)
    nlay = kv.get("dflash.block_count", 5)
    nkv = kv.get("dflash.attention.head_count_kv", 8)
    kl = kv.get("dflash.attention.key_length", 128)
    vl = kv.get("dflash.attention.value_length", 128)
    ctx_draft = kv.get("dflash.context_length", 0)
    ctx_target = 1048576
    kv_f16 = nlay * (nkv * (kl + vl)) * 2
    s.append("draft KV F16: %d B/token (%.2f KiB/token) = %d layers x %d kv_heads x (%d+%d) x 2B" % (kv_f16, kv_f16 / 1024, nlay, nkv, kl, vl))
    for c in (2048, 4096, 131072, ctx_target):
        s.append("  ctx=%-7d F16 KV = %.1f MiB (F32 = %.1f MiB)" % (c, kv_f16 * c / 2**20, kv_f16 * 2 * c / 2**20))
    s.append("target taps: %d taps x %d hidden x 4B = %d B/token (%.1f KiB/token)" % (len(kv.get("dflash.target_layers", [0] * 5)), h, len(kv.get("dflash.target_layers", [0] * 5)) * h * 4, len(kv.get("dflash.target_layers", [0] * 5)) * h * 4 / 1024))
    for m in (16, 55, 4096, 131072):
        s.append("  taps buffer m=%-6d = %.2f MiB" % (m, len(kv.get("dflash.target_layers", [0] * 5)) * h * 4 * m / 2**20))
    # draft FLOPs per block of block_size tokens
    bs = kv.get("dflash.block_size", 16)
    per_tok_macs = 0
    for t in tensors:
        if t["name"].startswith("blk.") and t["name"].endswith(".weight"):
            per_tok_macs += t["params"]  # MACs per token for this matmul
    fc_macs = [t["params"] for t in tensors if t["name"] == "fc.weight"][0]
    sel_macs = sum(t["params"] for t in tensors if t["name"].startswith("selector_hidden"))
    s.append("draft per-token matmul MACs: blocks=%d, fc=%d, selector_hidden=%d" % (per_tok_macs, fc_macs, sel_macs))
    flops_block = 2 * bs * (per_tok_macs + fc_macs + sel_macs)
    s.append("draft block FLOPs @block_size=%d: %.1f GFLOP (blocks %.1f + fc %.1f + selector_hidden %.2f)" % (
        bs, flops_block / 1e9, 2 * bs * per_tok_macs / 1e9, 2 * bs * fc_macs / 1e9, 2 * bs * sel_macs / 1e9))
    s.append("(target Q5_K head over 16 rows separately ~43 GFLOP per round72 estimate; selector predecessor/successor use get_rows = embedding lookup)")
    open(OUT_SUM, "w", encoding="utf-8", newline="\n").write("\n".join(s) + "\n")
    print("wrote", OUT_RAW, "and", OUT_SUM)


if __name__ == "__main__":
    main()
