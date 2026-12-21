# Round 72 spec probe: dump the DFlash/Muse-relevant GGUF metadata keys and tensor
# inventory for the local Muse target and the two local (non-Muse) DFlash files.
# Read-only; writes tools/ref/r72_spec_keys.txt.
import struct, re, sys

FILES = [
    (r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf", "MUSE TARGET"),
    (r"S:\qwen4\dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf", "LOCAL DFLASH A (Bolt E4B)"),
    (r"S:\qwen4\Qwen3.5-4B-DFlash-Q8_0.gguf", "LOCAL DFLASH B (Qwen3.5-4B)"),
]

KEY_RE = re.compile(
    r"^(general\.(architecture|name|base_model\.0\.name|base_model\.0\.repo_url)|"
    r"dflash\.|muse-glimmer\.|"
    r".*\.(target_layers|block_size|mask_token_id|sliding_window|sliding_window_pattern|"
    r"attention\.causal|sample_from_anchor|embedding_scale|logit_scale|final_logit_softcapping|"
    r"selector_rank|selector_top_k|conv_kernel_size|conv_group_size|has_markov_context|"
    r"attention\.head_count|attention\.head_count_kv|attention\.key_length|attention\.value_length|"
    r"embedding_length|feed_forward_length|block_count|context_length|rope\.freq_base))"
)
TENSOR_RE = re.compile(r"^(fc\.weight|output\.weight|token_embd\.weight|enc\.output_norm\.weight|"
                       r"output_norm\.weight|selector_.*|markov_.*|d2t|blk\.0\.(attn_q|attn_k|attn_v|"
                       r"attn_conv_base|attn_conv_proj|ffn_conv_base|ffn_conv_proj)\.weight)$")


def read_gguf(path):
    f = open(path, "rb")
    rd = f.read
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", rd(24))
    assert magic == b"GGUF", magic

    def rstr():
        n, = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf8", "replace")

    def skip_val(t):
        if t == 8:
            return rstr()
        if t in (0, 1, 7): return rd(1)[0]
        if t in (2, 3): return struct.unpack("<H", rd(2))[0]
        if t in (4, 5): return struct.unpack("<I", rd(4))[0]
        if t == 6: return struct.unpack("<f", rd(4))[0]
        if t in (10, 11): return struct.unpack("<Q", rd(8))[0]
        if t == 12: return struct.unpack("<d", rd(8))[0]
        if t == 9:
            et, = struct.unpack("<I", rd(4)); n, = struct.unpack("<Q", rd(8))
            if et == 8:
                for _ in range(n):
                    m, = struct.unpack("<Q", rd(8)); rd(m)
                return ("array[str]", n)
            if et in (0, 1, 7): return ("array", n, list(rd(n)))
            if et in (2, 3): return ("array", n, list(struct.unpack("<%dH" % n, rd(2 * n))))
            if et in (4, 5): return ("array", n, list(struct.unpack("<%dI" % n, rd(4 * n))))
            if et in (10, 11): return ("array", n, list(struct.unpack("<%dQ" % n, rd(8 * n))))
            if et == 6: return ("array", n, list(struct.unpack("<%df" % n, rd(4 * n))))
            if et == 12: return ("array", n, list(struct.unpack("<%dd" % n, rd(8 * n))))
            raise Exception("array elem %d" % et)
        raise Exception("type %d" % t)

    meta = {}
    for _ in range(nkv):
        k = rstr(); t, = struct.unpack("<I", rd(4))
        if KEY_RE.match(k):
            v = skip_val(t)
            if isinstance(v, tuple) and v[0] == "array[str]":
                meta[k] = v
            elif isinstance(v, tuple) and v[0] == "array" and len(v) == 3:
                meta[k] = v[2] if len(v[2]) <= 16 else ("array", v[1], v[2][:8])
            else:
                meta[k] = v
        else:
            skip_val(t)

    tensors = {}
    for _ in range(nt):
        name = rstr(); nd, = struct.unpack("<I", rd(4))
        dims = struct.unpack("<%dQ" % nd, rd(8 * nd))
        ty, = struct.unpack("<I", rd(4)); off, = struct.unpack("<Q", rd(8))
        if TENSOR_RE.match(name):
            tensors[name] = (tuple(dims), ty)
    # full tensor-name inventory markers (only booleans/counts; no bulk dump)
    all_tensors = []
    f.close()
    return meta, tensors


# second pass for tensor inventory markers; cheap enough to reopen
def read_markers(path):
    f = open(path, "rb"); rd = f.read
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", rd(24))
    def rstr():
        n, = struct.unpack("<Q", rd(8)); return rd(n).decode("utf8", "replace")
    def skip_val(t):
        if t == 8:
            n, = struct.unpack("<Q", rd(8)); rd(n); return
        if t in (0, 1, 7): rd(1); return
        if t in (2, 3): rd(2); return
        if t in (4, 5): rd(4); return
        if t == 6: rd(4); return
        if t in (10, 11): rd(8); return
        if t == 12: rd(8); return
        if t == 9:
            et, = struct.unpack("<I", rd(4)); n, = struct.unpack("<Q", rd(8))
            if et == 8:
                for _ in range(n):
                    m, = struct.unpack("<Q", rd(8)); rd(m)
            elif et in (0, 1, 7): rd(n)
            elif et in (2, 3): rd(2 * n)
            elif et in (4, 5, 6): rd(4 * n)
            elif et in (10, 11, 12): rd(8 * n)
            else: raise Exception("elem %d" % et)
            return
        raise Exception("type %d" % t)
    for _ in range(nkv):
        rstr(); t, = struct.unpack("<I", rd(4)); skip_val(t)
    names = []
    for _ in range(nt):
        name = rstr(); nd, = struct.unpack("<I", rd(4)); rd(8 * nd); rd(4); rd(8)
        names.append(name)
    f.close()
    return names


out = []
for path, label in FILES:
    meta, tensors = read_gguf(path)
    names = read_markers(path)
    out.append("=" * 78)
    out.append("%s: %s" % (label, path))
    out.append("-- selected metadata --")
    for k in sorted(meta):
        v = meta[k]
        if isinstance(v, str):
            out.append("  %s = %r" % (k, v))
        else:
            out.append("  %s = %r" % (k, v))
    out.append("-- key tensors (dims, ggml type id) --")
    for k in sorted(tensors):
        out.append("  %s = %r" % (k, tensors[k]))
    out.append("-- DFlash-family markers --")
    for pat in ("selector_predecessor", "selector_successor", "selector_hidden",
                "markov_w1", "d2t", "attn_conv_base", "attn_conv_proj", "ffn_conv_base",
                "ffn_conv_proj"):
        out.append("  %-22s %s" % (pat, "PRESENT" if any(pat in n for n in names) else "absent"))
    out.append("  tensor count = %d; first blk.0 tensors: %s" % (
        len(names), ", ".join(n for n in names if n.startswith("blk.0."))[:400]))
    out.append("")

open(r"S:\work\inf\tools\ref\r72_spec_keys.txt", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote r72_spec_keys.txt")
