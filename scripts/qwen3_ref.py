"""Independent numpy reference forward for dense Qwen3 GGUF models.

Used to validate the `inf` Vulkan engine: parses the GGUF with the `gguf` Python
package, dequantizes with its reference quants, and runs a straightforward
Qwen3 forward (RMSNorm, QK-norm, NeoX RoPE, GQA causal attention with 1/sqrt(d)
scaling, SwiGLU, tied lm_head). Slow but obviously correct.

Usage:
  python scripts/qwen3_ref.py --ids 9707 --max-new 8 --top 5
  python scripts/qwen3_ref.py --prompt "Hello, world!" --tokenizer models/ref/tokenizer.json --max-new 8
"""
import argparse
import sys
import time

import numpy as np


def load_model(path):
    import gguf
    from gguf import quants

    r = gguf.GGUFReader(path)
    fields = r.fields

    def mval(name, default=None):
        f = fields.get(name)
        if f is None:
            return default
        try:
            return f.contents()
        except Exception:
            return default

    arch = mval("general.architecture")
    cfg = dict(
        arch=arch,
        n_layers=int(mval(f"{arch}.block_count")),
        hidden=int(mval(f"{arch}.embedding_length")),
        ffn=int(mval(f"{arch}.feed_forward_length")),
        n_heads=int(mval(f"{arch}.attention.head_count")),
        n_kv_heads=int(mval(f"{arch}.attention.head_count_kv")),
        head_dim=int(mval(f"{arch}.attention.key_length")),
        theta=float(mval(f"{arch}.rope.freq_base")),
        eps=float(mval(f"{arch}.attention.layer_norm_rms_epsilon")),
        vocab=0,
    )
    tokens = mval("tokenizer.ggml.tokens")
    if tokens is not None:
        cfg["vocab"] = len(tokens)
    tensors = {t.name: t for t in r.tensors}

    W = {}

    def get(name):
        if name in W:
            return W[name]
        t = tensors[name]
        tname = t.tensor_type.name
        if tname.startswith("F32"):
            arr = np.asarray(t.data, dtype=np.float32).reshape(-1)
        elif tname.startswith("F16"):
            arr = np.asarray(t.data, dtype=np.float16).astype(np.float32).reshape(-1)
        else:
            d = quants.dequantize(t.data, t.tensor_type)
            arr = np.asarray(d, dtype=np.float32)
        W[name] = arr
        return arr

    return cfg, tensors, get


def rmsnorm(x, w, eps):
    # x: (..., n), w: (n,)
    x = x.astype(np.float32, copy=False)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(var + eps))) * w


def rope(x, start_pos, theta):
    # x: (T, H, D); in place on a copy
    T, H, D = x.shape
    half = D // 2
    pos = np.arange(start_pos, start_pos + T, dtype=np.float32)[:, None]  # (T, 1)
    inv = theta ** (-2.0 * np.arange(half, dtype=np.float32) / D)  # (half,)
    ang = pos * inv[None, :]  # (T, half)
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x0 * c - x1 * s
    out[..., half:] = x1 * c + x0 * s
    return out


def forward(cfg, get, ids):
    T = len(ids)
    nh, nkv, hd = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    group = nh // nkv
    eps = cfg["eps"]
    theta = cfg["theta"]
    x = get("token_embd.weight")[ids].astype(np.float32)  # (T, hidden)
    for l in range(cfg["n_layers"]):
        p = f"blk.{l}."
        h = rmsnorm(x, get(p + "attn_norm.weight"), eps)
        q = h @ get(p + "attn_q.weight").T
        k = h @ get(p + "attn_k.weight").T
        v = h @ get(p + "attn_v.weight").T
        q = q.reshape(T, nh, hd)
        k = k.reshape(T, nkv, hd)
        v = v.reshape(T, nkv, hd)
        q = rmsnorm(q, get(p + "attn_q_norm.weight"), eps)
        k = rmsnorm(k, get(p + "attn_k_norm.weight"), eps)
        q = rope(q, 0, theta)
        k = rope(k, 0, theta)
        # GQA: repeat kv heads
        kk = np.repeat(k, group, axis=1)  # (T, nh, hd)
        vv = np.repeat(v, group, axis=1)
        scores = np.einsum("thd,shd->hts", q, kk) * (1.0 / np.sqrt(hd))
        caus = np.triu(np.ones((T, T), dtype=bool), 1)
        scores = np.where(caus[None, :, :], -1e30, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        prob = np.exp(scores)
        prob = prob / prob.sum(axis=-1, keepdims=True)
        o = np.einsum("hts,shd->thd", prob, vv).reshape(T, nh * hd)
        x = x + o @ get(p + "attn_output.weight").T
        h2 = rmsnorm(x, get(p + "ffn_norm.weight"), eps)
        gate = h2 @ get(p + "ffn_gate.weight").T
        up = h2 @ get(p + "ffn_up.weight").T
        gu = (gate / (1.0 + np.exp(-gate))) * up
        x = x + gu @ get(p + "ffn_down.weight").T
    xn = rmsnorm(x, get("output_norm.weight"), eps)
    return xn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"models\Qwen3-0.6B-Q4_K_M.gguf")
    ap.add_argument("--ids", default="9707", help="comma-separated prompt token ids")
    ap.add_argument("--prompt", default=None, help="raw prompt text (needs --tokenizer)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--add-special", action="store_true")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    cfg, tensors, get = load_model(args.model)
    print(f"# loaded {cfg} in {time.time()-t0:.1f}s", file=sys.stderr)

    # tokenization (optional; lets this script also validate the Rust tokenizer)
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer)
        if args.prompt is not None:
            enc = tok.encode(args.prompt, add_special_tokens=args.add_special)
            ids = list(enc.ids)
            print(f"# tokenized: {ids}", file=sys.stderr)
        else:
            ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]

    # Tied embeddings: output.weight absent in this model.
    W_out = get("token_embd.weight") if "output.weight" not in tensors else get("output.weight")

    def logits_for(seq):
        xn = forward(cfg, get, seq)
        return xn @ W_out.T  # (T, vocab)

    t1 = time.time()
    logits = logits_for(ids)
    last = logits[-1]
    order = np.argsort(-last)[: args.top]
    for j in order:
        print(f"logit {int(j)} {float(last[j]):.6f}")
    print(f"# forward {len(ids)} tokens in {time.time()-t1:.2f}s", file=sys.stderr)

    generated = []
    seq = list(ids)
    for step in range(args.max_new):
        nxt = int(np.argmax(last))
        if nxt in (151645, 151643, 151644):
            print(f"# stop token {nxt}", file=sys.stderr)
            break
        generated.append(nxt)
        seq.append(nxt)
        if step + 1 < args.max_new:
            logits = logits_for(seq)
            last = logits[-1]
    print(f"generated ids: {generated}")
    if tok is not None:
        print("generated text: " + repr(tok.decode(generated, skip_special_tokens=False)))
    print(f"# total {time.time()-t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
