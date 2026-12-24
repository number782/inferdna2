#!/usr/bin/env python3
"""Offline replay of Magnitude-style next-layer expert prefetch (Qwen3-30B MoE).

Reads route traces produced by `INF_MOE_ROUTE_TRACE=<path>` (see
crates/inferdna2-engine/src/moe.rs) and replays predictors + economic gates
offline; it does not run or change inference.

Trace format (JSONL):
  {"v":1,"type":"meta","arch":"qwen3moe","layers":48,"experts":128,"topk":8,
   "slots_per_layer":N,"slots":M,"slot_bytes":B,"slot_mib":X,"chunk":C,
   "expert_cache_mib":Z}
  {"v":1,"kind":"prefill"|"decode","token":<abs pos>,"layer":L,
   "experts":[e0..e7],"hit":[0|1,...],"resident":[resident expert ids at layer start]}

`hit` is derived from `resident` at record time; replay cross-checks them.
"token" is the absolute position; `prefill` lines are the prompt, `decode` lines
are the tokens fed on the decode path (max_new-1 of them). Each token is
evaluated at every layer 0..L-1.

Optional companion `--ids-out` (stdout of the same `--token-ids` run) supplies
the generated ids: decode token at absolute position n_prefill+j is fed
generated id j (j < n_decode); prompt ids are not traced. Without it the
token/bigram predictors are disabled.

USEFUL candidates (round 127+): predicted experts NOT already resident at the
target layer (the resident set is known at prediction time because the slot
cache is partitioned per layer). A useful candidate is correct iff that expert
is actually routed at the layer, i.e. a cache miss that was demanded.

Candidate policies (both reported):
  F (filter-first, primary): rank non-resident experts by raw score, take top
    max_n. This is what a real prefetcher would issue: never a resident copy.
  R (rank-first, r126-compatible): take top max_n raw candidates including
    resident ones, then drop residents (so the shortlist can be shorter than
    max_n, and lower-ranked non-resident experts are never considered).
The gate is evaluated on the policy's candidate prefix (N = 1,2,4,8).

Predictors (all causal; raw scores learned from train routes):
  xlayer_top1 / xlayer_top2 / xlayer_all
        Cross-layer co-activation P(e_{L+1}|e_L) = c/(seen+2) (Magnitude-style),
        sources = layer-L top-1/top-2/all-8 experts (L = target-1); multi-source
        rows combined with noisy-OR. Empty at target layer 0.
  temporal
        Previous token's routed experts at the same target layer,
        p = (repeat+1)/(seen+2) per (layer, expert). Covers layer 0.
  hot   Causal per-layer frequency top-N, p = freq/total. Covers layer 0.
  token P(e at layer l | current input token id) from training decode tokens,
        p = (c+1)/(seen+2). Covers layer 0. Data-starved if the token id is
        unseen in training (first occurrences cannot be predicted).
  bigram
        P(e at layer l | (previous token id, current token id)), p=(c+1)/(seen+2);
        falls back to `token` when the bigram is unseen (or the previous id is
        unknown: the first decode token, because prompt ids are not traced).
  combined
        Candidate union of all base predictors, raw score = max source raw score
        (conservative; no independence assumed).
  combined_cal
        Candidate union of all base predictors after mapping each source raw
        score through its train-fitted calibration; score = max calibrated p.

Calibration + held-out evaluation (round 129):
  Calibration: 4-quantile empirical calibration of raw score -> P(correct)
  fitted on TRAIN candidates only (Laplace-smoothed per bin), separately per
  predictor and per candidate policy F/R. Held-out reliability (mean p_cal vs
  empirical hit rate) is printed for the test tokens.
  within  train tables + calibration on prompt routes and the first
          split_frac of each trace's decode tokens, evaluate the later tokens.
  lopo    leave-one-prompt-out: train tables + calibration on the other traces
          (all their routes); add the held-out prompt's prefill routes
          (observed before decode in a real request); evaluate its decode tokens.
  Test-time tables are causal and keep updating online after each evaluated
  token, exactly as in the verified r126 History (a token never informs its own
  prediction); only the calibration maps are frozen from train. Pass
  --freeze-tables to also freeze the tables at the train/test boundary (strict
  static-train drift check). Rounds 126/127 used leave-one-token-out calibration
  over all decode labels; this train/test or LOPO split removes that optimism.

Economic gate (Magnitude `cost-model/src/regime.rs`):
    saving = p*s_demand - (1-p)*w_wrong ; admit iff saving > 0
Default s_demand = w_wrong = one expert slot copy (t_copy = slot_bytes /
copy_gbs): bandwidth-bound with no idle PCIe slack, so p* = 0.5.
Gate B caps admitted copies per layer transition by the measured non-copy
window:  W_lo = max(0, step_ms - decode_copy_ms/tok)/layers, W_hi = step_ms/layers
and cap = floor(W/t_copy). Per-run caps come from that trace's all-decode
baseline (r126 formula). Sensitivity varies hidden fraction (alpha) and
wrong-copy contention (beta), plus a crude 1x eviction-cost scenario
(w_wrong = 2 copies: lost copy + evicted hot copy; the default does NOT include
eviction loss). Raw-p gate is shown for comparison.

Usage:
  # single trace, within-trace held-out split (old r126 flags still accepted)
  python tools/ref/prefetch_replay.py --trace tools/ref/scan_work/qwen30_prefetch_trace.jsonl --run-log tools/ref/scan_work/qwen30_trace_on.log --json-out tools/ref/scan_work/r129_single.json
  # multi-prompt (comma-separated, order-matched), within + LOPO:
  python tools/ref/prefetch_replay.py --trace p1.jsonl,p2.jsonl,p3.jsonl --run-log p1.log,p2.log,p3.log --ids-out p1.out,p2.out,p3.out --json-out tools/ref/scan_work/r129_prefetch_replay.json
  python tools/ref/prefetch_replay.py --self-test
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCAN = os.path.join(ROOT, "tools", "ref", "scan_work")
DEFAULT_TRACE = os.path.join(SCAN, "qwen30_prefetch_trace.jsonl")
DEFAULT_JSON = os.path.join(SCAN, "qwen30_prefetch_replay.json")
COPY_GBS_DEFAULT = 6.9  # measured Qwen3-30B expert-miss PCIe copy, docs/STATUS.md
DECODE_MS_FALLBACK = 33.4  # docs/STATUS.md 8-gen reference (only if no log)

BASE_PREDICTORS = ["xlayer_top1", "xlayer_top2", "xlayer_all", "temporal", "hot", "token", "bigram"]
COMBINED_PREDICTORS = ["combined", "combined_cal"]
PREDICTORS = BASE_PREDICTORS + COMBINED_PREDICTORS
DEFAULT_TOP_NS = [1, 2, 4, 8]
MAX_N = 8

THRESHOLDS = sorted(set([0.0, 0.25, 1.0 / 3.0, 0.4, 0.45, 0.5, 0.55, 0.6, 2.0 / 3.0, 0.7, 0.75, 0.8]))
SCENARIOS = [
    # (id, alpha, beta, label); s = alpha*t_copy, w = beta*t_copy
    ("full_hide_full_contention", 1.0, 1.0, "full hide, full contention (default)"),
    ("half_hide_full_contention", 0.5, 1.0, "half hidden, full contention"),
    ("half_hide_half_contention", 0.5, 0.5, "half hide, half contention"),
    ("full_hide_half_contention", 1.0, 0.5, "full hide, half contention"),
    ("full_hide_no_contention", 1.0, 0.0, "full hide, no contention"),
    ("eviction_1x_full_contention", 1.0, 2.0, "eviction cost: wrong costs 2 copies (1 wasted + 1 evicted hot copy)"),
]


# --------------------------------------------------------------------------- io
def read_text(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]:
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def parse_generated_ids(path):
    """Extract `generated ids: [...]` from a --token-ids stdout or stderr log."""
    if not path:
        return None
    flat = re.sub(r"\s+", " ", read_text(path))
    m = re.search(r"generated ids: \[(.*?)\]", flat)
    if not m:
        return None
    return [int(x) for x in m.group(1).split(",") if x.strip()]


def load_trace(path):
    meta = None
    routes = {}
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{ln}: bad JSON: {e}")
            if r.get("type") == "meta":
                meta = r
                continue
            t, l = int(r["token"]), int(r["layer"])
            ex = [int(x) for x in r.get("experts", [])]
            hit = [int(x) for x in r.get("hit", [])]
            res = set(int(x) for x in r.get("resident", []))
            if not ex:
                raise SystemExit(f"{path}:{ln}: empty experts")
            if len(hit) != len(ex):
                raise SystemExit(f"{path}:{ln}: hit length != experts length")
            routes[(t, l)] = {"experts": ex, "hit": hit, "resident": res, "kind": r.get("kind", "?")}
    if meta is None:
        raise SystemExit(f"{path}: missing meta header line")
    if not routes:
        raise SystemExit(f"{path}: no route lines")
    return meta, routes


def parse_run_log(path):
    """Parse stderr of `inferdna2 run` (trace-on or trace-off). Whitespace is
    flattened so PowerShell's UTF-16 wrapping cannot split a field."""
    flat = re.sub(r"\s+", " ", read_text(path))
    out = {"path": path}
    m = re.search(
        r"\[moe\] (\d+) layers, hidden (\d+), heads \d+/\d+, experts top-(\d+)/(\d+), "
        r"moe_ffn (\d+), vocab (\d+); kv=(\w+) ctx=(\d+) .*?prompt (\d+) tokens",
        flat,
    )
    if m:
        out.update(layers=int(m.group(1)), hidden=int(m.group(2)), topk=int(m.group(3)),
                   experts=int(m.group(4)), moe_ffn=int(m.group(5)), kv=m.group(7),
                   ctx=int(m.group(8)), prompt_tokens=int(m.group(9)))
    m = re.search(r"\[inferdna2\] prompt processed in ([\d.]+) ms", flat)
    if m:
        out["prefill_ms"] = float(m.group(1))
    m = re.search(
        r"\[inferdna2\] generated (\d+) tokens in ([\d.]+) ms \([^)]*\); decode_step avg ([\d.]+) ms", flat)
    if m:
        out.update(gen_tokens=int(m.group(1)), decode_ms=float(m.group(2)),
                   decode_ms_per_step=float(m.group(3)))
    m = re.search(
        r"\[moe\] hit ([\d.]+)% \((\d+)/(\d+)\), uploaded ([\d.]+) MB \(avg ([\d.]+) MB/tok\), "
        r"([\d.]+) ms/tok \(gpu ([\d.]+) \+ host ([\d.]+)\)(.*?) over (\d+) tok", flat)
    if m:
        out.update(moe_hit_rate=float(m.group(1)), moe_hits=int(m.group(2)), moe_uses=int(m.group(3)),
                   moe_uploaded_mb=float(m.group(4)), moe_avg_mb_tok=float(m.group(5)),
                   moe_avg_ms_tok=float(m.group(6)), moe_gpu_ms_tok=float(m.group(7)),
                   moe_host_ms_tok=float(m.group(8)), moe_extra=m.group(9).strip(),
                   moe_steps=int(m.group(10)))
    m = re.search(r"expert cache (\d+) slots \((\d+)/layer, .*?\) x ([\d.]+) MiB", flat)
    if m:
        out.update(slots=int(m.group(1)), slots_per_layer=int(m.group(2)), slot_mib=float(m.group(3)))
    m = re.search(r"preloaded ([\d.]+) MiB of hot experts", flat)
    if m:
        out["preload_mib"] = float(m.group(1))
    m = re.search(r"device-local budget ([\d.]+) GiB, used ([\d.]+) GiB, free ([\d.]+) GiB", flat)
    if m:
        out.update(budget_gib=float(m.group(1)), budget_used_gib=float(m.group(2)), budget_free_gib=float(m.group(3)))
    gids = parse_generated_ids(path)
    if gids is not None:
        out["generated_ids"] = gids
    return out


# ---------------------------------------------------------------------- trace
def trace_baseline(meta, routes):
    tokens = sorted({t for t, _ in routes})
    layers = sorted({l for _, l in routes})
    L = int(meta.get("layers", len(layers)))
    K = int(meta.get("topk", 8))
    kinds = {}
    for t in tokens:
        ks = {routes[(t, l)]["kind"] for l in layers if (t, l) in routes}
        kinds[t] = "/".join(sorted(ks))
    decode_tokens = [t for t in tokens if kinds[t] == "decode"]
    prefill_tokens = [t for t in tokens if kinds[t] != "decode"]
    missing = [(t, l) for t in tokens for l in layers if (t, l) not in routes]
    if missing:
        raise SystemExit(f"trace incomplete: {len(missing)} missing (token,layer), first {missing[:3]}")

    hit_mismatch = 0
    tot_hits = tot_misses = dec_hits = dec_misses = pre_hits = pre_misses = 0
    for (t, l), r in routes.items():
        res = r["resident"]
        for e, h in zip(r["experts"], r["hit"]):
            if bool(h) != (e in res):
                hit_mismatch += 1
            if h:
                tot_hits += 1
                if t in set(decode_tokens):
                    dec_hits += 1
                else:
                    pre_hits += 1
            else:
                tot_misses += 1
                if t in set(decode_tokens):
                    dec_misses += 1
                else:
                    pre_misses += 1
    if hit_mismatch:
        raise SystemExit(f"trace invariant violated: {hit_mismatch} hit flags disagree with resident sets")
    slot_bytes = int(meta.get("slot_bytes", 0))
    n_tok = len(tokens)
    n_dec = len(decode_tokens)
    n_pre = len(prefill_tokens)
    base = {
        "n_tokens": n_tok, "n_prefill_tokens": n_pre, "n_decode_tokens": n_dec,
        "layers": L, "experts": int(meta.get("experts", 0)), "topk": K,
        "route_lines": len(routes),
        "expert_decisions": sum(len(r["experts"]) for r in routes.values()),
        "slots_per_layer": meta.get("slots_per_layer"), "slots": meta.get("slots"),
        "slot_bytes": slot_bytes, "slot_mib": meta.get("slot_mib"),
        "hits": tot_hits, "misses": tot_misses,
        "hit_rate": tot_hits / (tot_hits + tot_misses) if tot_hits + tot_misses else 0.0,
        "decode_hits": dec_hits, "decode_misses": dec_misses,
        "decode_hit_rate": dec_hits / (dec_hits + dec_misses) if dec_hits + dec_misses else 0.0,
        "prefill_hits": pre_hits, "prefill_misses": pre_misses,
        "prefill_hit_rate": pre_hits / (pre_hits + pre_misses) if pre_hits + pre_misses else 0.0,
        "decode_misses_per_token": dec_misses / n_dec if n_dec else 0.0,
        "decode_miss_bytes_per_token": (dec_misses * slot_bytes) / n_dec if n_dec else 0.0,
        "decode_miss_mb_per_token": (dec_misses * slot_bytes) / 1e6 / n_dec if n_dec else 0.0,
        "decode_miss_mib_per_token": (dec_misses * slot_bytes) / 1048576.0 / n_dec if n_dec else 0.0,
    }
    return base, tokens, decode_tokens, layers, kinds


def per_layer_table(meta, routes, tokens, decode_tokens, layers):
    out = []
    for l in layers:
        cnt = Counter()
        dec_cnt = Counter()
        hits = uses = 0
        for t in tokens:
            r = routes[(t, l)]
            for e, h in zip(r["experts"], r["hit"]):
                cnt[e] += 1
                hits += 1 if h else 0
                uses += 1
        for t in decode_tokens:
            for e in routes[(t, l)]["experts"]:
                dec_cnt[e] += 1
        tot = sum(cnt.values()) or 1
        dt = sum(dec_cnt.values()) or 1
        top = cnt.most_common()
        out.append({
            "layer": l, "uses": uses, "hits": hits,
            "miss_rate": 1.0 - hits / uses if uses else 0.0,
            "distinct_experts": len(cnt),
            "top1_share": top[0][1] / tot if top else 0.0,
            "top8_share": sum(c for _, c in top[:8]) / tot,
            "top16_share": sum(c for _, c in top[:16]) / tot,
            "top32_share": sum(c for _, c in top[:32]) / tot,
            "decode_distinct_experts": len(dec_cnt),
            "decode_top8_share": sum(c for _, c in dec_cnt.most_common(8)) / dt,
            "top_experts": [e for e, _ in top[:8]],
            "top_experts_all": [{"expert": e, "count": c} for e, c in top],
        })
    return out


def load_run(trace, run_log=None, ids_out=None, tag=None):
    meta, routes = load_trace(trace)
    base, tokens, decode_tokens, layers, kinds = trace_baseline(meta, routes)
    L, ne = base["layers"], base["experts"]
    decode_set = set(decode_tokens)
    prefill_tokens = [t for t in tokens if t not in decode_set]
    n_pre, n_dec = len(prefill_tokens), len(decode_tokens)

    generated_ids = None
    if ids_out:
        generated_ids = parse_generated_ids(ids_out)
    if generated_ids is None and run_log:
        generated_ids = parse_generated_ids(run_log)
    token_ids, prev_token_ids = {}, {}
    token_ids_usable = False
    if generated_ids is not None and n_dec and decode_tokens == list(range(n_pre, n_pre + n_dec)) and len(generated_ids) >= n_dec:
        for j, t in enumerate(decode_tokens):
            token_ids[t] = generated_ids[j]
            prev_token_ids[t] = generated_ids[j - 1] if j > 0 else None
        token_ids_usable = True

    runlog = parse_run_log(run_log) if run_log else None
    lay = per_layer_table(meta, routes, tokens, decode_tokens, layers)

    route_lists = {t: [routes[(t, l)]["experts"] for l in range(L)] for t in tokens}
    resident = {t: {l: routes[(t, l)]["resident"] for l in range(L)} for t in tokens}
    target = {t: {l: set(route_lists[t][l]) for l in range(L)} for t in tokens}
    resident_counts = [len(resident[t][l]) for t in tokens for l in range(L)]

    step_ms = None
    step_src = "fallback"
    if runlog and "decode_ms_per_step" in runlog:
        step_ms = runlog["decode_ms_per_step"]
        step_src = "log"
    elif base["n_decode_tokens"]:
        step_ms = DECODE_MS_FALLBACK
    else:
        step_ms = DECODE_MS_FALLBACK

    run = {
        "tag": tag or os.path.splitext(os.path.basename(trace))[0],
        "trace": trace, "run_log": run_log, "ids_out": ids_out,
        "meta": meta, "routes": routes, "layers": layers,
        "tokens": tokens, "decode_tokens": decode_tokens, "prefill_tokens": prefill_tokens,
        "decode_set": decode_set, "kinds": kinds,
        "route_lists": route_lists, "resident": resident, "target": target,
        "base": base, "lay": lay,
        "resident_mean": sum(resident_counts) / len(resident_counts) if resident_counts else 0.0,
        "resident_min": min(resident_counts) if resident_counts else 0,
        "resident_max": max(resident_counts) if resident_counts else 0,
        "token_ids": token_ids, "prev_token_ids": prev_token_ids,
        "token_ids_usable": token_ids_usable,
        "generated_ids": generated_ids,
        "runlog": runlog, "step_ms": step_ms, "step_src": step_src,
    }
    run["token_stats"] = token_stats(run)
    return run


def token_stats(run):
    ids = [run["token_ids"].get(t) for t in run["decode_tokens"]]
    st = {"n_decode_ids": sum(1 for x in ids if x is not None), "n_unique": None,
          "repeat_events_after_first": 0, "bigram_events_after_first": 0,
          "top_repeats": []}
    if not run["token_ids_usable"]:
        return st
    seq = [x for x in ids if x is not None]
    st["n_unique"] = len(set(seq))
    seen = set()
    rep = 0
    for x in seq:
        if x in seen:
            rep += 1
        seen.add(x)
    st["repeat_events_after_first"] = rep
    bg = Counter()
    for a, b in zip(seq, seq[1:]):
        bg[(a, b)] += 1
    st["bigram_events_after_first"] = sum(c - 1 for c in bg.values() if c >= 2)
    st["top_repeats"] = [{"token_id": int(k), "count": int(v)} for k, v in Counter(seq).most_common(6)]
    return st


def run_timing(run, copy_gbs, s_demand_ms=None, w_wrong_ms=None):
    """Timing model for one run from its all-decode baseline (r126 formula)."""
    base = run["base"]
    slot_bytes = base["slot_bytes"]
    t_copy = slot_bytes / (copy_gbs * 1e9) * 1000.0
    step_ms = run["step_ms"]
    copy_ms_tok = base["decode_misses_per_token"] * t_copy
    noncopy = max(0.0, step_ms - copy_ms_tok)
    L = base["layers"] or 1
    w_lo = noncopy / L
    w_hi = step_ms / L
    caps = (int(w_lo // t_copy) if t_copy > 0 else 0, int(w_hi // t_copy) if t_copy > 0 else 0)
    s = s_demand_ms if s_demand_ms is not None else t_copy
    w = w_wrong_ms if w_wrong_ms is not None else t_copy
    return {"copy_gbs": copy_gbs, "slot_bytes": slot_bytes, "t_copy_ms": t_copy,
            "step_ms": step_ms, "decode_misses_per_token": base["decode_misses_per_token"],
            "copy_service_ms_per_token": copy_ms_tok, "noncopy_ms_per_token": noncopy,
            "window_lo_ms_per_layer": w_lo, "window_hi_ms_per_layer": w_hi,
            "cap_lo": caps[0], "cap_hi": caps[1],
            "s_demand_ms": s, "w_wrong_ms": w,
            "p_star": (round(w / (s + w), 12) if (s + w) > 0 else 1.0)}


# --------------------------------------------------------------------- tables
class Tables:
    """Causal route statistics; learned over train tokens, then frozen for test."""

    def __init__(self, L, ne, K):
        self.L, self.ne, self.K = L, ne, K
        self.co = [defaultdict(Counter) for _ in range(max(0, L - 1))]
        self.seen = [Counter() for _ in range(max(0, L - 1))]
        self.freq = [Counter() for _ in range(L)]
        self.freq_tot = [0] * L
        self.rep_num = [Counter() for _ in range(L)]
        self.rep_den = [Counter() for _ in range(L)]
        self.tok_count = [defaultdict(Counter) for _ in range(L)]
        self.tok_seen = [Counter() for _ in range(L)]
        self.big_count = [defaultdict(Counter) for _ in range(L)]
        self.big_seen = [Counter() for _ in range(L)]
        self._hot_frozen = [None] * L

    def copy(self):
        return copy.deepcopy(self)

    def add_token(self, route, tok=None, prev_tok=None):
        L = self.L
        for l in range(L):
            ex = route[l]
            f = self.freq[l]
            for e in ex:
                f[e] += 1
            self.freq_tot[l] += len(ex)
        for l in range(L - 1):
            src, dst = route[l], route[l + 1]
            sc = self.seen[l]
            for s in src:
                sc[s] += 1
            for s in src:
                c = self.co[l][s]
                for d in dst:
                    c[d] += 1
        if tok is not None:
            for l in range(L):
                self.tok_seen[l][tok] += 1
                c = self.tok_count[l][tok]
                for e in route[l]:
                    c[e] += 1
        if tok is not None and prev_tok is not None:
            key = (prev_tok, tok)
            for l in range(L):
                self.big_seen[l][key] += 1
                c = self.big_count[l][key]
                for e in route[l]:
                    c[e] += 1

    def add_transition(self, prev_route, route):
        for l in range(self.L):
            ps = set(prev_route[l])
            cs = set(route[l])
            den = self.rep_den[l]
            num = self.rep_num[l]
            for e in ps:
                den[e] += 1
            for e in ps & cs:
                num[e] += 1


def freeze_tables(T):
    """Cache hot-frequency maps/sorted lists for the many test-time lookups."""
    for l in range(T.L):
        tot = T.freq_tot[l]
        T._hot_frozen[l] = ({e: c / tot for e, c in T.freq[l].items() if c > 0} if tot > 0 else {})
    return T


# ----------------------------------------------------------------- predictors
def _xlayer_scores(T, tl, srcs):
    if tl < 1:
        return {}
    l = tl - 1
    active = [s for s in srcs if T.seen[l].get(s, 0) > 0]
    if not active:
        return {}
    acc = {}
    for s in active:
        ctr = T.co[l][s]
        den = T.seen[l][s] + 2.0
        for e, c in ctr.items():
            p = c / den
            acc[e] = acc.get(e, 0.0) + math.log1p(-p)
    return {e: 1.0 - math.exp(lm) for e, lm in acc.items()}


def _temporal_scores(T, tl, prev_route):
    if not prev_route:
        return {}
    out = {}
    for e in set(prev_route[tl]):
        out[e] = (T.rep_num[tl].get(e, 0) + 1.0) / (T.rep_den[tl].get(e, 0) + 2.0)
    return out


def _hot_scores(T, tl):
    if T._hot_frozen[tl] is not None:
        return T._hot_frozen[tl]
    tot = T.freq_tot[tl]
    if tot <= 0:
        return {}
    return {e: c / tot for e, c in T.freq[tl].items() if c > 0}


def _token_scores(T, tl, cur_tok):
    if cur_tok is None:
        return {}
    seen = T.tok_seen[tl].get(cur_tok, 0)
    if seen <= 0:
        return {}
    return {e: (c + 1.0) / (seen + 2.0) for e, c in T.tok_count[tl][cur_tok].items()}


def _bigram_scores(T, tl, cur_tok, prev_tok):
    if cur_tok is None:
        return {}
    if prev_tok is not None:
        key = (prev_tok, cur_tok)
        seen = T.big_seen[tl].get(key, 0)
        if seen > 0:
            return {e: (c + 1.0) / (seen + 2.0) for e, c in T.big_count[tl][key].items()}
    return _token_scores(T, tl, cur_tok)


def base_score_maps(T, tour, tl, prev_route, cur_tok, prev_tok):
    srcs = tour[tl - 1] if tl >= 1 else []
    return {
        "xlayer_top1": _xlayer_scores(T, tl, srcs[:1]),
        "xlayer_top2": _xlayer_scores(T, tl, srcs[:2]),
        "xlayer_all": _xlayer_scores(T, tl, srcs),
        "temporal": _temporal_scores(T, tl, prev_route),
        "hot": _hot_scores(T, tl),
        "token": _token_scores(T, tl, cur_tok),
        "bigram": _bigram_scores(T, tl, cur_tok, prev_tok),
    }


def _select(scores, resident, max_n):
    """Return (unf, uR, uF): top-max_n all, r126-style non-resident among top-max_n,
    and filter-first top max_n non-resident."""
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    unf = ranked[:max_n]
    uR = [(e, p) for e, p in unf if e not in resident]
    uF = [(e, p) for e, p in ranked if e not in resident][:max_n]
    return unf, uR, uF


def _top_from_pool(pool, max_n):
    """Top max_n (score desc, expert asc) from an {expert: score} candidate pool."""
    ranked = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:max_n]


def predict_lists(T, tour, tl, prev_route, cur_tok, prev_tok, resident, max_n, cals=None):
    """Return {predictor: (unf, uR, uF)} for one (token, target layer).

    Entry values are raw scores for base/combined and calibrated-source scores
    for combined_cal; calibration to p_cal is applied by the caller per policy.
    """
    maps = base_score_maps(T, tour, tl, prev_route, cur_tok, prev_tok)
    out = {}
    for p in BASE_PREDICTORS:
        out[p] = _select(maps[p], resident, max_n)
    # combined: max raw score over the union of base shortlists
    pool_uF, pool_uR, pool_unf = {}, {}, {}
    for p in BASE_PREDICTORS:
        unf, uR, uF = out[p]
        for e, raw in uF:
            if raw > pool_uF.get(e, 0.0):
                pool_uF[e] = raw
        for e, raw in uR:
            if raw > pool_uR.get(e, 0.0):
                pool_uR[e] = raw
        for e, raw in unf:
            if raw > pool_unf.get(e, 0.0):
                pool_unf[e] = raw
    comb_unf = _top_from_pool(pool_unf, max_n)
    comb_uF = _top_from_pool(pool_uF, max_n)
    comb_uR = _top_from_pool(pool_uR, max_n)
    out["combined"] = (comb_unf, comb_uR, comb_uF)
    # combined_cal: same union after mapping raw -> calibrated source p
    if cals is not None:
        pool_uF = {}
        pool_uR = {}
        for p in BASE_PREDICTORS:
            unf, uR, uF = out[p]
            cf, cr = cals[p]["F"], cals[p]["R"]
            for e, raw in uF:
                sc = cf.apply(raw)
                if sc > pool_uF.get(e, 0.0):
                    pool_uF[e] = sc
            for e, raw in uR:
                sc = cr.apply(raw)
                if sc > pool_uR.get(e, 0.0):
                    pool_uR[e] = sc
        cc_uF = _top_from_pool(pool_uF, max_n)
        cc_uR = _top_from_pool(pool_uR, max_n)
        out["combined_cal"] = (list(cc_uF), cc_uR, cc_uF)
    return out


# ----------------------------------------------------------------- calibration
class Calibration:
    """Empirical 4-quantile calibration: raw score -> P(correct)."""

    def __init__(self, edges, p_bins, p_glob, n, raw_bins):
        self.edges = edges
        self.p_bins = p_bins
        self.p_glob = p_glob
        self.n = n
        self.raw_bins = raw_bins  # [(raw_lo, raw_hi, n, hits, mean_raw)]

    def apply(self, raw):
        if self.n == 0 or not self.p_bins:
            return self.p_glob
        bi = 0
        for e in self.edges:
            if raw >= e:
                bi += 1
            else:
                break
        return self.p_bins[bi]

    def to_json(self):
        return {"n": self.n, "edges": self.edges, "p_bins": self.p_bins, "p_glob": self.p_glob,
                "raw_bins": [{"raw_lo": a, "raw_hi": b, "n": n, "hits": h, "mean_raw": mr}
                             for a, b, n, h, mr in self.raw_bins]}


def fit_calibration(samples, n_bins=4, min_pool=8):
    """Fit raw -> P(correct) on train samples [(raw, y)]. Returns (Calibration, stats)."""
    n = len(samples)
    if n == 0:
        return Calibration([], [], 0.5, 0, []), {"n": 0, "mean_raw": None, "mean_p_cal": None,
                                                "emp_rate": None, "brier": None}
    hits_all = sum(y for _, y in samples)
    p_glob = (hits_all + 1.0) / (n + 2.0)
    if n < min_pool:
        edges, nb = [], 1
    else:
        raws = sorted(r for r, _ in samples)
        edges = [raws[min(n - 1, (n * b) // n_bins)] for b in range(1, n_bins)]
        nb = n_bins
    counts = [(0, 0) for _ in range(nb)]
    for raw, y in samples:
        bi = bisect.bisect_right(edges, raw)
        h, m = counts[bi]
        counts[bi] = (h + y, m + 1)
    p_bins = [(h + 1.0) / (m + 2.0) for h, m in counts]
    cal = Calibration(edges, p_bins, p_glob, n, [])
    # train-side reliability
    pcs = [(cal.apply(raw), y) for raw, y in samples]
    bins = []
    for bi in range(nb):
        lo = -1e9 if bi == 0 else edges[bi - 1]
        hi = 1e9 if bi == nb - 1 else edges[bi]
        sub = [(raw, y) for raw, y in samples if bisect.bisect_right(edges, raw) == bi]
        if sub:
            bins.append((lo, hi, len(sub), sum(y for _, y in sub),
                         sum(r for r, _ in sub) / len(sub)))
    cal.raw_bins = bins
    stats = {
        "n": n,
        "mean_raw": sum(r for r, _ in samples) / n,
        "mean_p_cal": sum(pc for pc, _ in pcs) / n,
        "emp_rate": hits_all / n,
        "brier": sum((pc - y) ** 2 for pc, y in pcs) / n,
    }
    return cal, stats


def calibration_reliability(cal_samples):
    """Held-out reliability from accumulated test buckets {n,sum_p,sum_y,brier,bins}."""
    n = cal_samples["n"]
    if not n:
        return {"n": 0, "mean_p": None, "emp_rate": None, "brier": None, "bins": []}
    bins = []
    for bi in range(4):
        b = cal_samples["bins"][str(bi)]
        if b["n"]:
            bins.append({"lo": bi * 0.25, "hi": (bi + 1) * 0.25, "n": b["n"],
                         "mean_p": b["sum_p"] / b["n"], "emp_rate": b["sum_y"] / b["n"]})
    return {"n": n, "mean_p": cal_samples["sum_p"] / n, "emp_rate": cal_samples["sum_y"] / n,
            "brier": cal_samples["brier"] / n, "bins": bins}


# ----------------------------------------------------------------- aggregation
def new_agg(top_ns, thresholds):
    def z():
        return {"n": 0, "sum_p": 0.0, "sum_y": 0, "brier": 0.0,
                "bins": {str(i): {"n": 0, "sum_p": 0.0, "sum_y": 0} for i in range(4)}}
    return {
        "n_tokens": 0, "step_sum": 0.0, "n_trans": 0,
        "target_total": 0, "target_miss_total": 0,
        "oracle_miss_all": 0, "oracle_miss_l1": 0,
        "raw": {p: {str(n): {"pred": 0, "correct": 0} for n in top_ns} for p in PREDICTORS},
        "ng": {p: {pol: {str(n): {"pred": 0, "correct": 0, "wrong": 0, "trans_with": 0}
                         for n in top_ns} for pol in ("F", "R")} for p in PREDICTORS},
        "gate": {p: {pol: {str(n): {str(th): {"adm": 0, "correct": 0, "wrong": 0, "sum_p": 0.0}
                                        for th in thresholds} for n in top_ns}
                     for pol in ("F", "R")} for p in PREDICTORS},
        "rawgate": {p: {pol: {str(n): {"adm": 0, "correct": 0, "wrong": 0} for n in top_ns}
                        for pol in ("F", "R")} for p in PREDICTORS},
        "gateB": {p: {pol: {tag: {str(n): {"adm": 0, "correct": 0, "wrong": 0} for n in top_ns}
                            for tag in ("lo", "hi")} for pol in ("F", "R")} for p in PREDICTORS},
        "cal": {p: {"F": z(), "R": z()} for p in PREDICTORS},
    }


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict):
            if k not in a:
                a[k] = {}
            _merge(a[k], v)
        else:
            a[k] = a.get(k, 0) + v


def merge_aggs(aggs):
    out = None
    for a in aggs:
        if out is None:
            out = copy.deepcopy(a)
        else:
            _merge(out, a)
    return out


def add_token(agg, step_ms):
    agg["n_tokens"] += 1
    agg["step_sum"] += step_ms


def add_transition(agg, p, unf, uF, uR, target, resident, tl, top_ns, thresholds, p_gate, caps):
    """Accumulate one (token, target layer) transition for predictor p."""
    rb = agg["raw"][p]
    for n in top_ns:
        top = unf[:n]
        b = rb[str(n)]
        b["pred"] += len(top)
        b["correct"] += sum(1 for e, _ in top if e in target)

    for pol, u in (("F", uF), ("R", uR)):
        ngp = agg["ng"][p][pol]
        gp = agg["gate"][p][pol]
        rgp = agg["rawgate"][p][pol]
        gbp = agg["gateB"][p][pol]
        for n in top_ns:
            cand = u[:n]
            corr = sum(1 for e, r, pc in cand if e in target)
            b = ngp[str(n)]
            b["pred"] += len(cand)
            b["correct"] += corr
            b["wrong"] += len(cand) - corr
            b["trans_with"] += 1 if cand else 0
            for th in thresholds:
                adm = [(e, r, pc) for e, r, pc in cand if pc > th]
                ca = sum(1 for e, r, pc in adm if e in target)
                g = gp[str(n)][str(th)]
                g["adm"] += len(adm)
                g["correct"] += ca
                g["wrong"] += len(adm) - ca
                g["sum_p"] += sum(pc for _, _, pc in adm)
            radm = [(e, r, pc) for e, r, pc in cand if r > p_gate]
            rc = sum(1 for e, r, pc in radm if e in target)
            rg = rgp[str(n)]
            rg["adm"] += len(radm)
            rg["correct"] += rc
            rg["wrong"] += len(radm) - rc
            adm = [(e, r, pc) for e, r, pc in cand if pc > p_gate]
            for tag, cap in (("lo", caps[0]), ("hi", caps[1])):
                sel = adm[:cap]
                sc = sum(1 for e, r, pc in sel if e in target)
                gb = gbp[tag][str(n)]
                gb["adm"] += len(sel)
                gb["correct"] += sc
                gb["wrong"] += len(sel) - sc

    for pol, u in (("F", uF), ("R", uR)):
        cp = agg["cal"][p][pol]
        for e, r, pc in u:
            y = 1 if e in target else 0
            cp["n"] += 1
            cp["sum_p"] += pc
            cp["sum_y"] += y
            cp["brier"] += (pc - y) ** 2
            bi = 3 if pc >= 0.75 else (2 if pc >= 0.5 else (1 if pc >= 0.25 else 0))
            bb = cp["bins"][str(bi)]
            bb["n"] += 1
            bb["sum_p"] += pc
            bb["sum_y"] += y


# ------------------------------------------------------------------ evaluation
def _iter_tokens(run):
    """Yield (t, route, prev_route, is_decode, cur_tok, prev_tok) causally."""
    prev_route = None
    dec = run["decode_set"]
    tids = run["token_ids"]
    ptids = run["prev_token_ids"]
    rl = run["route_lists"]
    for t in run["tokens"]:
        route = rl[t]
        is_dec = t in dec
        cur_tok = tids.get(t) if is_dec else None
        prev_tok = ptids.get(t) if is_dec else None
        yield t, route, prev_route, is_dec, cur_tok, prev_tok
        prev_route = route


def _train_pass(specs, max_n, mode, base_cals):
    """Causal training walk over [(run, train_token_set)]. Rebuilds tables from
    scratch; collects calibration samples for base predictors (mode='base') or
    combined predictors (mode='combined'). No token sees its own route."""
    run0 = specs[0][0]
    T = Tables(len(run0["layers"]), run0["meta"]["experts"], run0["meta"].get("topk", 8))
    sF = {p: [] for p in (BASE_PREDICTORS if mode == "base" else COMBINED_PREDICTORS)}
    sR = {p: [] for p in (BASE_PREDICTORS if mode == "base" else COMBINED_PREDICTORS)}
    for run, train_set in specs:
        for t, route, prev_route, is_dec, cur_tok, prev_tok in _iter_tokens(run):
            if t not in train_set:
                continue
            if is_dec:
                for tl in range(len(run["layers"])):
                    resident = run["resident"][t][tl]
                    target = run["target"][t][tl]
                    lists = predict_lists(T, route, tl, prev_route, cur_tok, prev_tok,
                                          resident, max_n, cals=base_cals if mode == "combined" else None)
                    for p in (BASE_PREDICTORS if mode == "base" else COMBINED_PREDICTORS):
                        unf, uR, uF = lists[p]
                        if mode == "base":
                            for e, raw in uF:
                                sF[p].append((raw, 1 if e in target else 0))
                            for e, raw in uR:
                                sR[p].append((raw, 1 if e in target else 0))
                        else:
                            for e, raw in uF:
                                sF[p].append((raw, 1 if e in target else 0))
                            for e, raw in uR:
                                sR[p].append((raw, 1 if e in target else 0))
            T.add_token(route, tok=cur_tok if is_dec else None, prev_tok=prev_tok if is_dec else None)
            if prev_route is not None:
                T.add_transition(prev_route, route)
    return T, sF, sR


def _train_calibrations(train_specs, max_n):
    """Fit base + combined calibrations. Returns (tables_frozen, cals, train_stats)."""
    T, sF, sR = _train_pass(train_specs, max_n, "base", None)
    cals, train_stats = {}, {}
    for p in BASE_PREDICTORS:
        cf, stf = fit_calibration(sF[p])
        cr, str_ = fit_calibration(sR[p])
        cals[p] = {"F": cf, "R": cr}
        train_stats[p] = {"F": stf, "R": str_}
    # pass 2: combined predictors (fresh causal tables; base cals are fixed)
    T2, sF2, sR2 = _train_pass(train_specs, max_n, "combined", cals)
    for p in COMBINED_PREDICTORS:
        cf, stf = fit_calibration(sF2[p])
        cr, str_ = fit_calibration(sR2[p])
        cals[p] = {"F": cf, "R": cr}
        train_stats[p] = {"F": stf, "R": str_}
    return freeze_tables(T2), cals, train_stats


def _test_walk(agg, T, run, eval_tokens, cals, top_ns, thresholds, p_gate, caps, max_n, update_tables=True):
    """Evaluate `eval_tokens` of one run with frozen tables; accumulate into agg."""
    step_ms = run["step_ms"]
    ev = set(eval_tokens)
    for t, route, prev_route, is_dec, cur_tok, prev_tok in _iter_tokens(run):
        if t not in ev:
            continue
        add_token(agg, step_ms)
        for tl in range(len(run["layers"])):
            resident = run["resident"][t][tl]
            target = run["target"][t][tl]
            miss = len(target - resident)
            agg["n_trans"] += 1
            agg["target_total"] += len(target)
            agg["target_miss_total"] += miss
            agg["oracle_miss_all"] += miss
            if tl >= 1:
                agg["oracle_miss_l1"] += miss
            lists = predict_lists(T, route, tl, prev_route, cur_tok, prev_tok, resident, max_n, cals=cals)
            for p in PREDICTORS:
                unf, uR, uF = lists[p]
                cf, cr = cals[p]["F"], cals[p]["R"]
                uF_pc = [(e, raw, cf.apply(raw)) for e, raw in uF]
                uR_pc = [(e, raw, cr.apply(raw)) for e, raw in uR]
                add_transition(agg, p, unf, uF_pc, uR_pc, target, resident, tl,
                               top_ns, thresholds, p_gate, caps)
        if update_tables:
            # Causal online adaptation: the evaluated token's route is observed
            # only after its predictions are scored, exactly like r126 History.
            T.add_token(route, tok=cur_tok if is_dec else None, prev_tok=prev_tok if is_dec else None)
            if prev_route is not None:
                T.add_transition(prev_route, route)
            T._hot_frozen = [None] * len(T._hot_frozen)


def eval_within(run, cfg, max_n, top_ns, thresholds):
    """Train on prompt + first half of decode; evaluate the later decode tokens."""
    n_dec = len(run["decode_tokens"])
    n_train = int(n_dec * cfg.split_frac)
    n_train = max(cfg.min_train, min(n_dec - 1, n_train)) if n_dec > 1 else 0
    train_set = set(run["prefill_tokens"]) | set(run["decode_tokens"][:n_train])
    test_tokens = run["decode_tokens"][n_train:]
    train_specs = [(run, train_set)]
    T, cals, train_stats = _train_calibrations(train_specs, max_n)
    timing = run["timing"]
    p_gate = timing["p_star"]
    caps = (timing["cap_lo"], timing["cap_hi"])
    agg = new_agg(top_ns, thresholds)
    _test_walk(agg, T, run, test_tokens, cals, top_ns, thresholds, p_gate, caps, max_n,
               update_tables=not getattr(cfg, "freeze_tables", False))
    res = finalize(agg, cfg, run, timing, top_ns, thresholds, p_gate)
    res["train_stats"] = train_stats
    res["split"] = {"n_train_decode": n_train, "n_test_decode": len(test_tokens),
                    "train_tokens": len(train_set), "n_prefill": len(run["prefill_tokens"])}
    return res, agg


def eval_lopo(runs, held, cfg, max_n, top_ns, thresholds):
    """Leave-one-prompt-out: train on the other runs, add the held-out prompt's
    prefill routes, then evaluate its decode tokens (test tables update online
    unless --freeze-tables)."""
    train_runs = [r for i, r in enumerate(runs) if i != held]
    specs = [(r, set(r["tokens"])) for r in train_runs]
    T, cals, train_stats = _train_calibrations(specs, max_n)
    Tt = T.copy()
    prev = None
    for t in runs[held]["prefill_tokens"]:
        route = runs[held]["route_lists"][t]
        Tt.add_token(route, tok=None, prev_tok=None)
        if prev is not None:
            Tt.add_transition(prev, route)
        prev = route
    freeze_tables(Tt)
    run = runs[held]
    timing = run["timing"]
    p_gate = timing["p_star"]
    caps = (timing["cap_lo"], timing["cap_hi"])
    agg = new_agg(top_ns, thresholds)
    _test_walk(agg, Tt, run, run["decode_tokens"], cals, top_ns, thresholds, p_gate, caps, max_n,
               update_tables=not getattr(cfg, "freeze_tables", False))
    res = finalize(agg, cfg, run, timing, top_ns, thresholds, p_gate)
    res["train_stats"] = train_stats
    res["train_runs"] = [r["tag"] for r in train_runs]
    res["held_run"] = run["tag"]
    return res, agg


# --------------------------------------------------------------------- metrics
def wilson(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _pct(a, b):
    return a / b if b else 0.0


def _block(agg, p, n, pol, timing, n_tok, step_ms, p_gate):
    """Metrics for predictor p, prefix N, policy pol."""
    d = agg
    ng = d["ng"][p][pol][str(n)]
    uP = _pct(ng["correct"], ng["pred"])
    lo, hi = wilson(ng["correct"], ng["pred"])
    uR = _pct(ng["correct"], d["target_miss_total"])
    out = {
        "useful_candidates_per_tok": ng["pred"] / n_tok if n_tok else 0.0,
        "useful_precision": uP, "useful_precision_ci95": [lo, hi],
        "useful_recall": uR,
        "correct_per_tok": ng["correct"] / n_tok if n_tok else 0.0,
        "wrong_per_tok": ng["wrong"] / n_tok if n_tok else 0.0,
        "trans_with_useful_frac": _pct(ng["trans_with"], d["n_trans"]),
    }
    gp = d["gate"][p][pol][str(n)][str(p_gate)]
    s, w = timing["s_demand_ms"], timing["w_wrong_ms"]
    exp = (s * gp["sum_p"] - w * (gp["adm"] - gp["sum_p"])) / n_tok if n_tok else 0.0
    real = (s * gp["correct"] - w * gp["wrong"]) / n_tok if n_tok else 0.0
    out["gateA"] = {
        "adm_per_tok": gp["adm"] / n_tok if n_tok else 0.0,
        "precision": _pct(gp["correct"], gp["adm"]),
        "precision_ci95": list(wilson(gp["correct"], gp["adm"])),
        "correct_per_tok": gp["correct"] / n_tok if n_tok else 0.0,
        "wrong_per_tok": gp["wrong"] / n_tok if n_tok else 0.0,
        "expected_ms_per_tok": exp,
        "realized_ms_per_tok": real,
        "pct_of_decode_step": _pct(real, step_ms) * 100.0,
    }
    rg = d["rawgate"][p][pol][str(n)]
    rreal = (s * rg["correct"] - w * rg["wrong"]) / n_tok if n_tok else 0.0
    out["raw_gate"] = {"adm_per_tok": rg["adm"] / n_tok if n_tok else 0.0,
                       "precision": _pct(rg["correct"], rg["adm"]),
                       "realized_ms_per_tok": rreal}
    for tag in ("lo", "hi"):
        gb = d["gateB"][p][pol][tag][str(n)]
        out["gateB_" + tag] = {
            "adm_per_tok": gb["adm"] / n_tok if n_tok else 0.0,
            "precision": _pct(gb["correct"], gb["adm"]),
            "realized_ms_per_tok": (s * gb["correct"] - w * gb["wrong"]) / n_tok if n_tok else 0.0,
        }
    return out


def finalize(agg, cfg, run_ref, timing, top_ns, thresholds, p_gate):
    """Build the summary dict for one evaluated test set from its Agg."""
    n_tok = agg["n_tokens"]
    n_trans = agg["n_trans"]
    step_ms = agg["step_sum"] / n_tok if n_tok else timing["step_ms"]
    L = len(run_ref["layers"]) if run_ref else 1
    t_copy = timing["t_copy_ms"]
    miss_all_tok = agg["oracle_miss_all"] / n_tok if n_tok else 0.0
    miss_l1_tok = agg["oracle_miss_l1"] / n_tok if n_tok else 0.0
    s, w = timing["s_demand_ms"], timing["w_wrong_ms"]
    oracle_all = miss_all_tok * s
    oracle_l1 = miss_l1_tok * s
    out = {
        "n_tokens": n_tok,
        "n_transitions": n_trans,
        "layers": L,
        "step_ms": step_ms,
        "step_ms_weighted_source": "log" if run_ref and run_ref.get("step_src") == "log" else "mixed/fallback",
        "t_copy_ms": t_copy,
        "s_demand_ms": s,
        "w_wrong_ms": w,
        "p_star": p_gate,
        "target_experts_per_tok": agg["target_total"] / n_tok if n_tok else 0.0,
        "target_misses_per_tok": miss_all_tok,
        "copy_service_ms_per_tok": miss_all_tok * t_copy,
        "noncopy_ms_per_tok": max(0.0, step_ms - miss_all_tok * t_copy),
        "oracle_all_miss_ms_per_tok": oracle_all,
        "oracle_reachable_miss_ms_per_tok": oracle_l1,
        "oracle_reachable_misses_per_tok": miss_l1_tok,
        "oracle_all_pct_of_step": _pct(oracle_all, step_ms) * 100.0,
        "oracle_reachable_pct_of_step": _pct(oracle_l1, step_ms) * 100.0,
        "predictors": {},
        "calibration": {},
        "gate_sensitivity": [],
    }
    for p in PREDICTORS:
        out["predictors"][p] = {}
        for n in top_ns:
            rb = agg["raw"][p][str(n)]
            rawP = _pct(rb["correct"], rb["pred"])
            rawR = _pct(rb["correct"], agg["target_total"])
            out["predictors"][p][str(n)] = {
                "n": n,
                "raw_candidates_per_tok": rb["pred"] / n_tok if n_tok else 0.0,
                "raw_precision": rawP, "raw_recall": rawR,
                "F": _block(agg, p, n, "F", timing, n_tok, step_ms, p_gate),
                "R": _block(agg, p, n, "R", timing, n_tok, step_ms, p_gate),
            }
        cal_out = {}
        for pol in ("F", "R"):
            cs = agg["cal"][p][pol]
            cal_out[pol] = calibration_reliability(cs)
        out["calibration"][p] = cal_out
    # sensitivity: thresholds correspond to scenario p* = w/(s+w) with s=alpha*t_copy, w=beta*t_copy
    for sid, alpha, beta, label in SCENARIOS:
        s_s, w_s = alpha * t_copy, beta * t_copy
        th = 0.0 if w_s <= 0 else round(w_s / (s_s + w_s), 12)
        row = {"id": sid, "label": label, "s_demand_ms": s_s, "w_wrong_ms": w_s, "p_star": th,
               "predictors": {}}
        for p in PREDICTORS:
            row["predictors"][p] = {}
            for n in top_ns:
                g = agg["gate"][p]["F"][str(n)][str(th)]
                real = (s_s * g["correct"] - w_s * g["wrong"]) / n_tok if n_tok else 0.0
                row["predictors"][p][str(n)] = {
                    "adm_per_tok": g["adm"] / n_tok if n_tok else 0.0,
                    "precision": _pct(g["correct"], g["adm"]),
                    "correct_per_tok": g["correct"] / n_tok if n_tok else 0.0,
                    "realized_ms_per_tok": real,
                }
        out["gate_sensitivity"].append(row)
    # threshold sweep (F, each N, default s/w)
    out["threshold_sweep"] = {}
    for p in PREDICTORS:
        out["threshold_sweep"][p] = {}
        for n in top_ns:
            rows = []
            for th_ in thresholds:
                g = agg["gate"][p]["F"][str(n)][str(th_)]
                rows.append({
                    "threshold": th_,
                    "adm_per_tok": g["adm"] / n_tok if n_tok else 0.0,
                    "precision": _pct(g["correct"], g["adm"]),
                    "correct_per_tok": g["correct"] / n_tok if n_tok else 0.0,
                    "realized_ms_per_tok": (s * g["correct"] - w * g["wrong"]) / n_tok if n_tok else 0.0,
                })
            out["threshold_sweep"][p][str(n)] = rows
    out["agg"] = agg  # kept internally; stripped before JSON write
    return out


def run_analysis(cfg):
    """Run trace loading + within-trace + LOPO evaluation. Returns summary dict."""
    copy_gbs = cfg.copy_gbs
    top_ns = sorted(set(int(x) for x in (cfg.top_ns if isinstance(cfg.top_ns, (list, tuple)) else cfg.top_ns.split(",")) if str(x).strip()))
    max_n = max(top_ns + [MAX_N])
    thresholds = sorted(set(round(x, 12) for x in (set(THRESHOLDS) | {0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0})))

    trace_paths = [x for x in (cfg.trace if isinstance(cfg.trace, (list, tuple)) else cfg.trace.split(",")) if x.strip()]
    log_paths = [x for x in (cfg.run_log if isinstance(cfg.run_log, (list, tuple)) else (cfg.run_log or "").split(",")) if x.strip()]
    ids_paths = [x for x in (cfg.ids_out if isinstance(cfg.ids_out, (list, tuple)) else (cfg.ids_out or "").split(",")) if x.strip()]
    if log_paths and len(log_paths) != len(trace_paths):
        raise SystemExit("--run-log count must match --trace count (or omit it)")
    if ids_paths and len(ids_paths) != len(trace_paths):
        raise SystemExit("--ids-out count must match --trace count (or omit it)")
    if not log_paths:
        log_paths = [None] * len(trace_paths)
    if not ids_paths:
        ids_paths = [None] * len(trace_paths)

    runs = []
    for i, tp in enumerate(trace_paths):
        if not os.path.exists(tp):
            raise SystemExit(f"trace not found: {tp}")
        run = load_run(tp, log_paths[i], ids_paths[i], tag=None)
        run["timing"] = run_timing(run, copy_gbs, cfg.s_demand_ms, cfg.w_wrong_ms)
        runs.append(run)

    baseline = None
    if getattr(cfg, "baseline_log", None):
        if os.path.exists(cfg.baseline_log):
            baseline = parse_run_log(cfg.baseline_log)
        else:
            sys.stderr.write(f"warning: baseline log not found: {cfg.baseline_log}\n")
    # r126 fallback: if a trace-on log lacks decode timing, borrow the trace-off control's.
    if baseline and "decode_ms_per_step" in baseline:
        for r in runs:
            if r["step_src"] != "log":
                r["step_ms"] = baseline["decode_ms_per_step"]
                r["step_src"] = "baseline"
                r["timing"] = run_timing(r, copy_gbs, cfg.s_demand_ms, cfg.w_wrong_ms)

    freeze_tables = bool(getattr(cfg, "freeze_tables", False))
    summary = {
        "round": 129,
        "args": {"copy_gbs": copy_gbs, "top_ns": top_ns, "split_frac": cfg.split_frac,
                 "min_train": cfg.min_train, "s_demand_ms": cfg.s_demand_ms,
                 "w_wrong_ms": cfg.w_wrong_ms, "thresholds": thresholds,
                 "freeze_tables": freeze_tables,
                 "table_update": "frozen" if freeze_tables else "causal_online"},
        "traces": [],
        "baseline_log": baseline,
        "eval": {},
    }
    for r in runs:
        d = {k: v for k, v in r.items()
             if k not in ("routes", "route_lists", "resident", "target", "token_ids",
                          "prev_token_ids", "decode_set", "kinds", "lay")}
        d["trace"] = r["trace"]
        d["run_log"] = r["run_log"]
        d["ids_out"] = r["ids_out"]
        d["timing"] = r["timing"]
        d["per_layer"] = r["lay"]
        summary["traces"].append(d)

    # per-run caps used by Gate B (from each run's all-decode baseline)
    def caps_of(run):
        return (run["timing"]["cap_lo"], run["timing"]["cap_hi"])

    # p_gate: use default s/w (usually t_copy/t_copy -> 0.5); ensure it is a threshold key
    s_def = runs[0]["timing"]["s_demand_ms"]
    w_def = runs[0]["timing"]["w_wrong_ms"]
    p_gate = round(w_def / (s_def + w_def), 12) if (s_def + w_def) > 0 else 1.0
    if not any(abs(p_gate - th) < 1e-12 for th in thresholds):
        thresholds = sorted(set(thresholds) | {p_gate})

    # ---- within-trace splits
    within = {"per_trace": {}, "pooled": None}
    w_aggs = []
    for run in runs:
        if len(run["decode_tokens"]) < 2:
            continue
        res, agg = eval_within(run, cfg, max_n, top_ns, thresholds)
        within["per_trace"][run["tag"]] = res
        w_aggs.append(agg)
    if w_aggs:
        w_pool = merge_aggs(w_aggs)
        pooled = finalize(w_pool, cfg, runs[0], runs[0]["timing"], top_ns, thresholds, p_gate)
        pooled["runs"] = [r["tag"] for r in runs]
        # weighted step ms for reporting
        within["pooled"] = pooled
    summary["eval"]["within"] = within

    # ---- leave-one-prompt-out (only with >=2 runs)
    lopo = {"folds": {}, "pooled": None}
    if len(runs) >= 2:
        l_aggs = []
        for i in range(len(runs)):
            res, agg = eval_lopo(runs, i, cfg, max_n, top_ns, thresholds)
            lopo["folds"][runs[i]["tag"]] = res
            l_aggs.append(agg)
        l_pool = merge_aggs(l_aggs)
        pooled = finalize(l_pool, cfg, runs[0], runs[0]["timing"], top_ns, thresholds, p_gate)
        pooled["runs"] = [r["tag"] for r in runs]
        pooled["held_out"] = [r["tag"] for r in runs]
        # pooled step ms = token-weighted mean of fold step ms
        st = sum(runs[i]["step_ms"] * l_aggs[i]["n_tokens"] for i in range(len(runs)))
        nt = sum(a["n_tokens"] for a in l_aggs)
        pooled["step_ms"] = st / nt if nt else pooled["step_ms"]
        lopo["pooled"] = pooled
        summary["eval"]["lopo"] = lopo

    # drop raw Agg before JSON serialization
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != "agg"}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    summary_for_json = strip(summary)

    if getattr(cfg, "json_out", None):
        d = os.path.dirname(os.path.abspath(cfg.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(cfg.json_out, "w", encoding="utf-8") as f:
            json.dump(summary_for_json, f, indent=1)

    print_report(summary, cfg, thresholds, top_ns)
    return summary_for_json


# --------------------------------------------------------------------- report
def print_report(summary, cfg, thresholds, top_ns):
    W = sys.stdout.write
    runs = summary["traces"]
    W("=== Round-129 trace/evaluation set ===\n")
    W(f"eval thresholds p*: {[round(x, 4) for x in thresholds]}; N prefixes: {top_ns}; "
      f"split_frac={cfg.split_frac}; tables={summary['args']['table_update']}; "
      f"candidate policies F=filter-first (primary), R=r126 rank-first\n")
    W("\n=== Per-trace totals (decode baseline) ===\n")
    W("tag      cache                pre+dec  decisions  hit%all/dec   dec_miss/tok  dec_copy MB/tok      step ms  resident/layer  ids(rep)\n")
    for r in runs:
        b, t, meta = r["base"], r["timing"], r["meta"]
        st = r["token_stats"]
        ids = (f"{st['n_decode_ids']}(rep {st['repeat_events_after_first']}, bg {st['bigram_events_after_first']})"
               if r["token_ids_usable"] else "none")
        W(f"{r['tag']:<8} {b['slots_per_layer']}/layer {b['slots']:>5} slots {r['resident_mean']:.0f} res  "
          f"{b['n_prefill_tokens']:>3}+{b['n_decode_tokens']:<3}  {b['expert_decisions']:>9}  "
          f"{b['hit_rate']*100:>5.1f}/{b['decode_hit_rate']*100:<5.1f}  {b['decode_misses_per_token']:>10.2f}  "
          f"{b['decode_miss_mb_per_token']:>6.1f} MB ({b['decode_miss_mib_per_token']:>5.1f} MiB)  "
          f"{t['step_ms']:>6.1f}  {r['resident_mean']:.1f} ({r['resident_min']}..{r['resident_max']})  {ids}\n")
    W("\n")
    for r in runs:
        b, rl, t = r["base"], r["runlog"] or {}, r["timing"]
        cache_mib = (r["meta"].get("slots") or 0) * (r["meta"].get("slot_bytes") or 0) / 1048576.0
        W(f"[{r['tag']}] trace={r['trace']} ({b['route_lines']} lines, {b['expert_decisions']} decisions)\n")
        W(f"  cache: {r['meta'].get('slots')} slots = {r['meta'].get('slots_per_layer')}/layer x {r['meta'].get('slot_mib')} MiB "
          f"({cache_mib:.0f} MiB; slot_bytes={r['meta'].get('slot_bytes')}); requested expert_cache_mib={r['meta'].get('expert_cache_mib')}\n")
        if rl:
            W(f"  engine: hit {rl.get('moe_hit_rate')}% ({rl.get('moe_hits')}/{rl.get('moe_uses')}); uploaded {rl.get('moe_uploaded_mb')} MB "
              f"(avg {rl.get('moe_avg_mb_tok')} MB/tok over {rl.get('moe_steps')} tok); moe {rl.get('moe_avg_ms_tok')} ms/tok "
              f"(gpu {rl.get('moe_gpu_ms_tok')} + host {rl.get('moe_host_ms_tok')}); generated {rl.get('gen_tokens')} in {rl.get('decode_ms')} ms, "
              f"decode_step {rl.get('decode_ms_per_step')} ms; prompt {rl.get('prefill_ms')} ms; preload {rl.get('preload_mib')} MiB; "
              f"budget {rl.get('budget_gib')} GiB (used {rl.get('budget_used_gib')}, free {rl.get('budget_free_gib')})\n")
            hits_ok = rl.get("moe_hits") == b["hits"] and rl.get("moe_uses") == b["expert_decisions"]
            copies_total = rl.get("moe_uploaded_mb", 0) * 1e6 / b["slot_bytes"] if b["slot_bytes"] else 0
            pre_copies = copies_total - b["decode_misses"]
            W(f"  consistency: trace hits/uses {b['hits']}/{b['expert_decisions']} vs engine {rl.get('moe_hits')}/{rl.get('moe_uses')} -> "
              f"{'MATCH' if hits_ok else 'MISMATCH'}; uploads imply {copies_total:.0f} copies = {b['decode_misses']} decode misses + "
              f"~{pre_copies:.0f} grouped-prefill copies\n")
        W(f"  timing model (all-decode baseline): t_copy={t['t_copy_ms']:.4f} ms; copy service {t['copy_service_ms_per_token']:.2f} ms/tok; "
          f"noncopy {t['noncopy_ms_per_token']:.2f} ms/tok; W_lo={t['window_lo_ms_per_layer']:.3f} / W_hi={t['window_hi_ms_per_layer']:.3f} ms/layer "
          f"-> Gate B caps lo={t['cap_lo']}, hi={t['cap_hi']}\n")
        if r["token_ids_usable"]:
            W(f"  token ids: {r['token_stats']['n_decode_ids']} decode input ids ({r['token_stats']['n_unique']} unique); "
              f"repeat events {r['token_stats']['repeat_events_after_first']}; bigram repeat events {r['token_stats']['bigram_events_after_first']}; "
              f"top repeats {[(x['token_id'], x['count']) for x in r['token_stats']['top_repeats']]}\n")
        else:
            W("  token ids: unavailable (pass --ids-out <--token-ids stdout>); token/bigram predictors disabled\n")
    if summary.get("baseline_log"):
        bl = summary["baseline_log"]
        W(f"\nbaseline trace-off control ({bl.get('path')}): decode {bl.get('decode_ms_per_step')} ms/step, "
          f"hit {bl.get('moe_hit_rate')}% ({bl.get('moe_hits')}/{bl.get('moe_uses')}), uploaded {bl.get('moe_uploaded_mb')} MB\n")

    # per-layer summary
    W("\n=== Per-layer expert frequency (per trace; full tables in JSON) ===\n")
    for r in runs:
        lay = r["per_layer"]
        def mean(k):
            return sum(x[k] for x in lay) / len(lay)
        mr = [x["miss_rate"] for x in lay]
        W(f"[{r['tag']}] distinct/layer {mean('distinct_experts'):.1f}; top-1 {mean('top1_share')*100:.1f}%, top-8 {mean('top8_share')*100:.1f}%, "
          f"top-16 {mean('top16_share')*100:.1f}%, top-32 {mean('top32_share')*100:.1f}%; miss rate range {min(mr)*100:.1f}%..{max(mr)*100:.1f}% "
          f"(mean {mean('miss_rate')*100:.1f}%)\n")

    ev = summary["eval"]
    within = ev["within"]
    lopo = ev.get("lopo")
    multi = lopo is not None
    if multi:
        W("\n" + "=" * 100 + "\n=== HELD-OUT LOPO (leave-one-prompt-out; primary) ===\n" + "=" * 100 + "\n")
        print_full_eval("LOPO pooled held-out", lopo["pooled"], thresholds, top_ns, W)
        W("\n--- LOPO per-fold (held-out prompt) ---\n")
        for tag, res in lopo["folds"].items():
            W(f"[fold held={tag}; train on {res.get('train_runs')}; n_test={res['n_tokens']} tok, step {res['step_ms']:.1f} ms]\n")
            print_compact_eval(res, top_ns, W, n_filter=8)
        W("\n" + "=" * 100 + "\n=== WITHIN-TRACE train/test (prompt + first half decode -> later half) ===\n" + "=" * 100 + "\n")
        for tag, res in within["per_trace"].items():
            W(f"[within {tag}: train {res['split']['n_train_decode']} decode + {res['split']['n_prefill']} prefill tokens; "
              f"test {res['split']['n_test_decode']} tok; step {res['step_ms']:.1f} ms]\n")
            print_compact_eval(res, top_ns, W, n_filter=8)
        if within.get("pooled"):
            W("\n[within pooled per-trace held-out]\n")
            print_compact_eval(within["pooled"], top_ns, W, n_filter=8)
    else:
        W("\n" + "=" * 100 + "\n=== WITHIN-TRACE train/test (prompt + first half decode -> later half; single trace) ===\n" + "=" * 100 + "\n")
        res = within["per_trace"][runs[0]["tag"]]
        W(f"[train {res['split']['n_train_decode']} decode + {res['split']['n_prefill']} prefill tokens; "
          f"test {res['split']['n_test_decode']} decode tokens; step {res['step_ms']:.1f} ms]\n")
        print_full_eval("WITHIN-TRACE held-out", res, thresholds, top_ns, W)
    W("\n")


def _print_timing_line(res, W):
    W(f"test tokens {res['n_tokens']} x {res['layers']} layers; step {res['step_ms']:.2f} ms/tok (obs); "
      f"test misses/tok {res['target_misses_per_tok']:.2f}; copy service {res['copy_service_ms_per_tok']:.2f} ms/tok; "
      f"noncopy {res['noncopy_ms_per_tok']:.2f} ms/tok; s={res['s_demand_ms']:.4f}, w={res['w_wrong_ms']:.4f} -> p*={res['p_star']:.3f}\n")
    W(f"oracle bound on evaluated tokens: all misses {res['target_misses_per_tok']:.2f}/tok -> {res['oracle_all_miss_ms_per_tok']:.2f} ms/tok "
      f"({res['oracle_all_pct_of_step']:.1f}% of step); reachable L>=1 {res['oracle_reachable_misses_per_tok']:.2f}/tok -> "
      f"{res['oracle_reachable_miss_ms_per_tok']:.2f} ms/tok ({res['oracle_reachable_pct_of_step']:.1f}%)\n")


def print_full_eval(title, res, thresholds, top_ns, W):
    W(f"\n--- {title} ---\n")
    _print_timing_line(res, W)
    W("\n[Predictor quality; useful = non-resident experts. F=filter-first (primary); R=r126 rank-first]\n")
    W("pred           N  rawP% rawR% |  F: uP%  [95% CI]     uR%  cand/tok corr/tok wrong/tok | R: uP%   uR%  cand/tok\n")
    for p in PREDICTORS:
        for n in top_ns:
            b = res["predictors"][p][str(n)]
            f, r = b["F"], b["R"]
            lo, hi = f["useful_precision_ci95"]
            W(f"{p:<13} {n:>2}  {b['raw_precision']*100:>5.1f} {b['raw_recall']*100:>5.1f} | "
              f"{f['useful_precision']*100:>6.1f} [{lo*100:>5.1f},{hi*100:>5.1f}] {f['useful_recall']*100:>5.1f}  "
              f"{f['useful_candidates_per_tok']:>7.2f} {f['correct_per_tok']:>8.2f} {f['wrong_per_tok']:>8.2f} | "
              f"{r['useful_precision']*100:>6.1f} {r['useful_recall']*100:>5.1f}  {r['useful_candidates_per_tok']:>7.2f}\n")
        W("\n")
    W("note: rawP/rawR use top-N unfiltered candidates (may include resident experts; for combined_cal 'raw' = calibrated-source score); "
      "F/R gate blocks below use calibrated p.\n")

    W("\n[Calibration: train-fitted 4-quantile raw->P(correct); held-out reliability]\n")
    W("pred           pol  train_n mean_raw mean_pc  emp%  brier | test_n mean_pc emp%  brier\n")
    for p in PREDICTORS:
        for pol in ("F", "R"):
            ts = res.get("train_stats", {}).get(p, {}).get(pol, {})
            cs = res["calibration"][p][pol]
            def fmt(x, d=3):
                return "  n/a" if x is None else f"{x:>{d}.{d}f}" if isinstance(x, float) else f"{x:>{d}}"
            W(f"{p:<13} {pol:<4} {fmt(ts.get('n'), 7)} {fmt(ts.get('mean_raw'))} {fmt(ts.get('mean_p_cal'))} "
              f"{fmt(None if ts.get('emp_rate') is None else ts['emp_rate']*100, 5)} {fmt(ts.get('brier'), 5)} | "
              f"{fmt(cs.get('n'), 6)} {fmt(cs.get('mean_p'))} {fmt(None if cs.get('emp_rate') is None else cs['emp_rate']*100, 5)} {fmt(cs.get('brier'), 5)}\n")
    W("\nheld-out calibration buckets (policy F; p_cal ranges):\n")
    for p in PREDICTORS:
        cs = res["calibration"][p]["F"]
        if not cs["n"]:
            W(f"  {p:<13} no held-out candidates\n")
            continue
        parts = [f"[{b['lo']:.2f},{b['hi']:.2f}) n={b['n']:>4} p={b['mean_p']:.3f} emp={b['emp_rate']:.3f}" for b in cs["bins"]]
        W(f"  {p:<13} n={cs['n']:>5} mean_p={cs['mean_p']:.3f} emp={cs['emp_rate']:.3f} brier={cs['brier']:.4f} | " + "  ".join(parts) + "\n")

    W("\n[Gate A: calibrated p*s - (1-p)*w > 0, p* = %.3f; default s=w=t_copy; primary policy F]\n" % res["p_star"])
    W("pred           N  adm/tok  prec%  correct/tok wrong/tok  exp ms/tok  real ms/tok  %step | raw-p gate adm/tok real ms/tok | R: adm/tok prec% real ms/tok\n")
    for p in PREDICTORS:
        for n in top_ns:
            f = res["predictors"][p][str(n)]["F"]
            r = res["predictors"][p][str(n)]["R"]
            g, rg = f["gateA"], f["raw_gate"]
            W(f"{p:<13} {n:>2}  {g['adm_per_tok']:>7.2f}  {g['precision']*100:>5.1f}  {g['correct_per_tok']:>9.2f}  {g['wrong_per_tok']:>7.2f}  "
              f"{g['expected_ms_per_tok']:>9.3f}  {g['realized_ms_per_tok']:>10.3f}  {g['pct_of_decode_step']:>5.2f}% | "
              f"{rg['adm_per_tok']:>7.2f} {rg['realized_ms_per_tok']:>10.3f} | "
              f"{r['gateA']['adm_per_tok']:>7.2f} {r['gateA']['precision']*100:>5.1f} {r['gateA']['realized_ms_per_tok']:>10.3f}\n")
        W("\n")

    W("[Gate B: Gate A + per-layer window caps from each trace's all-decode baseline; policy F]\n")
    W("pred           N   lo: adm/tok prec% real ms/tok   |  hi: adm/tok prec% real ms/tok\n")
    for p in PREDICTORS:
        for n in top_ns:
            f = res["predictors"][p][str(n)]["F"]
            lo, hi = f["gateB_lo"], f["gateB_hi"]
            W(f"{p:<13} {n:>2}  {lo['adm_per_tok']:>7.2f} {lo['precision']*100:>5.1f} {lo['realized_ms_per_tok']:>11.3f} | "
              f"{hi['adm_per_tok']:>7.2f} {hi['precision']*100:>5.1f} {hi['realized_ms_per_tok']:>11.3f}\n")
        W("\n")

    W("[Gate break-even sensitivity (policy F, N=8): s=alpha*t_copy, w=beta*t_copy; cells adm/tok prec% real ms/tok]\n")
    sens_pairs = [("xlayer_all", 8), ("temporal", 8), ("hot", 8), ("token", 8), ("bigram", 8), ("combined", 8), ("combined_cal", 8)]
    W("scenario                         s/t  w/t   p*   " + "  ".join(f"{p}/N{n}" for p, n in sens_pairs) + "\n")
    for row in res["gate_sensitivity"]:
        cells = []
        for p, n in sens_pairs:
            c = row["predictors"][p][str(n)]
            cells.append(f"{c['adm_per_tok']:.2f}/{c['precision']*100:.0f}%/{c['realized_ms_per_tok']:+.3f}")
        W(f"{row['id']:<32} {row['s_demand_ms']/res['t_copy_ms']:.1f}  {row['w_wrong_ms']/res['t_copy_ms']:.1f}  {row['p_star']:.3f}  "
          + "  ".join(cells) + "\n")

    W("\n[Threshold sweep (policy F, N=8, default s=w=t_copy): realized = (correct-wrong)*t_copy/tok]\n")
    key_preds = ["xlayer_all", "token", "bigram", "combined", "combined_cal"]
    W("threshold  " + "  ".join(f"{p:>30}" for p in key_preds) + "\n")
    W("           " + "  ".join(f"{'adm/tok prec% corr/tok real':>30}" for _ in key_preds) + "\n")
    sweep = res["threshold_sweep"]
    for i, th in enumerate(thresholds):
        cells = []
        for p in key_preds:
            r = sweep[p]["8"][i]
            cells.append(f"{r['adm_per_tok']:>7.2f} {r['precision']*100:>5.1f} {r['correct_per_tok']:>7.2f} {r['realized_ms_per_tok']:+.3f}")
        W(f"{th:>9.4f}  " + "  ".join(cells) + "\n")


def print_compact_eval(res, top_ns, W, n_filter=8):
    W("pred           N  uP_F%  uR_F%  cand/tok corr/tok | gateA_F: adm/tok prec% corr/tok real ms/tok | R: uP% real ms/tok\n")
    for p in PREDICTORS:
        for n in top_ns:
            if n_filter is not None and n != n_filter:
                continue
            b = res["predictors"][p][str(n)]
            f, r = b["F"], b["R"]
            g = f["gateA"]
            W(f"{p:<13} {n:>2}  {f['useful_precision']*100:>5.1f}  {f['useful_recall']*100:>5.1f}  {f['useful_candidates_per_tok']:>7.2f} "
              f"{f['correct_per_tok']:>7.2f} | {g['adm_per_tok']:>7.2f} {g['precision']*100:>5.1f} {g['correct_per_tok']:>7.2f} "
              f"{g['realized_ms_per_tok']:>+10.3f} | {r['useful_precision']*100:>5.1f} {r['gateA']['realized_ms_per_tok']:>+10.3f}\n")
    W("\n")


# -------------------------------------------------------------------- self-test
def self_test():
    """Synthetic 2-prompt check: trace parsing, causal train/test, LOPO, token
    predictor, calibration, gate arithmetic."""
    import contextlib
    import io

    L, ne, K = 4, 8, 2
    meta = {"v": 1, "type": "meta", "arch": "test", "layers": L, "experts": ne, "topk": K,
            "slots_per_layer": 3, "slots": 12, "slot_bytes": 1000, "slot_mib": 0.001, "chunk": 4,
            "expert_cache_mib": 1}
    base_seq = [("prefill", [0, 1], [2, 3], [0, 4], [0, 1])] * 4 + \
               [("decode", [0, 1], [2, 3], [0, 4], [0, 1])] * 5
    resident = [[0, 1, 2], [2, 3, 4], [0, 4, 5], [0, 1, 2]]
    tmpdir = tempfile.mkdtemp(prefix="prefetch_selftest_")
    ids_text = "generated ids: [11, 12, 11, 12, 11, 12]\n"
    traces, outs = [], []
    try:
        for k in range(2):
            tp = os.path.join(tmpdir, f"t{k}.jsonl")
            op = os.path.join(tmpdir, f"t{k}.out")
            lines = [json.dumps(meta)]
            for t, (kind, *per_layer) in enumerate(base_seq):
                for l in range(L):
                    ex = per_layer[l]
                    rr = resident[(t + l) % L] if kind == "decode" else resident[l]
                    hit = [1 if e in rr else 0 for e in ex]
                    res = sorted(set(rr) | set(e for e, h in zip(ex, hit) if h))
                    lines.append(json.dumps({"v": 1, "kind": kind, "token": t, "layer": l, "experts": ex,
                                             "hit": hit, "resident": res}))
            with open(tp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            with open(op, "w", encoding="utf-8") as f:
                f.write(ids_text)
            traces.append(tp)
            outs.append(op)

        cfg = argparse.Namespace(
            trace=",".join(traces), run_log=None, ids_out=",".join(outs), baseline_log=None,
            json_out=os.path.join(tmpdir, "out.json"), copy_gbs=6.9, top_ns="1,2,4,8",
            split_frac=0.5, min_train=2, mode="auto", s_demand_ms=None, w_wrong_ms=None,
            freeze_tables=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summ = run_analysis(cfg)
        assert os.path.exists(cfg.json_out), "json output missing"
        assert len(summ["traces"]) == 2
        tr = summ["traces"][0]
        assert tr["base"]["n_tokens"] == 9 and tr["base"]["n_decode_tokens"] == 5
        assert tr["token_ids_usable"] is True
        assert tr["token_stats"]["repeat_events_after_first"] == 3
        w = summ["eval"]["within"]["per_trace"]
        assert len(w) == 2
        r0 = w[os.path.splitext(os.path.basename(traces[0]))[0]]
        # target/oracle totals must be counted once per transition, not once per predictor
        assert abs(r0["target_experts_per_tok"] - 8.0) < 1e-9, r0["target_experts_per_tok"]
        assert r0["n_transitions"] == r0["n_tokens"] * 4, (r0["n_transitions"], r0["n_tokens"])
        assert 0.0 < r0["target_misses_per_tok"] <= 8.0, r0["target_misses_per_tok"]
        assert abs(r0["oracle_all_miss_ms_per_tok"] - r0["target_misses_per_tok"] * r0["t_copy_ms"]) < 1e-9
        assert len(r0["gate_sensitivity"]) == len(SCENARIOS)
        assert len(r0["threshold_sweep"]["xlayer_all"]["8"]) >= 10
        tok8 = r0["predictors"]["token"]["8"]["F"]
        assert tok8["useful_candidates_per_tok"] > 0.0, tok8
        assert tok8["useful_precision"] > 0.5, tok8
        xl = r0["predictors"]["xlayer_all"]["8"]["F"]
        assert xl["useful_candidates_per_tok"] > 0.0, xl
        # gate arithmetic: with s=w=t_copy, realized = (correct-wrong)*t_copy/n_tok
        g = xl["gateA"]
        exp_real = (g["correct_per_tok"] - g["wrong_per_tok"]) * r0["t_copy_ms"]
        assert abs(g["realized_ms_per_tok"] - exp_real) < 1e-9, (g, exp_real)
        gr = r0["predictors"]["xlayer_all"]["8"]["R"]["gateA"]
        exp_real_r = (gr["correct_per_tok"] - gr["wrong_per_tok"]) * r0["t_copy_ms"]
        assert abs(gr["realized_ms_per_tok"] - exp_real_r) < 1e-9, (gr, exp_real_r)
        assert abs(r0["p_star"] - 0.5) < 1e-9
        # LOPO present with 2 runs and token predictor trained cross-prompt
        lr = summ["eval"]["lopo"]["pooled"]
        assert lr["n_tokens"] == 10
        lt = lr["predictors"]["token"]["8"]["F"]
        assert lt["useful_candidates_per_tok"] > 0.0, lt
        assert lt["useful_precision"] > 0.5, lt
        # calibration maps in [0,1] and finite
        for p in PREDICTORS:
            for pol in ("F", "R"):
                c = r0["calibration"][p][pol]
                if c["n"]:
                    assert 0.0 <= c["mean_p"] <= 1.0
        # R (r126-style) useful list is never larger than F's top-8 pool
        rr = r0["predictors"]["xlayer_all"]["8"]
        assert rr["R"]["useful_candidates_per_tok"] <= rr["F"]["useful_candidates_per_tok"] + 1e-9
        print("self-test OK: 2 synthetic traces -> within + LOPO; token uP=%.2f uR=%.2f, xlayer_all uP=%.2f; "
              "gate real=%.4f ms/tok; cal n(F/R)=%d/%d" % (
                  tok8["useful_precision"], tok8["useful_recall"], xl["useful_precision"],
                  r0["predictors"]["xlayer_all"]["8"]["F"]["gateA"]["realized_ms_per_tok"],
                  r0["calibration"]["xlayer_all"]["F"]["n"], r0["calibration"]["xlayer_all"]["R"]["n"]))
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=DEFAULT_TRACE,
                    help="trace path, or comma-separated list (r127 multi-prompt)")
    ap.add_argument("--run-log", default=None,
                    help="trace-on stderr log path(s), comma-separated, matching --trace")
    ap.add_argument("--ids-out", default=None,
                    help="--token-ids stdout path(s), comma-separated, matching --trace")
    ap.add_argument("--baseline-log", default=None, help="optional trace-off control log")
    ap.add_argument("--json-out", default=DEFAULT_JSON)
    ap.add_argument("--copy-gbs", type=float, default=COPY_GBS_DEFAULT)
    ap.add_argument("--top-ns", default="1,2,4,8")
    ap.add_argument("--split-frac", type=float, default=0.5,
                    help="fraction of each trace's decode tokens used to train within-trace (default 0.5)")
    ap.add_argument("--min-train", type=int, default=2)
    ap.add_argument("--freeze-tables", action="store_true",
                    help="also freeze route tables at the train/test boundary (default: causal online updates)")
    ap.add_argument("--s-demand-ms", type=float, default=None,
                    help="critical-path ms saved per correctly prefetched expert (default = t_copy)")
    ap.add_argument("--w-wrong-ms", type=float, default=None,
                    help="expected link-service ms wasted per wrong prefetch (default = t_copy)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    run_analysis(args)


if __name__ == "__main__":
    main()
