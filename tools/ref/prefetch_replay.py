#!/usr/bin/env python3
"""Offline replay of Magnitude-style next-layer expert prefetch (Qwen3-30B MoE).

Reads a route trace produced by `INF_MOE_ROUTE_TRACE=<path>` (see
crates/inferdna2-engine/src/moe.rs) and replays predictor + economic-gate ideas
offline; it does not run or change inference.

Trace format (JSONL):
  {"v":1,"type":"meta","arch":"qwen3moe","layers":48,"experts":128,"topk":8,
   "slots_per_layer":N,"slots":M,"slot_bytes":B,"slot_mib":X,"chunk":C,
   "expert_cache_mib":Z}
  {"v":1,"kind":"prefill"|"decode","token":<abs pos>,"layer":L,
   "experts":[e0..e7],"hit":[0|1,...],"resident":[resident expert ids at layer start]}

`hit` is derived from `resident` at record time; replay cross-checks them.
"token" is the absolute position; `prefill` lines are the prompt chunk (grouped
prefill), `decode` lines are the tokens fed on the decode path (max_new-1 of
them: the first generated token comes out of the prompt prefill). Each token is
evaluated at every layer 0..L-1.

"Useful" prefetch candidates are predicted experts that are NOT already resident
at the target layer (resident set is known at prediction time because the slot
cache is partitioned per layer). The target is the top-k set actually routed at
that layer; a useful candidate is correct iff it is a routed miss.

Predictors (causal/online: history uses only tokens before the evaluated one,
including prompt-token routes known once prefill finishes):
  xlayer_top1 / xlayer_top2 / xlayer_all
        Cross-layer co-activation P(e_{L+1}|e_L) = c/(seen+2) (Magnitude-style),
        sourced from the top-1/top-2/all-8 experts routed at layer L; multi-source
        rows combined with noisy-OR. Cannot target layer 0 (no preceding layer).
  temporal
        Repeat predictor: previous token's routed experts at the same target
        layer, p = (repeat+1)/(seen+2) per (layer, expert). Covers layer 0 too.
  hot
        Causal per-layer frequency top-N, p = freq/total. Covers layer 0 too.
  combined
        Candidate union of xlayer_all + temporal + hot, raw score = max(source
        scores) (conservative best-source; no independence assumed).

Probability calibration: raw scores are not trustworthy for a gate (noisy-OR
over 8 sparse rows is badly overconfident). Each predictor's useful candidates
(top max_n per transition) are mapped through a 4-quantile empirical calibration
fitted leave-one-token-out over the decode tokens:
    p_cal = (hits_bin + 1) / (n_bin + 2),  bins = quantiles of raw score
Loop: the token being gated is excluded from the calibration pool. An online
implementation would learn the same mapping from prompt/early-decode outcomes
(Magnitude's "measured calibration"); the LOO estimate is offline-fitted and
should be read as optimistic-but-small-sample.

Economic gate (Magnitude `cost-model/src/regime.rs`):
    saving = p * s_demand - (1 - p) * w_wrong ; admit iff saving > 0
Defaults: s_demand = w_wrong = one expert slot copy (t_copy = slot_bytes /
copy_gbs), i.e. bandwidth-bound with no idle PCIe slack: a right prefetch hides
one copy (s_demand), a wrong one steals the same link service (w_wrong), so
p* = w/(s+w) = 0.5. Sensitivity to hidden fraction / contention is printed.
Gate B additionally caps admitted copies per layer transition by the measured
non-copy window:
  W_lo = max(0, decode_ms/tok - decode_miss_bytes/tok / copy_gbs) / layers
  W_hi = decode_ms/tok / layers
  cap = floor(W / t_copy)   (only fully hideable copies admitted)

Usage:
  python tools/ref/prefetch_replay.py \
      --trace tools/ref/scan_work/qwen30_prefetch_trace.jsonl \
      --run-log tools/ref/scan_work/qwen30_trace_on.log \
      --baseline-log tools/ref/scan_work/qwen30_trace_off.log
  python tools/ref/prefetch_replay.py --self-test   # synthetic 4-layer check
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCAN = os.path.join(ROOT, "tools", "ref", "scan_work")
DEFAULT_TRACE = os.path.join(SCAN, "qwen30_prefetch_trace.jsonl")
DEFAULT_JSON = os.path.join(SCAN, "qwen30_prefetch_replay.json")
COPY_GBS_DEFAULT = 6.9  # measured Qwen3-30B expert-miss PCIe copy, docs/STATUS.md
DECODE_MS_FALLBACK = 33.4  # docs/STATUS.md 8-gen with profile
PREDICTORS = ["xlayer_top1", "xlayer_top2", "xlayer_all", "temporal", "hot", "combined"]


# --------------------------------------------------------------------------- trace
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
            routes[(t, l)] = {
                "experts": ex,
                "hit": hit,
                "resident": res,
                "kind": r.get("kind", "?"),
            }
    if meta is None:
        raise SystemExit(f"{path}: missing meta header line")
    if not routes:
        raise SystemExit(f"{path}: no route lines")
    return meta, routes


def parse_run_log(path):
    """Parse stderr of `inferdna2 run` (trace-on or trace-off). Whitespace-flattened
    so PowerShell's native-stderr wrapping does not break the regexes."""
    raw = open(path, "rb").read()
    # PowerShell `2>` writes UTF-16LE with a BOM for native commands; plain UTF-8
    # logs come from cmd/other shells. Decode both, then flatten whitespace so
    # PowerShell's line wrapping cannot split a field.
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]:
        txt = raw.decode("utf-16", errors="replace")
    else:
        txt = raw.decode("utf-8", errors="replace")
    flat = re.sub(r"\s+", " ", txt)
    out = {"path": path}
    m = re.search(
        r"\[moe\] (\d+) layers, hidden (\d+), heads \d+/\d+, experts top-(\d+)/(\d+), "
        r"moe_ffn (\d+), vocab (\d+); kv=(\w+) ctx=(\d+) .*?prompt (\d+) tokens",
        flat,
    )
    if m:
        out.update(
            layers=int(m.group(1)),
            hidden=int(m.group(2)),
            topk=int(m.group(3)),
            experts=int(m.group(4)),
            moe_ffn=int(m.group(5)),
            kv=m.group(7),
            ctx=int(m.group(8)),
            prompt_tokens=int(m.group(9)),
        )
    m = re.search(r"\[inferdna2\] prompt processed in ([\d.]+) ms", flat)
    if m:
        out["prefill_ms"] = float(m.group(1))
    m = re.search(
        r"\[inferdna2\] generated (\d+) tokens in ([\d.]+) ms \([^)]*\); decode_step avg ([\d.]+) ms",
        flat,
    )
    if m:
        out.update(
            gen_tokens=int(m.group(1)),
            decode_ms=float(m.group(2)),
            decode_ms_per_step=float(m.group(3)),
        )
    m = re.search(
        r"\[moe\] hit ([\d.]+)% \((\d+)/(\d+)\), uploaded ([\d.]+) MB \(avg ([\d.]+) MB/tok\), "
        r"([\d.]+) ms/tok \(gpu ([\d.]+) \+ host ([\d.]+)\)(.*?) over (\d+) tok",
        flat,
    )
    if m:
        out.update(
            moe_hit_rate=float(m.group(1)),
            moe_hits=int(m.group(2)),
            moe_uses=int(m.group(3)),
            moe_uploaded_mb=float(m.group(4)),
            moe_avg_mb_tok=float(m.group(5)),
            moe_avg_ms_tok=float(m.group(6)),
            moe_gpu_ms_tok=float(m.group(7)),
            moe_host_ms_tok=float(m.group(8)),
            moe_extra=m.group(9).strip(),
            moe_steps=int(m.group(10)),
        )
    m = re.search(r"expert cache (\d+) slots \((\d+)/layer, .*?\) x ([\d.]+) MiB", flat)
    if m:
        out.update(
            slots=int(m.group(1)),
            slots_per_layer=int(m.group(2)),
            slot_mib=float(m.group(3)),
        )
    m = re.search(r"generated ids: \[(.*?)\]", flat)
    if m:
        out["generated_ids"] = [int(x) for x in m.group(1).split(",") if x.strip()]
    m = re.search(r"\((\d+) imported, (\d+) fallback buffers\)", flat)
    if m:
        out["arena_imported"] = int(m.group(1))
    return out


# --------------------------------------------------------------------- baseline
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
    tot_hits = tot_misses = 0
    dec_hits = dec_misses = 0
    pre_hits = pre_misses = 0
    for (t, l), r in routes.items():
        res = r["resident"]
        for e, h in zip(r["experts"], r["hit"]):
            if bool(h) != (e in res):
                hit_mismatch += 1
            if h:
                tot_hits += 1
                if t in decode_tokens:
                    dec_hits += 1
                else:
                    pre_hits += 1
            else:
                tot_misses += 1
                if t in decode_tokens:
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
        "n_tokens": n_tok,
        "n_prefill_tokens": n_pre,
        "n_decode_tokens": n_dec,
        "layers": L,
        "experts": int(meta.get("experts", 0)),
        "topk": K,
        "route_lines": len(routes),
        "expert_decisions": sum(len(r["experts"]) for r in routes.values()),
        "slots_per_layer": meta.get("slots_per_layer"),
        "slots": meta.get("slots"),
        "slot_bytes": slot_bytes,
        "slot_mib": meta.get("slot_mib"),
        "hits": tot_hits,
        "misses": tot_misses,
        "hit_rate": tot_hits / (tot_hits + tot_misses) if tot_hits + tot_misses else 0.0,
        "decode_hits": dec_hits,
        "decode_misses": dec_misses,
        "decode_hit_rate": dec_hits / (dec_hits + dec_misses) if dec_hits + dec_misses else 0.0,
        "prefill_hits": pre_hits,
        "prefill_misses": pre_misses,
        "prefill_hit_rate": pre_hits / (pre_hits + pre_misses) if pre_hits + pre_misses else 0.0,
        "decode_misses_per_token": dec_misses / n_dec if n_dec else 0.0,
        "decode_miss_bytes_per_token": (dec_misses * slot_bytes) / n_dec if n_dec else 0.0,
        "decode_miss_mb_per_token": (dec_misses * slot_bytes) / 1048576.0 / n_dec if n_dec else 0.0,
    }
    return base, tokens, decode_tokens, layers, kinds


def per_layer_table(meta, routes, tokens, decode_tokens, layers):
    out = []
    for l in layers:
        cnt = Counter()
        dec_cnt = Counter()
        hits = 0
        uses = 0
        for t in tokens:
            r = routes[(t, l)]
            for e, h in zip(r["experts"], r["hit"]):
                cnt[e] += 1
                if h:
                    hits += 1
                uses += 1
        for t in decode_tokens:
            for e in routes[(t, l)]["experts"]:
                dec_cnt[e] += 1
        tot = sum(cnt.values()) or 1
        dt = sum(dec_cnt.values()) or 1
        top = cnt.most_common()
        out.append(
            {
                "layer": l,
                "uses": uses,
                "hits": hits,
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
            }
        )
    return out


# ------------------------------------------------------------------- predictors
class History:
    """Causal routing history; updated only after the evaluated token."""

    def __init__(self, L, ne, K):
        self.L, self.ne, self.K = L, ne, K
        self.co = [defaultdict(Counter) for _ in range(max(0, L - 1))]
        self.seen = [Counter() for _ in range(max(0, L - 1))]
        self.freq = [Counter() for _ in range(L)]
        self.freq_tot = [0] * L
        self.rep_num = [Counter() for _ in range(L)]
        self.rep_den = [Counter() for _ in range(L)]

    def add_token(self, route):
        L = self.L
        for l in range(L):
            ex = route[l]
            for e in ex:
                self.freq[l][e] += 1
            self.freq_tot[l] += len(ex)
        for l in range(L - 1):
            src, dst = route[l], route[l + 1]
            for s in src:
                self.seen[l][s] += 1
            for s in src:
                c = self.co[l][s]
                for d in dst:
                    c[d] += 1

    def add_transition(self, prev_route, route):
        for l in range(self.L):
            ps = set(prev_route[l])
            cs = set(route[l])
            for e in ps:
                self.rep_den[l][e] += 1
            for e in ps & cs:
                self.rep_num[l][e] += 1


def _xlayer_predict(h, l, srcs, ne, limit):
    active = [s for s in srcs if h.seen[l].get(s, 0) > 0]
    if not active:
        return []
    probs = []
    for e in range(ne):
        log_miss = 0.0
        any_c = False
        for s in active:
            c = h.co[l][s].get(e, 0)
            if c:
                any_c = True
                p = c / (h.seen[l][s] + 2.0)
                log_miss += math.log1p(-p)
        if any_c:
            probs.append((e, 1.0 - math.exp(log_miss)))
    probs.sort(key=lambda x: (-x[1], x[0]))
    return probs[:limit]


def _temporal_predict(h, target_l, prev_route, limit):
    if prev_route is None:
        return []
    out = []
    for e in dict.fromkeys(prev_route[target_l]):
        p = (h.rep_num[target_l][e] + 1.0) / (h.rep_den[target_l][e] + 2.0)
        out.append((e, p))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out[:limit]


def _hot_predict(h, target_l, limit):
    tot = h.freq_tot[target_l]
    if tot <= 0:
        return []
    return [(e, c / tot) for e, c in h.freq[target_l].most_common(limit)]


def _used_probs(h, target_l, limit):
    """Unfiltered candidates (<=limit each) for all predictors at target layer tl."""
    ne = h.ne
    preds = {}
    if target_l >= 1:
        srcs = h._cur_src[target_l - 1]
        preds["xlayer_top1"] = _xlayer_predict(h, target_l - 1, srcs[:1], ne, limit)
        preds["xlayer_top2"] = _xlayer_predict(h, target_l - 1, srcs[:2], ne, limit)
        preds["xlayer_all"] = _xlayer_predict(h, target_l - 1, srcs, ne, limit)
        xl = _xlayer_predict(h, target_l - 1, srcs, ne, limit)
    else:
        preds["xlayer_top1"] = []
        preds["xlayer_top2"] = []
        preds["xlayer_all"] = []
        xl = []
    tr = _temporal_predict(h, target_l, h._prev_route, limit)
    hot = _hot_predict(h, target_l, limit)
    preds["temporal"] = tr
    preds["hot"] = hot
    # combined: candidate union, raw score = max(source scores); no independence assumed
    score = {}
    for src_list in (xl, tr, hot):
        for e, p in src_list:
            if p > score.get(e, 0.0):
                score[e] = p
    preds["combined"] = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:limit]
    return preds


def build_records(meta, routes, tokens, decode_tokens):
    L = int(meta.get("layers", 0))
    ne = int(meta.get("experts", 0))
    K = int(meta.get("topk", 8))
    max_n = 8
    limit = max_n
    dec_set = set(decode_tokens)
    recs = {p: [] for p in PREDICTORS}
    h = History(L, ne, K)
    prev_route = None
    for t in tokens:
        route = [routes[(t, l)]["experts"] for l in range(L)]
        if t in dec_set:
            h._cur_src = route
            h._prev_route = prev_route
            for tl in range(L):
                target = set(routes[(t, tl)]["experts"])
                resident = routes[(t, tl)]["resident"]
                preds_all = _used_probs(h, tl, limit)
                for pname in PREDICTORS:
                    unf = preds_all[pname]
                    useful = [(e, p) for e, p in unf if e not in resident]
                    recs[pname].append(
                        {
                            "t": t,
                            "tl": tl,
                            "target": target,
                            "resident": resident,
                            "unf": unf,
                            "useful": useful,
                        }
                    )
        h.add_token(route)
        if prev_route is not None:
            h.add_transition(prev_route, route)
        prev_route = route
    return recs, max_n


# ---------------------------------------------------------------- calibration
def calibrate_loo(samples, n_bins=4, min_pool=8):
    """Leave-one-token-out quantile calibration of raw scores -> P(correct).

    samples: list of (token, key, raw_score, y). Returns (cal_map, stats) where
    cal_map[key] = p_cal; the token excluding itself defines the calibration pool.
    """
    by_tok = defaultdict(list)
    for token, key, raw, y in samples:
        by_tok[token].append((key, raw, y))
    cal_map = {}
    cal_samples = []  # (p_cal, y, raw, bin)
    for token, lst in by_tok.items():
        pool = [(raw, y) for t2, _key2, raw, y in samples if t2 != token]
        if len(pool) < min_pool:
            tot = sum(y for _, y in pool)
            p_glob = (tot + 1.0) / (len(pool) + 2.0) if pool else 0.5
            for key, raw, y in lst:
                cal_map[key] = p_glob
                cal_samples.append((p_glob, y, raw, -1))
            continue
        sorted_raw = sorted(r for r, _ in pool)
        # quantile edges from the pool; n_bins internal boundaries
        edges = []
        for b in range(1, n_bins):
            edges.append(sorted_raw[min(len(sorted_raw) - 1, (len(sorted_raw) * b) // n_bins)])
        counts = [(0, 0) for _ in range(n_bins)]  # (hits, n)
        for raw, y in pool:
            bi = bisect.bisect_right(edges, raw)
            h, n = counts[bi]
            counts[bi] = (h + y, n + 1)
        for key, raw, y in lst:
            bi = bisect.bisect_right(edges, raw)
            h, n = counts[bi]
            p_cal = (h + 1.0) / (n + 2.0)
            cal_map[key] = p_cal
            cal_samples.append((p_cal, y, raw, bi))
    n = len(cal_samples)
    if n == 0:
        return cal_map, {"n": 0, "bins": [], "brier": None}
    brier = sum((pc - y) ** 2 for pc, y, _, _ in cal_samples) / n
    bins = []
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        sub = [(pc, y) for pc, y, _, _ in cal_samples if lo <= pc < hi]
        if sub:
            bins.append(
                {
                    "lo": lo,
                    "hi": min(hi, 1.0),
                    "n": len(sub),
                    "mean_p": sum(pc for pc, _ in sub) / len(sub),
                    "emp_rate": sum(y for _, y in sub) / len(sub),
                }
            )
    return cal_map, {
        "n": n,
        "mean_raw": sum(raw for _, _, raw, _ in cal_samples) / n,
        "mean_p_cal": sum(pc for pc, _, _, _ in cal_samples) / n,
        "emp_rate": sum(y for _, y, _, _ in cal_samples) / n,
        "brier": brier,
        "bins": bins,
    }


def evaluate(recs, n_dec, top_ns, max_n, s_demand, w_wrong, cap_lo, cap_hi):
    """Build LOO calibration maps, then evaluate predictors/gates."""
    cal_maps, cal_stats = {}, {}
    for pname in PREDICTORS:
        samples = []
        for rec in recs[pname]:
            for pos, (e, raw) in enumerate(rec["useful"]):
                key = (rec["t"], rec["tl"], pos)
                samples.append((rec["t"], key, raw, 1 if e in rec["target"] else 0))
        cm, stats = calibrate_loo(samples)
        cal_maps[pname] = cm
        cal_stats[pname] = stats

    def p_cal_for(pname, rec, pos):
        return cal_maps[pname].get((rec["t"], rec["tl"], pos), 0.5)

    out = {}
    for pname in PREDICTORS:
        out[pname] = {}
        for n in top_ns:
            a = {
                "trans": 0,
                "trans_with_useful": 0,
                "target_total": 0,
                "target_miss_total": 0,
                "raw_pred": 0,
                "raw_correct": 0,
                "useful_pred": 0,
                "useful_correct": 0,
                "useful_wrong": 0,
                # raw-p gate (as-constructed, uncalibrated) for comparison
                "raw_gate_adm": 0,
                "raw_gate_real_ms": 0.0,
                # calibrated gate A
                "gateA_adm": 0,
                "gateA_correct": 0,
                "gateA_wrong": 0,
                "gateA_exp_ms": 0.0,
                "gateA_real_ms": 0.0,
                # window-capped gate B
                "gateB_lo_adm": 0,
                "gateB_lo_correct": 0,
                "gateB_lo_real_ms": 0.0,
                "gateB_hi_adm": 0,
                "gateB_hi_correct": 0,
                "gateB_hi_real_ms": 0.0,
            }
            for rec in recs[pname]:
                target = rec["target"]
                resident = rec["resident"]
                unf = rec["unf"]
                useful = rec["useful"]
                a["trans"] += 1
                a["target_total"] += len(target)
                a["target_miss_total"] += len(target - resident)
                raw_top = unf[:n]
                a["raw_pred"] += len(raw_top)
                a["raw_correct"] += sum(1 for e, _ in raw_top if e in target)
                u = useful[:n]
                if u:
                    a["trans_with_useful"] += 1
                a["useful_pred"] += len(u)
                corr = sum(1 for e, _ in u if e in target)
                a["useful_correct"] += corr
                a["useful_wrong"] += len(u) - corr
                # gate with calibrated p (candidate index in rec["useful"] is pos)
                admitted = []
                for pos, (e, raw_p) in enumerate(useful[:n]):
                    pc = p_cal_for(pname, rec, pos)
                    if pc * s_demand - (1.0 - pc) * w_wrong > 0.0:
                        admitted.append((e, raw_p, pc))
                for e, raw_p, pc in admitted:
                    ok = e in target
                    a["gateA_adm"] += 1
                    a["gateA_correct"] += 1 if ok else 0
                    a["gateA_wrong"] += 0 if ok else 1
                    a["gateA_exp_ms"] += pc * s_demand - (1.0 - pc) * w_wrong
                    a["gateA_real_ms"] += s_demand if ok else -w_wrong
                for tag, cap in (("lo", cap_lo), ("hi", cap_hi)):
                    for e, raw_p, pc in admitted[:cap]:
                        ok = e in target
                        a["gateB_%s_adm" % tag] += 1
                        a["gateB_%s_correct" % tag] += 1 if ok else 0
                        a["gateB_%s_real_ms" % tag] += s_demand if ok else -w_wrong
                # raw-p gate comparison
                for e, raw_p in u:
                    if raw_p * s_demand - (1.0 - raw_p) * w_wrong > 0.0:
                        a["raw_gate_adm"] += 1
                        a["raw_gate_real_ms"] += s_demand if e in target else -w_wrong
            d = n_dec or 1
            out[pname][str(n)] = {
                "n": n,
                "raw_pred_per_tok": a["raw_pred"] / d,
                "raw_precision": a["raw_correct"] / a["raw_pred"] if a["raw_pred"] else 0.0,
                "raw_recall": a["raw_correct"] / a["target_total"] if a["target_total"] else 0.0,
                "useful_pred_per_tok": a["useful_pred"] / d,
                "useful_precision": a["useful_correct"] / a["useful_pred"] if a["useful_pred"] else 0.0,
                "useful_recall": a["useful_correct"] / a["target_miss_total"] if a["target_miss_total"] else 0.0,
                "useful_correct_per_tok": a["useful_correct"] / d,
                "useful_wrong_per_tok": a["useful_wrong"] / d,
                "useful_pred_trans_frac": a["trans_with_useful"] / a["trans"] if a["trans"] else 0.0,
                "raw_gate_adm_per_tok": a["raw_gate_adm"] / d,
                "raw_gate_realized_ms_per_tok": a["raw_gate_real_ms"] / d,
                "gateA_adm_per_tok": a["gateA_adm"] / d,
                "gateA_precision": a["gateA_correct"] / a["gateA_adm"] if a["gateA_adm"] else 0.0,
                "gateA_correct_per_tok": a["gateA_correct"] / d,
                "gateA_wrong_per_tok": a["gateA_wrong"] / d,
                "gateA_expected_ms_per_tok": a["gateA_exp_ms"] / d,
                "gateA_realized_ms_per_tok": a["gateA_real_ms"] / d,
                "gateB_lo_adm_per_tok": a["gateB_lo_adm"] / d,
                "gateB_lo_precision": a["gateB_lo_correct"] / a["gateB_lo_adm"] if a["gateB_lo_adm"] else 0.0,
                "gateB_lo_realized_ms_per_tok": a["gateB_lo_real_ms"] / d,
                "gateB_hi_adm_per_tok": a["gateB_hi_adm"] / d,
                "gateB_hi_precision": a["gateB_hi_correct"] / a["gateB_hi_adm"] if a["gateB_hi_adm"] else 0.0,
                "gateB_hi_realized_ms_per_tok": a["gateB_hi_real_ms"] / d,
            }
    return out, cal_stats


# ------------------------------------------------------------------------- main
def run(args):
    meta, routes = load_trace(args.trace)
    base, tokens, decode_tokens, layers, kinds = trace_baseline(meta, routes)
    base["decode_kind_tokens"] = {k: sum(1 for t in decode_tokens if kinds[t] == k) for k in set(kinds.values())}
    runlog = parse_run_log(args.run_log) if args.run_log else None
    baselog = parse_run_log(args.baseline_log) if args.baseline_log else None
    lay = per_layer_table(meta, routes, tokens, decode_tokens, layers)

    slot_bytes = base["slot_bytes"]
    copy_gbs = args.copy_gbs
    t_copy = slot_bytes / (copy_gbs * 1e9) * 1000.0
    decode_ms = None
    if runlog and "decode_ms_per_step" in runlog:
        decode_ms = runlog["decode_ms_per_step"]
    elif baselog and "decode_ms_per_step" in baselog:
        decode_ms = baselog["decode_ms_per_step"]
    if decode_ms is None:
        decode_ms = DECODE_MS_FALLBACK
    copy_ms_tok = base["decode_miss_bytes_per_token"] / (copy_gbs * 1e9) * 1000.0
    noncopy_ms = max(0.0, decode_ms - copy_ms_tok)
    w_lo = noncopy_ms / base["layers"] if base["layers"] else 0.0
    w_hi = decode_ms / base["layers"] if base["layers"] else 0.0
    s_demand = args.s_demand_ms if args.s_demand_ms is not None else t_copy
    w_wrong = args.w_wrong_ms if args.w_wrong_ms is not None else t_copy
    p_star = w_wrong / (s_demand + w_wrong) if (s_demand + w_wrong) > 0 else 1.0
    cap_lo = int(w_lo // t_copy) if t_copy > 0 else 0
    cap_hi = int(w_hi // t_copy) if t_copy > 0 else 0
    top_ns = sorted(set(int(x) for x in args.top_ns.split(",") if x.strip()))
    max_n = max(top_ns)

    recs, max_n = build_records(meta, routes, tokens, decode_tokens)
    sums, calib = evaluate(recs, len(decode_tokens), top_ns, max_n, s_demand, w_wrong, cap_lo, cap_hi)

    # Gate sensitivity to hidden fraction (alpha) and contention cost (beta).
    scenarios = [
        ("full_hide_full_contention", 1.0, 1.0, "full hide, full contention (default)"),
        ("half_hide_full_contention", 0.5, 1.0, "half hidden, full contention"),
        ("full_hide_half_contention", 1.0, 0.5, "full hide, half contention"),
        ("half_hide_half_contention", 0.5, 0.5, "half hide, half contention"),
        ("full_hide_no_contention", 1.0, 0.0, "full hide, no contention"),
    ]
    sens_pairs = [("xlayer_top1", 1), ("xlayer_all", 8), ("temporal", 8), ("combined", 8)]
    gate_sens = []
    for sid, alpha, beta, label in scenarios:
        s_ms, w_ms = alpha * t_copy, beta * t_copy
        s_sums, _ = evaluate(recs, len(decode_tokens), top_ns, max_n, s_ms, w_ms, cap_lo, cap_hi)
        row = {
            "id": sid,
            "label": label,
            "s_demand_ms": s_ms,
            "w_wrong_ms": w_ms,
            "p_star": w_ms / (s_ms + w_ms) if (s_ms + w_ms) > 0 else 0.0,
            "predictors": {},
        }
        for pname, n in sens_pairs:
            r = s_sums[pname][str(n)]
            row["predictors"][pname] = {
                "n": n,
                "adm_per_tok": r["gateA_adm_per_tok"],
                "precision": r["gateA_precision"],
                "realized_ms_per_tok": r["gateA_realized_ms_per_tok"],
            }
        gate_sens.append(row)

    # Oracle upper bounds
    all_miss_per_tok = base["decode_misses_per_token"]
    oracle_ms_tok = all_miss_per_tok * s_demand
    reach_miss = 0
    for t in decode_tokens:
        for l in range(1, base["layers"]):
            reach_miss += sum(1 for h in routes[(t, l)]["hit"] if not h)
    reach_miss_per_tok = reach_miss / (len(decode_tokens) or 1)
    oracle_reach_ms_tok = reach_miss_per_tok * s_demand

    summary = {
        "trace": os.path.abspath(args.trace),
        "run_log": runlog,
        "baseline_log": baselog,
        "meta": meta,
        "baseline": base,
        "timing_model": {
            "copy_gbs": copy_gbs,
            "slot_bytes": slot_bytes,
            "t_copy_ms": t_copy,
            "decode_ms_per_tok_observed": decode_ms,
            "decode_copy_ms_per_tok_estimate": copy_ms_tok,
            "noncopy_ms_per_tok_estimate": noncopy_ms,
            "window_lo_ms_per_layer": w_lo,
            "window_hi_ms_per_layer": w_hi,
            "s_demand_ms": s_demand,
            "w_wrong_ms": w_wrong,
            "p_star": p_star,
            "cap_lo": cap_lo,
            "cap_hi": cap_hi,
            "oracle_all_miss_ms_per_tok": oracle_ms_tok,
            "oracle_reachable_miss_ms_per_tok": oracle_reach_ms_tok,
            "reachable_miss_per_tok": reach_miss_per_tok,
        },
        "per_layer": lay,
        "predictors": sums,
        "calibration": calib,
        "gate_sensitivity": gate_sens,
    }

    W = sys.stdout.write
    W("=== Trace / baseline ===\n")
    W(f"trace: {args.trace}\n")
    W(f"tokens: {base['n_tokens']} ({base['n_prefill_tokens']} prefill + {base['n_decode_tokens']} decode) x "
      f"{base['layers']} layers x top-{base['topk']}; route lines {base['route_lines']}, decisions {base['expert_decisions']}\n")
    W(f"cache: {base['slots']} slots ({base['slots_per_layer']}/layer) x {base['slot_mib']} MiB (slot_bytes={slot_bytes}); "
      f"hit {base['hit_rate']*100:.1f}% all, {base['decode_hit_rate']*100:.1f}% decode "
      f"({base['decode_misses']}/{base['decode_hits']+base['decode_misses']}), {base['prefill_hit_rate']*100:.1f}% prefill\n")
    W(f"decode baseline: {base['decode_misses_per_token']:.2f} routed-expert misses/tok, "
      f"{base['decode_miss_mb_per_token']:.1f} MiB/tok ({base['decode_miss_bytes_per_token']/1e6:.1f} MB/tok)\n")
    if runlog:
        W(f"trace-on log: decode {runlog.get('decode_ms_per_step')} ms/step, prompt {runlog.get('prefill_ms')} ms; "
          f"engine hit {runlog.get('moe_hit_rate')}% ({runlog.get('moe_hits')}/{runlog.get('moe_uses')}), "
          f"uploaded {runlog.get('moe_uploaded_mb')} MB total (avg {runlog.get('moe_avg_mb_tok')} MB/tok), "
          f"{runlog.get('moe_steps')} moe steps\n")
        copies_total = runlog.get("moe_uploaded_mb", 0) * 1e6 / slot_bytes if slot_bytes else 0
        W(f"  copies implied by uploads: {copies_total:.0f} total; trace decode misses = {base['decode_misses']} copies; "
          f"prefill grouped copies ~{copies_total - base['decode_misses']:.0f}\n")
    if baselog:
        W(f"trace-off log: decode {baselog.get('decode_ms_per_step')} ms/step, prompt {baselog.get('prefill_ms')} ms; "
          f"engine hit {baselog.get('moe_hit_rate')}% ({baselog.get('moe_hits')}/{baselog.get('moe_uses')})\n")
        if runlog and baselog.get("generated_ids") is not None and runlog.get("generated_ids") is not None:
            same = runlog["generated_ids"] == baselog["generated_ids"]
            W(f"trace on/off ids identical: {same} ({len(runlog['generated_ids'])} ids)\n")
    W("\n=== Timing / economic model ===\n")
    W(f"t_copy = {slot_bytes} B / {copy_gbs} GB/s = {t_copy:.3f} ms per expert slot\n")
    W(f"observed decode {decode_ms:.2f} ms/tok; trace decode copy service {copy_ms_tok:.2f} ms/tok; "
      f"non-copy {noncopy_ms:.2f} ms/tok -> window W_lo={w_lo:.3f} ms/layer, W_hi={w_hi:.3f} ms/layer "
      f"(caps lo={cap_lo}, hi={cap_hi} copies/layer)\n")
    W(f"s_demand={s_demand:.3f} ms (hidden copy), w_wrong={w_wrong:.3f} ms (wasted link service) -> break-even p*={p_star:.3f}\n")
    W(f"oracle (all decoded miss copies hidden): {oracle_ms_tok:.2f} ms/tok; reachable target layers L>=1: "
      f"{reach_miss_per_tok:.2f} misses/tok -> {oracle_reach_ms_tok:.2f} ms/tok\n")

    W("\n=== Per-layer expert frequency (all 48 layers) ===\n")
    def mean(key):
        return sum(r[key] for r in lay) / len(lay)
    W(f"distinct experts/layer: {mean('distinct_experts'):.1f} (decode {mean('decode_distinct_experts'):.1f}); "
      f"top-1 share {mean('top1_share')*100:.1f}%, top-8 {mean('top8_share')*100:.1f}%, "
      f"top-16 {mean('top16_share')*100:.1f}%, top-32 {mean('top32_share')*100:.1f}%\n")
    W("layer  distinct  top1%  top8%  top16%  top32%  miss%  top-8 experts\n")
    ex_layers = [0, base["layers"] // 4, base["layers"] // 2, (3 * base["layers"]) // 4, base["layers"] - 1]
    for r in lay:
        if r["layer"] in ex_layers:
            W(f"{r['layer']:>4}  {r['distinct_experts']:>7}  {r['top1_share']*100:>5.1f}  {r['top8_share']*100:>5.1f}  "
              f"{r['top16_share']*100:>5.1f}  {r['top32_share']*100:>5.1f}  {r['miss_rate']*100:>5.1f}  {r['top_experts']}\n")

    W("\n=== Predictor quality (decode tokens, all 48 target layers; useful = non-resident candidates) ===\n")
    W("predictor      N  rawP%  rawR%  usefP%  usefR%  pred/tok  correct/tok  wrong/tok  useful%trans\n")
    for pname in PREDICTORS:
        for n in top_ns:
            r = sums[pname][str(n)]
            W(f"{pname:<13} {n:>2}  {r['raw_precision']*100:>5.1f}  {r['raw_recall']*100:>5.1f}  "
              f"{r['useful_precision']*100:>5.1f}  {r['useful_recall']*100:>5.1f}  "
              f"{r['useful_pred_per_tok']:>7.2f}  {r['useful_correct_per_tok']:>10.2f}  {r['useful_wrong_per_tok']:>8.2f}  "
              f"{r['useful_pred_trans_frac']*100:>8.1f}%\n")
        W("\n")

    W("=== Gate A (calibrated p: p*s - (1-p)*w > 0, p* = %.3f) ===\n" % p_star)
    W("predictor      N  adm/tok  prec%  correct/tok  wrong/tok  exp ms/tok  realized ms/tok  % decode  rawP-gate ms/tok\n")
    for pname in PREDICTORS:
        for n in top_ns:
            r = sums[pname][str(n)]
            W(f"{pname:<13} {n:>2}  {r['gateA_adm_per_tok']:>7.2f}  {r['gateA_precision']*100:>5.1f}  "
              f"{r['gateA_correct_per_tok']:>10.2f}  {r['gateA_wrong_per_tok']:>8.2f}  "
              f"{r['gateA_expected_ms_per_tok']:>9.3f}  {r['gateA_realized_ms_per_tok']:>15.3f}  "
              f"{r['gateA_realized_ms_per_tok']/decode_ms*100:>8.2f}%  {r['raw_gate_realized_ms_per_tok']:>10.3f}\n")
        W("\n")

    W("=== Gate B (Gate A + per-layer overlap-window cap; lo=%d, hi=%d copies/layer) ===\n" %
      (cap_lo, cap_hi))
    W("predictor      N   W   adm/tok  prec%  realized ms/tok  % decode\n")
    for pname in PREDICTORS:
        for n in top_ns:
            r = sums[pname][str(n)]
            for tag in ("lo", "hi"):
                W(f"{pname:<13} {n:>2}  {tag:<2}  {r['gateB_'+tag+'_adm_per_tok']:>7.2f}  "
                  f"{r['gateB_'+tag+'_precision']*100:>5.1f}  {r['gateB_'+tag+'_realized_ms_per_tok']:>15.3f}  "
                  f"{r['gateB_'+tag+'_realized_ms_per_tok']/decode_ms*100:>8.2f}%\n")
        W("\n")

    W("=== Calibration (LOO over decode tokens; useful candidates, top-%d) ===\n" % max_n)
    for pname in PREDICTORS:
        c = calib[pname]
        if not c["n"]:
            W(f"{pname}: no useful candidates\n")
            continue
        W(f"{pname}: n={c['n']} mean_raw={c['mean_raw']:.3f} mean_p_cal={c['mean_p_cal']:.3f} "
          f"empirical={c['emp_rate']:.3f} brier_cal={c['brier']:.4f}\n")
        for b in c["bins"]:
            W(f"   p_cal in [{b['lo']:.2f},{b['hi']:.2f}): n={b['n']:>4} mean_p={b['mean_p']:.3f} empirical={b['emp_rate']:.3f}\n")

    W("\n=== Gate break-even sensitivity (p* = w/(s+w), t_copy = %.3f ms) ===\n" % t_copy)
    W("scenario                     s/t  w/t   p*   " +
      "  ".join(f"{p}/N{n}: adm/tok prec% ms/tok" for p, n in sens_pairs) + "\n")
    for row in gate_sens:
        cells = []
        for p, n in sens_pairs:
            r = row["predictors"][p]
            cells.append(f"{r['adm_per_tok']:.2f}/{r['precision']*100:.0f}%/{r['realized_ms_per_tok']:+.3f}")
        W(f"{row['id']:<28} {row['s_demand_ms']/t_copy:.1f}  {row['w_wrong_ms']/t_copy:.1f}  {row['p_star']:.3f}  "
          + "  ".join(cells) + "\n")

    if args.json_out:
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        W(f"\nJSON summary -> {args.json_out}\n")
    return summary


def self_test():
    """Synthetic tiny trace: parser, invariant check, predictors, gate arithmetic."""
    import tempfile

    L, ne, K = 4, 8, 2
    meta = {"v": 1, "type": "meta", "arch": "test", "layers": L, "experts": ne, "topk": K,
            "slots_per_layer": 3, "slots": 12, "slot_bytes": 1000, "slot_mib": 0.001, "chunk": 4,
            "expert_cache_mib": 1}
    lines = [json.dumps(meta)]
    seq = [
        ("prefill", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("prefill", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("prefill", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("prefill", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("decode", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("decode", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("decode", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("decode", [0, 1], [2, 3], [0, 4], [0, 1]),
        ("decode", [0, 1], [2, 3], [0, 4], [0, 1]),
    ]
    resident = [[0, 1, 2], [2, 3, 4], [0, 4, 5], [0, 1, 2]]
    for t, (kind, *per_layer) in enumerate(seq):
        for l in range(L):
            ex = per_layer[l]
            rr = resident[(t + l) % L] if kind == "decode" else resident[l]
            hit = [1 if e in rr else 0 for e in ex]
            res = sorted(set(rr) | set(e for e, h in zip(ex, hit) if h))
            lines.append(json.dumps({"v": 1, "kind": kind, "token": t, "layer": l, "experts": ex,
                                     "hit": hit, "resident": res}))
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        path = f.name
    try:
        meta2, routes = load_trace(path)
        base, tokens, dec, layers, kinds = trace_baseline(meta2, routes)
        assert meta2["layers"] == L and len(tokens) == 9 and len(dec) == 5
        assert base["route_lines"] == 9 * L
        lay = per_layer_table(meta2, routes, tokens, dec, layers)
        assert len(lay) == L
        recs, max_n = build_records(meta2, routes, tokens, dec)
        sums, cal = evaluate(recs, len(dec), [1], max_n, 1.0, 1.0, 0, 1)
        r = sums["xlayer_all"]["1"]
        assert r["raw_pred_per_tok"] > 0 and r["useful_pred_per_tok"] > 0
        assert cal["xlayer_all"]["n"] > 0
        # deterministic repeated pattern => xlayer correct on useful candidates
        assert r["useful_precision"] > 0.0, r
        print("self-test OK:", json.dumps({"useful_precision": round(r["useful_precision"], 3),
                                           "raw_precision": round(r["raw_precision"], 3),
                                           "gateA_real_ms_per_tok": round(r["gateA_realized_ms_per_tok"], 3),
                                           "cal_n": cal["xlayer_all"]["n"]}))
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=DEFAULT_TRACE)
    ap.add_argument("--run-log", default=None, help="stderr of the trace-on `inferdna2 run`")
    ap.add_argument("--baseline-log", default=None, help="stderr of the trace-off control run")
    ap.add_argument("--json-out", default=DEFAULT_JSON)
    ap.add_argument("--copy-gbs", type=float, default=COPY_GBS_DEFAULT)
    ap.add_argument("--top-ns", default="1,2,4,8")
    ap.add_argument("--s-demand-ms", type=float, default=None,
                    help="critical-path ms saved per correctly prefetched expert (default = t_copy)")
    ap.add_argument("--w-wrong-ms", type=float, default=None,
                    help="expected link-service ms wasted per wrong prefetch (default = t_copy)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not os.path.exists(args.trace):
        raise SystemExit(f"trace not found: {args.trace}")
    run(args)


if __name__ == "__main__":
    main()
