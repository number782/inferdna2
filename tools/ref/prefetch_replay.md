# Magnitude-style prefetch: offline route replay on Qwen3-30B MoE (P7 follow-up)

**Round 126, 2026-12-24.** Scope: env-gated route trace in `MoeEngine` (`crates/inferdna2-engine/src/moe.rs`), one short Qwen3-30B trace + trace-off control, offline predictor/economic-gate replay (`tools/ref/prefetch_replay.py`), and this report. No prefetch was wired; tracing is off by default and changes no routes/math. No commits. Trace/log artifacts are under ignored `tools/ref/scan_work/`.

**Verdict: TUNE / do not wire next-layer prefetch now.** Under the default Magnitude gate (`s_demand = w_wrong = one expert copy`, break-even `p* = 0.50`) the trace shows **no material positive saving**: the best calibrated predictor (cross-layer co-activation over all 8 source experts, top-8 non-resident candidates) has 41% useful precision; the calibrated gate's model expectation is only **+0.02 ms/tok** and the realized result is **−0.15 ms/tok**, and only a 9-candidate temporal artifact at the prompt→decode boundary is 67% precise but worth ≤0.05 ms/tok. Even with half the wrong-copy contention it is only **+0.20 ms/tok (0.55% of a 36.6 ms step)**, and with zero contention **+0.65 ms/tok (1.8%)** — while the oracle upper bound is **11.2 ms/tok** (all reachable miss copies hidden). The bottleneck is predictor precision/coverage for *non-resident* experts, not the gate. Re-run on a longer/multi-prompt trace before spending the 1–2 wk integration; meanwhile hot-set/protect/cache tuning is a cheaper lever.

**Round-127 update (reduced-cache longer traces; see §11): TUNE still.** Three 160-decode-token traces at 52/51 slots per layer (reduced from 64 under VRAM pressure) replayed with the verified r126 script give a **positive but sub-threshold** signal: xlayer_all/N8 admits 1.7–3.3/tok at 56–63% calibrated precision, realized **+0.09–0.18 ms/tok (0.2–0.4%)** under full contention and +0.23–0.40 ms/tok at half contention; correct misses/tok 1.1–1.9 (<2) and realized gain <+0.5 ms/tok go/no-go threshold. Longer steady-state decode + smaller cache flipped the r126 sign (−0.15 ms/tok) but production 64-slot traces and held-out evaluation are still needed before wiring.

**Round-129 update (production 64-slot trace still blocked by VRAM; 5-prompt reduced-cache traces + held-out calibration; see §12): TUNE / do not wire — the r127 positive signal does not survive held-out calibration.** Two production-cache attempts (`--expert-cache-mib 5600`) failed allocation at 65/64/63 slots/layer (WDDM budget 5.4–6.0 GiB vs the 6.32 GiB r126 needed for 64 slots), so replay uses five 160-decode reduced-cache traces (52/51 slots/layer: r127 p1–p3 + new r129 p4b/p5b). With calibration fitted on train tokens only, `xlayer_all/N8` (r126-compatible R policy) admits 5.43/tok at held-out calibrated precision **41.7%**, 2.27 correct misses/tok, and realizes **−0.245 ms/tok** on within-trace held-out tokens (p1 +0.11, p2 −0.94, p3 −0.21, p4b −0.07, p5b −0.12); leave-one-prompt-out admits **0/tok** because cross-prompt useful precision is only 16.3%. The r127 +0.09–0.18 ms/tok came from leave-one-token-out calibration (r126's −0.15 was also LOO): first-half xlayer_all R precision is 43–61% but second-half is 24–41% (p2 56.7→27.6%, p3 49.3→24.5%), so the early-token calibration over-admits late tokens. Token/bigram predictors are the only honest held-out signal (within pooled token R +0.19 ms/tok at 55.1% precision / 3.71 correct/tok; bigram R +0.14 at 53.4%; one trace p4b bigram +0.504 at 76.8%), but pooled realized is below +0.5 ms/tok, LOPO admits 0, and the 1× eviction-cost sensitivity leaves F-policy token/bigram negative (token −0.18, bigram −0.21 ms/tok) with R-policy top buckets at ≤+0.06 ms/tok and xlayer_all ≈−0.06. No predictor meets the go/no-go (held-out calibrated precision ≥0.55, ≥2 correct misses/tok, realized ≥+0.5 ms/tok incl. eviction); **TUNE / do not wire** stands. Token/bigram + online calibration is the only lead worth revisiting; the cheaper hot-set/cache tuning remains first.

## 1. Trace instrumentation (`moe.rs`)

- Env var **`INF_MOE_ROUTE_TRACE=<path>`** (unset/empty = no file, no extra work beyond an `Option` check; default behavior unchanged). Opened in `MoeEngine::new`; a header line records engine geometry (`layers`, `experts`, `topk`, `slots_per_layer`, `slots`, `slot_bytes`, `chunk`, `expert_cache_mib`).
- One JSONL line per **(token, layer)** in the Qwen3 paths (`decode_token_inner`, `prefill_grouped_chunk`, `prefill_grouped_chunk_overlap`; token-by-token short prompts go through `decode_token_inner` and are labelled `prefill` via `in_prefill`):
  ```json
  {"v":1,"kind":"prefill"|"decode","token":<abs pos>,"layer":L,
   "experts":[e0..e7],"hit":[0|1,...],"resident":[resident expert ids at layer start]}
  ```
  `hit` is derived from the per-layer `layer_owner` slot map before that layer's plan mutates it; `resident` is the full resident set at layer start, so replay can distinguish resident from remote candidates for experts that were **not** used (hit flags alone only cover used experts). A wrong trace can never break inference (I/O errors ignored; `flush_trace` after each top-level `prefill`/`decode_token`).
- Trace-writing overhead: 2,497 lines / 798 KB for 52 tokens × 48 layers. Trace-off vs trace-on control (same prompt/flags, sequential runs under `gpu_lock.py`): **identical 24 generated ids**, identical text, identical engine hit count `17273/19968` and upload `2778.1 MB`; decode 36.6 ms/step (on) vs 38.5 ms/step (off) — tracing cost is below the ~5% run-to-run noise.

## 2. Trace run and baseline

- Model `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (qwen3moe, 48 layers, 128 experts, top-8, moe_ffn 768), `--raw --ctx 256 --max-new 24 --temp 0 --token-ids`, prompt 29 tokens: *"The sky looks blue at noon because air scatters short wavelengths of sunlight much more strongly than long ones. List three simple experiments that show this."* Run under `python tools\ref\scan_work\gpu_lock.py 900 -- .\target\release\inferdna2.exe ...`; artifacts `scan_work/qwen30_prefetch_trace.jsonl`, `qwen30_trace_on.{out,log}`, `qwen30_trace_off.{out,log}`, `qwen30_prefetch_replay.json`.
- `max-new 24` yields **23 decode steps** (the first generated token comes from the prompt prefill), so the trace has **52 tokens = 29 prefill + 23 decode**, 2,496 route lines, 19,968 expert decisions.
- Cache: default `expert_cache_mib 5632`; allocation at 65 slots/layer failed once and fell back to **3,072 slots = 64/layer**, slot = **1.793 MiB (1,880,064 B)**, resident 845 MiB, KV q8 13 MiB. Profile auto-loaded (`[profile] loaded ...; preloaded 5400 MiB of hot experts into slots`, ≈3,012 slots ≈ 62.8/layer — nearly the whole cache is hot-preloaded) and greedy 24-gen matched the trace-off control.
- Trace-on: prefill 659.5 ms (44.0 tok/s), 24 tokens in 841.8 ms (27.3 tok/s), **decode 36.6 ms/step**; engine `[moe] hit 86.5% (17273/19968), uploaded 2778.1 MB (avg 53.4 MB/tok), 28.8 ms/tok (gpu 28.2 + host 0.6) over 52 tok`.
- Trace consistency: trace decode misses **974** (×1.880 MB = 1,831 MB) + grouped-prefill copies implied by uploads (1,478 total copies − 974 = **504**) = 2,778 MB, matching engine `uploaded 2778.1 MB`. Trace hit counts match engine `hits/misses` exactly.

| bucket | uses | hits | miss rate | misses/tok | miss bytes/tok |
|---|---:|---:|---:|---:|---:|
| all (52 tok) | 19,968 | 17,273 | 13.50% | 51.83 (over 52 tok) | — |
| prefill (29 tok) | 11,136 | 9,415 | 15.45% | — | grouped (504 copies) |
| **decode (23 tok)** | 8,832 | 7,858 | **11.03%** | **42.35** | **79.6 MB = 75.9 MiB** |

## 3. Predictors and useful-candidate quality

Evaluation is on the 23 decode tokens × all 48 target layers (23×48 = 1,104 transitions; layer 0 is unreachable for `xlayer_*`). History is **causal/online** (prompt routes are known before decode; a token never trains on itself). "Useful" candidates are non-resident at the target layer (resident set is known at prediction time because slot partitions are per layer); a useful candidate is correct iff that expert is actually routed (a miss). Raw rows also show the unfiltered prediction (including already-resident experts).

| predictor | N | rawP | rawR | **useful P** | **useful R** (of 42.35 misses/tok) | pred/tok | correct/tok | wrong/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xlayer_top1 | 1 | 74.4% | 8.8% | 26.9% | 4.0% | 6.30 | 1.70 | 4.61 |
| xlayer_top1 | 2 | 69.6% | 16.4% | 26.6% | 4.8% | 7.70 | 2.04 | 5.65 |
| xlayer_top1 | 4 | 58.9% | 27.8% | 25.5% | 4.9% | 8.17 | 2.09 | 6.09 |
| xlayer_top1 | 8 | 45.4% | 42.8% | 25.5% | 4.9% | 8.17 | 2.09 | 6.09 |
| xlayer_top2 | 1 | 76.9% | 9.4% | 35.0% | 4.9% | 5.96 | 2.09 | 3.87 |
| xlayer_top2 | 2 | 73.5% | 17.9% | 36.5% | 6.0% | 6.91 | 2.52 | 4.39 |
| xlayer_top2 | 4 | 63.0% | 30.8% | 36.2% | 6.1% | 7.09 | 2.57 | 4.52 |
| xlayer_top2 | 8 | 48.7% | 47.5% | 36.2% | 6.1% | 7.09 | 2.57 | 4.52 |
| xlayer_all | 1 | 78.3% | 9.6% | 39.1% | 4.6% | 5.00 | 1.96 | 3.04 |
| xlayer_all | 2 | 74.0% | 18.1% | 40.5% | 5.4% | 5.70 | 2.30 | 3.39 |
| xlayer_all | 4 | 65.3% | 32.0% | 41.0% | 5.6% | 5.83 | 2.39 | 3.43 |
| xlayer_all | 8 | 51.4% | 50.4% | **41.0%** | **5.6%** | 5.83 | 2.39 | 3.43 |
| temporal | 1..8 | 70.4→38.7% | 8.8→38.7% | **66.7%** | 0.6% | 0.39 | 0.26 | 0.13 |
| hot | 1 | 58.0% | 7.2% | 17.2% | 1.7% | 4.30 | 0.74 | 3.57 |
| hot | 8 | 32.4% | 32.4% | 15.5% | 1.7% | 4.78 | 0.74 | 4.04 |
| combined | 1 | 77.4% | 9.7% | 39.5% | 4.6% | 4.96 | 1.96 | 3.00 |
| combined | 8 | 50.7% | 50.7% | **41.2%** | **5.5%** | 5.70 | 2.35 | 3.35 |

Definitions: `xlayer_*` = cross-layer co-activation `P(e_{L+1}|e_L) = c/(seen+2)`, sources = layer-L top-1/top-2/all-8 experts, noisy-OR across rows. `temporal` = previous token's routed experts at the same target layer, `p=(repeat+1)/(seen+2)`. `hot` = causal per-layer frequency top-N, `p=freq/total`. `combined` = candidate union, score = max(source scores) (conservative; no independence assumed).

What the table says:

- **Cross-layer co-activation has good raw hit rate (51% at top-8) but almost all of it is already resident.** 96% of its correct predictions are hits already in cache; after removing residents, only 5.83 candidate predictions/token remain, 2.39/tok are real misses (5.6% of the 42.35 misses/tok), and 3.43/tok are wasted. `rawP` dropping from 78% (N=1) to 51% (N=8) while useful precision *rises* from 39% to 41% shows the high-confidence tail is mostly hot experts that are already cached.
- **Temporal repeat adds essentially nothing on top of the resident cache**: only 0.39 useful candidates/token (9 total), and **all 9 occur on token 29, the first decode token** (previous token = last prompt token, whose experts are not all resident after grouped prefill). It is 6/9 correct there. For tokens 30–51 the previous token's 8 experts at each layer are resident, by construction of the decode cache — temporal locality is already captured by the baseline cache.
- **Hot frequency is not a prefetch predictor**: the profile/heavy preload already keeps hot experts resident; the few non-resident hot experts are rarely demanded (15.5% useful precision).
- `combined` ≈ `xlayer_all` (temporal/hot add little after resident filtering).

## 4. Probability calibration

Raw noisy-OR scores are badly overconfident: `xlayer_all` mean raw 0.879 vs empirical 0.410. Replay therefore fits a 4-quantile empirical calibration **leave-one-token-out** over the 23 decode tokens (`p_cal=(hits+1)/(n+2)`; the gated token is excluded from the pool). An online system would learn this mapping from prompt/early-decode outcomes (Magnitude's "measured calibration"); LOO is an offline estimate and the sample is small.

| predictor | useful candidates | mean raw | mean p_cal | empirical | Brier (p_cal) |
|---|---:|---:|---:|---:|---:|
| xlayer_top1 | 188 | 0.326 | 0.268 | 0.255 | 0.192 |
| xlayer_top2 | 163 | 0.474 | 0.371 | 0.362 | 0.246 |
| xlayer_all | 134 | **0.879** | 0.420 | 0.410 | 0.249 |
| temporal | 9 | 0.500 | 0.500 | 0.667 | 0.250 |
| hot | 110 | 0.036 | 0.179 | 0.155 | 0.136 |
| combined | 131 | 0.881 | 0.429 | 0.412 | 0.251 |

Calibration fixed the mean but not the ordering for the gate: `xlayer_all`'s highest-p_cal bin `[0.50,0.75)` has mean p_cal 0.520 but empirical **0.289** (38 candidates), while `[0.25,0.50)` has empirical 0.447 — the raw-score tail is *anti*-correlated with useful hit rate here. Brier ≈ 0.25 ≈ the no-skill 0.5 baseline for the strongest cross-layer predictor. That is why the calibrated gate still admits a small set of candidates that then lose money.

## 5. Economic gate

Model: `saving = p*s_demand − (1−p)*w_wrong`; default `s_demand = w_wrong = t_copy` (bandwidth-bound, no idle PCIe slack — a wrong read steals the same link service as a right read), break-even **`p* = 0.50`**. `t_copy = 1,880,064 B / 6.9 GB/s = 0.2725 ms` (6.9 GB/s is the measured Qwen3-30B miss-copy figure from `docs/STATUS.md`; not re-measured this round). Observed decode 36.6 ms/tok; trace decode copy service 42.35 × 0.2725 = **11.54 ms/tok**; non-copy 25.06 ms/tok ⇒ per-layer window `W_lo = 0.522 ms` (cap 1 copy/layer), `W_hi = 0.763 ms` (cap 2). **Oracle** (perfect next-layer prediction, all reachable L≥1 misses hidden): 41.04 misses/tok × 0.2725 = **11.18 ms/tok** (all-layer 11.54 ms/tok); that is the headroom a real predictor would chase.

**Gate A (calibrated p > 0.50, no window cap):**

| predictor | N | admitted/tok | precision | expected ms/tok | realized ms/tok | % of 36.6 ms | raw-p gate (for comparison) |
|---|---:|---:|---:|---:|---:|---:|---:|
| xlayer_top1 | 1..8 | 0.00 | — | 0.000 | **0.000** | 0% | +0.012 ms/tok |
| xlayer_top2 | 1..8 | 0.00 | — | 0.000 | **0.000** | 0% | −0.142 … −0.154 |
| xlayer_all | 1 | 0.91 | 23.8% | +0.016 | **−0.130** | −0.36% | −0.284 |
| xlayer_all | 2..8 | 1.09 | 24.0% | +0.018 | **−0.154** | −0.42% | −0.284 … −0.272 |
| temporal | 1..8 | 0.00 | — | 0.000 | 0.000 | 0% | 0.000 |
| hot | 1..8 | 0.00 | — | 0.000 | 0.000 | 0% | 0.000 |
| combined | 1 | 0.96 | 27.3% | +0.022 | **−0.118** | −0.32% | −0.272 |
| combined | 2..8 | 1.13 | 26.9% | +0.026 | **−0.142** | −0.39% | −0.272 … −0.261 |

Gate B (cap 1 or 2 admitted copies per layer transition) does not rescue it: `xlayer_all` N=8 → 1.00/1.09 admitted/tok at 26.1%/24.0%, **−0.130/−0.154 ms/tok**; `combined` N=8 → 1.04/1.13 at 29.2%/26.9%, **−0.118/−0.142 ms/tok**; every other predictor admits 0. Note the **uncalibrated raw-p gate** would have lost ~0.27–0.28 ms/tok on `xlayer_all`/`combined` (0.88 claimed confidence vs 0.41 realized) — empirical calibration is mandatory for any wiring.

Why is `xlayer_top1` not admitted despite raw-p gate +0.012? LOO calibration puts its high-confidence candidates in bins whose empirical hit rate is ≤0.5 (the only `p_cal≥0.5` bin has 8 candidates, 0 correct), so p_cal ≤ 0.5 ⇒ no admission. With one token of evidence, the gate correctly refuses.

**Gate sensitivity** (same calibrated gate, varying hidden fraction α and wrong-copy contention β; realized ms/tok; `adm/tok`, precision):

| scenario | s/t | w/t | p* | xlayer_top1/N1 | xlayer_all/N8 | temporal/N8 | combined/N8 |
|---|---:|---:|---:|---|---|---|---|
| full hide, full contention (default) | 1.0 | 1.0 | 0.500 | 0.00 / — / +0.000 | 1.09 / 24% / **−0.154** | 0.00 / — / 0.000 | 1.13 / 27% / **−0.142** |
| half hide, full contention | 0.5 | 1.0 | 0.667 | 0 / — / 0.000 | 0 / — / 0.000 | 0 / — / 0.000 | 0 / — / 0.000 |
| full hide, half contention | 1.0 | 0.5 | 0.333 | 1.57 / 42% / +0.053 | 4.65 / 44% / **+0.201** | 0.39 / 67% / +0.053 | 4.61 / 44% / **+0.207** |
| half hide, half contention | 0.5 | 0.5 | 0.500 | 0 / — / 0.000 | 1.09 / 24% / −0.077 | 0 / — / 0.000 | 1.13 / 27% / −0.071 |
| full hide, no contention | 1.0 | 0.0 | 0.000 | 6.30 / 27% / +0.462 | 5.83 / 41% / **+0.652** | 0.39 / 67% / +0.071 | 5.70 / 41% / **+0.640** |

- With *no* contention (`w=0`), everything is admitted and the best is still only **+0.65 ms/tok (1.8%)**. With half contention, **+0.20 ms/tok (0.55%)**. Only if wrong copies are essentially free does prefetch pay, and then barely.
- Temporal's 67% precision is real but is a **single-token** (prompt→decode boundary) effect; even if admitted it is +0.05 ms/tok. It cannot be distinguished from noise with 9 candidates (LOO pool for token 29 is empty ⇒ p_cal=0.5).

## 6. Per-layer expert frequency (all 52 tokens; full table in `qwen30_prefetch_replay.json`)

- Distinct experts used per layer: 54–85 (mean **73.4**; decode-only mean 53.6) of 128; cache has 64 slots/layer.
- Mean share of uses captured by top-K experts per layer: top-1 **8.5%**, top-8 **38.9%** (range 24.0–50.7%), top-16 **57.3%**, top-32 **79.4%**.
- Per-layer trace miss rate ranges **3.1%–21.9%** (mean 13.5%).

| layer | distinct | top-1% | top-8% | top-16% | top-32% | miss% | top-8 experts |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 83 | 6.2 | 30.3 | 48.3 | 71.2 | 16.8 | 28, 87, 51, 34, 120, 62, 21, 124 |
| 12 | 83 | 8.4 | 40.4 | 57.2 | 77.6 | 13.5 | 40, 110, 113, 101, 53, 115, 65, 56 |
| 24 | 70 | 8.7 | 40.9 | 60.3 | 82.2 | 7.0 | 40, 110, 113, 38, 103, 101, 49, 74 |
| 36 | 77 | 9.1 | 43.5 | 60.1 | 80.0 | 13.7 | 40, 110, 73, 113, 103, 101, 65, 49 |
| 47 | 79 | 4.6 | 29.3 | 49.0 | 74.8 | 9.4 | 71, 78, 54, 110, 127, 27, 63, 114 |

Notice the same hot experts (40, 110, 113, 101, 103, …) recur across the middle layers — consistent with the profile hot set and with `hot`/`temporal` predictions being already resident. The residual 42.35 misses/tok are the long tail + route deviations from the hot set.

## 7. What a real prefetch implementation would need

1. **Transfer overlap / issue point**: issue copies on the transfer queue when layer L routes are read back (while layer L FFN / layer L+1 pre-attention run). This trace has per-layer `W_lo≈0.52 ms` / `W_hi≈0.76 ms` of non-copy time; 1–2 slot copies (0.27 ms each) fit per layer only if the copy is issued early and demand copies keep priority. Current decode overlap (`dec_ov`) already splits demand copies into halves on timeline semaphores; prefetch must be a third class in that schedule (or share an idle slot in the two-half ping-pong), with a per-layer byte cap (Gate B's cap 1–2) and no unbounded queueing.
2. **Slot reservation & eviction**: a prefetched expert needs a destination slot in the target layer's 64-slot partition that is (a) not resident/needed, (b) not protected-hot (currently `INF_MOE_PROTECT` default `slots/8 = 8`/layer; profile preloads ~63/layer), and (c) not carrying an expert that will be wanted at that layer before the prefetched one. Prefetching into the LRU tail risks evicting a hot hit and losing more than it saves; Magnitude charges replacement risk `(1−p_eff)` on carryover. A small reserved pool (e.g., 2–4 slots/layer) or "only evict cold, never protected" policy is needed; carryover/eviction cost must enter `w_wrong` (our default `w_wrong=t_copy` does **not** include eviction loss, so real economics are worse than the table).
3. **Cache-state feedback**: replay assumes the baseline trace's resident sets; real prefetch changes evictions and therefore future hits. Wrong prefetches can evict hot experts and turn hits into misses (the trace's `hot`/`temporal` results already show how much of the hit rate depends on keeping hot experts resident). Simulating cache feedback with the slot map is the next offline step before wiring.
4. **Host round-trip / bookkeeping**: route readback + top-k is already on the host; the interest ledger (per (layer, expert), source, p, issued/used/wasted/cancelled), probability calibration table, slot lookup and transfer-queue submit add host time (currently host_ms 0.6 ms/tok total). Not modelled here; must be measured, and trace/logging must stay opt-in.
5. **Correctness/dedup**: if the prefetched expert is also a demand miss or already resident, dedup/cancel; the demand path must not race the prefetch copy into the same slot; keep the existing fence/timeline protocol and verify ids/logits parity (`ln` / greedy ids).
6. **Telemetry & gate**: log issued/used/wasted/fell/cancelled by source, calibrated p vs realized hit, bytes in flight, and transfer-queue idle/stall time; gate each read on measured `p` and measured free slack (`saving = p·s_demand − w_net`), never on raw noisy-OR scores. Measure `s_demand`/`w_wrong` from layer timestamps and transfer-queue occupancy instead of assuming 6.9 GB/s.

## 8. Limitations and threats to validity

- **One short trace, one prompt, 23 decode steps.** Small sample: xlayer_all has only 134 useful candidates; temporal 9; LOO calibration has ~8–130 pool candidates per fold and is noisy (the high-p_cal bin is inverted). Numbers are directional, not production estimates.
- The profile hot set (5,400 MiB ≈ 63/64 slots/layer) is auto-loaded; a different profile/cache size/prompt mix (long chat, code, multilingual) changes the miss structure substantially. Cache 64/layer here, not the 90 slots of the Qwen4 engine.
- `t_copy` uses 6.9 GB/s from earlier docs, not re-measured; the 36.6 ms/step baseline is a single 23-step decode with run-to-run noise (trace-off 38.5 ms). `s_demand`/`w_wrong` are modelled as equal; eviction loss and host overhead are not included, so the real gate is stricter than shown.
- Replay uses the baseline trace's `resident` sets for filtering; it does not simulate how prefetch loads would evict other experts or convert later hits/misses. Prefill-side prefetch is not modelled (grouped prefill has a different slot plan); layer 0 is unreachable by cross-layer predictors (~1.3 misses/tok, 3.1% of misses).
- No prefetch code was wired; nothing measured end-to-end. Trace instrumentation is Qwen3 paths only; ERNIE/CPU-share paths are untraced. `verify_drafts` reuses `prefill_grouped_chunk`, so speculative verification rows would be labelled `prefill` and may reuse token positions (not exercised here; spec off).

## 9. Recommendation and next steps

**Do not wire next-layer prefetch now (TUNE).** On the current evidence the default economic gate loses money, and even generous contention assumptions cap the gain at ≤1.8% of decode time while the integration is 1–2 wk plus PCIe/eviction risk on an 8 GiB card. The oracle (11.2 ms/tok, 30.5%) means the idea is not dead — the predictor must get much better *for non-resident experts* first.

1. **Cheap lever first (0.5–1 d): hot-set/preload/eviction tuning.** 42.35 misses/tok at 64 slots/layer despite ~63 hot-preloaded slots; try protecting more/fewer hot experts, smaller preload + adaptive hot promotion on residual misses, and cache-budget A/B. Shaving 5 misses/tok = 1.36 ms/tok (3.7%) without any new transfer-queue logic.
2. **Better trace + predictors (1–2 d, offline).** Run 4–8 diverse prompts × 256–512 decode tokens (64-gen runs × several prompts; still short GPU runs); extend the trace with the fed `token` id per line and optional per-layer timestamps/transfer-queue idle markers. Add Magnitude's missing predictors: token-conditioned `P(e|token, layer)` and bigram/span history (`TokenRoutes`), plus a direct `P(miss)` model; calibrate the combination on held-out tokens/prompts.
3. **Go/no-go before wiring:** on a held-out prompt, calibrated useful precision ≥0.55 at ≥2 correct misses/tok and realized ≥+0.5 ms/tok under the default gate (with eviction cost included), verified by a cache-feedback replay. If met, wire transfer-queue prefetch with a reserved pool, demand priority, pinned-hot protection, telemetry, and an env flag off by default; A/B on 64-gen decode and check ids/logits parity.

## 10. Reproduction

```powershell
# 1. trace-on run (GPU lock; updated gpu_lock.py; wait 900)
$env:INF_MOE_ROUTE_TRACE='tools\ref\scan_work\qwen30_prefetch_trace.jsonl'
python tools\ref\scan_work\gpu_lock.py 900 -- .\target\release\inferdna2.exe run `
  models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The sky looks blue at noon because air scatters short wavelengths of sunlight much more strongly than long ones. List three simple experiments that show this." `
  --raw --max-new 24 --ctx 256 --token-ids --temp 0 1> tools\ref\scan_work\qwen30_trace_on.out 2> tools\ref\scan_work\qwen30_trace_on.log
# 2. trace-off control: same command without INF_MOE_ROUTE_TRACE -> qwen30_trace_off.{out,log}
# 3. replay
python tools\ref\prefetch_replay.py --trace tools\ref\scan_work\qwen30_prefetch_trace.jsonl `
  --run-log tools\ref\scan_work\qwen30_trace_on.log --baseline-log tools\ref\scan_work\qwen30_trace_off.log `
  --json-out tools\ref\scan_work\qwen30_prefetch_replay.json
python tools\ref\prefetch_replay.py --self-test
```

## 11. Round-127 update — longer traces under reduced cache (partially salvaged)

**Status.** The planned 64-slot multi-prompt trace + held-out predictor rewrite was blocked: the 64-slot cache failed allocation under VRAM pressure (Guild Wars 2/Steam/desktop held the card) and auto-shrank to 52/51 slots/layer. Three **160-decode-token** traces were still captured at the reduced cache and replayed with the **verified round-126 script** (`prefetch_replay.py` unchanged; LOO calibration, no train/test split and no new predictors). An unverified WIP rewrite of the script was reverted; its patch is kept only in ignored `tools/ref/scan_work/prefetch_replay_r127_wip.patch`.

**Traces** (Qwen3-30B-A3B-IQ3_XXS, `--expert-cache-mib 5250`, ctx 512, `--raw --token-ids --temp 0`, 160 decode tokens each):

| trace | prompt | prompt tok | slots/layer | hit all / decode | decode misses/tok | MiB/tok | decode ms/step |
|---|---|---:|---:|---|---:|---:|---:|
| `r127_p1` | sky-scattering science | 29 | 52 | 88.3% / 90.7% | 35.86 | 64.3 | 46.8 |
| `r127_p2` | Python questions | 23 | 52 | 91.0% / 91.8% | 31.32 | 56.2 | 36.7 |
| `r127_p3` | Paris/Lyon train math | 46 | 51 | 85.1% / 89.9% | 38.67 | 69.3 | 40.5 |

**Replay (r126 model, `t_copy=0.272 ms`, default full-contention gate `p*>=0.5`, xlayer_all/N8):**

| trace | admitted/tok | precision | correct misses/tok | realized ms/tok | % step | half-contention ms/tok | zero-contention ms/tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| p1 | 2.25–2.56 | 61.9–63.0% | 1.4–1.6 | +0.146…+0.179 | 0.31–0.38% | +0.385 | +1.177 |
| p2 | 1.73–1.94 | 61.6–62.0% | 1.1–1.2 | +0.109…+0.129 | 0.30–0.35% | +0.229 | +0.760 |
| p3 | 3.08–3.34 | 55.6–56.0% | 1.7–1.9 | +0.094…+0.118 | 0.23–0.29% | +0.401 | +1.291 |

Ranges are Gate A lo/hi vs the sensitivity-table cap (see `r127_p*_replay.txt`). Raw xlayer_all/N8 useful precision over **all** candidates is 42.1 / 36.0 / 35.5% (p1/p2/p3); the gate's 56–63% precision is among the admitted high-calibrated subset. Under half-hidden/full-contention (`p*=0.667`) nothing is admitted (all calibrated p ≤ 0.63).

**Interpretation.** Longer steady-state decode plus the smaller cache (higher miss churn, 31–39 misses/tok) flips the sign from r126's **−0.15 ms/tok** (64-slot, 23 decode, one prompt) to **+0.09–0.18 ms/tok** at full contention and **+0.23–0.40 ms/tok** at half contention, with 56–63% calibrated precision. It is still small in relative terms (0.2–0.4% of a 36–47 ms step at default contention) and the full-contention gate does not reach the r126 go/no-go bar (held-out precision ≥0.55, **≥2 correct misses/tok**, **≥+0.5 ms/tok** incl. eviction cost): correct/tok is 1.1–1.9, realized +0.09–0.18, LOO rather than held-out, cache 52/51 not production 64 slots, and eviction feedback/host overhead are unmodelled. **Verdict remains TUNE / do not wire now.** Next: production-cache (64-slot) longer multi-prompt traces + debugged held-out/LOPO train/test evaluation and token/bigram predictors (the reverted WIP patch is a starting point), or the cheaper hot-set/cache tuning first.

**Artifacts (ignored under `tools/ref/scan_work/`):** `r127_p{1,2,3}_trace.jsonl` (~2.5–2.8 MB), `r127_p{1,2,3}_on.{log,out}`, `r127_p{1,2,3}_replay.{txt,json}`, `r127_run.py`, `prefetch_replay_r127_wip.patch`.

```powershell
$env:R127_CACHE_MIB='5250'
python tools\ref\scan_work\gpu_lock.py 600 -- python tools\ref\scan_work\r127_run.py `
  tools\ref\scan_work\r127_p1_trace.jsonl tools\ref\scan_work\r127_p1_on.log `
  tools\ref\scan_work\r127_p1_on.out "<prompt>" 160
python tools\ref\prefetch_replay.py --trace tools\ref\scan_work\r127_p1_trace.jsonl `
  --run-log tools\ref\scan_work\r127_p1_on.log --json-out tools\ref\scan_work\r127_p1_replay.json
```

## 12. Round-129 update — production 64-slot still blocked; 5-prompt reduced-cache held-out replay

**Status.** The production-cache trace was attempted twice (`R127_CACHE_MIB=5600`, i.e. 65 slots requested then auto-reduced). Both `r129_p1_on.log` and `r129_p1b_on.log` fail VRAM allocation at **65, 64 and 63 slots/layer** (`vkAllocateMemory failed` for 366.6 / 361.0 / 355.3 MB, followed by a final 11,408 B type=1 allocation failure). The WDDM device-local budget in this session was **5.40–5.97 GiB** (r127 logs: 5.40–5.61 GiB; p4b/p5b: 5.96–5.97 GiB), while the r126 64-slot trace needed **6.32 GiB** (5,508 MiB cache + 845 MiB resident + 13 MiB KV; used 6.29, free 0.03). At `--ctx 512` (26 MiB KV) 64 slots needs ≈6.3 GiB, so production 64 slots cannot fit until VRAM is freed. Per the fallback rule the replay uses **reduced-cache traces only**: the three r127 160-decode traces (52/52/51 slots) plus two new 160-decode prompts run at **52 slots/layer** (`--expert-cache-mib 4500` = 52 slots; no production claim). No prefetch was wired; routing/engine/serve code is untouched.

**Traces** (Qwen3-30B-A3B-IQ3_XXS, `--raw --ctx 512 --max-new 161 --token-ids --temp 0`; 161 generated tokens = 160 decode input tokens). All five traces are complete, hit flags agree with `resident`, and engine `moe_hits/moe_uses` match the trace exactly.

| trace | prompt (token count) | slots/layer | hit all / decode | decode misses/tok | decode copy MB/tok | decode ms/tok | token ids (unique; repeats; bigram repeats) |
|---|---|---:|---|---:|---:|---:|---|
| `r127_p1` | sky-scattering science (29; same as r126) | 52 | 88.3% / 90.7% | 35.86 | 67.4 (64.3 MiB) | 46.8 | 160 (85; 75; 35) |
| `r127_p2` | Python list/tuple/max/vowels/class (23; exact prompt not logged) | 52 | 91.0% / 91.8% | 31.32 | 58.9 (56.2 MiB) | 36.7 | 160 (82; 78; 28) |
| `r127_p3` | Paris/Lyon train meeting (46; exact prompt not logged) | 51 | 85.1% / 89.9% | 38.67 | 72.7 (69.3 MiB) | 40.5 | 160 (79; 81; 29) |
| `r129_p4b` | "Explain how a bill becomes a law in the United States. Then describe three checks and balances that prevent one branch from becoming too powerful." (28) | 52 | 92.1% / 94.9% | 19.44 | 36.6 (34.9 MiB) | 41.5 | 160 (72; 88; 42) |
| `r129_p5b` | "Write a Python function that returns the longest palindromic substring of a string. Explain the algorithm and its time complexity." (25) | 52 | 84.8% / 88.2% | 45.34 | 85.2 (81.3 MiB) | 38.7 | 160 (103; 57; 8) |

Totals: 5 prompts × 160 decode = **800 decode tokens** (45,648 route lines / 365,184 expert decisions), pooled decode step **40.84 ms/tok** (weighted by trace), 52/51 slots/layer, `slot_bytes=1,880,064` (1.793 MiB), `t_copy=0.2725 ms` at 6.9 GB/s. Exact prompts for r127_p2/p3 were not saved in the r127 logs; their descriptions come from the generated output under `scan_work/`.

**Script fixes (`tools/ref/prefetch_replay.py`).** The reverted WIP patch was reviewed and repaired rather than adopted blindly. Bugs fixed: (1) syntax error in the summary-strip dict (`"]}"`); (2) `run["layers"]` is a list and was passed where an integer layer count was required (`range`, `Tables`); (3) sensitivity threshold keys compared raw floats (`2/3` vs `0.6666666666666667`) and raised `KeyError`; (4) target/oracle/miss totals were accumulated once **per predictor** (9× inflation of misses/tok and recall denominators); (5) train/test regimes were inconsistent — train candidates came from causally updated tables but test predictions used tables frozen at the split; the test walk now keeps tables causal/online after each evaluated token exactly like the r126 `History` (only calibration maps are frozen; `--freeze-tables` restores the strict static variant); (6) r126's timing fallback to `--baseline-log` when the trace-on log lacks decode timing was restored. Candidate policy **R** (top-8 raw then drop residents) was validated against the verified r126 script on the held-out half of all five traces: **76,800 (token, layer) transitions, 0 raw-top-8 and 0 R-useful mismatches** for `xlayer_top1`/`xlayer_top2`/`xlayer_all`/`temporal` (`hot` was not candidate-compared: its sort tie-break differs from `Counter.most_common`; hot is low-value/shortlist-only here). All r126 CLI flags are retained; new flags are `--ids-out`, `--split-frac`, `--min-train`, `--freeze-tables`. `python tools/ref/prefetch_replay.py --self-test` passes (2 synthetic prompts, within + LOPO, token predictor, calibration bounds, gate arithmetic, target counts).

**Held-out protocol.** Two modes, both with calibration fitted on train candidates only (4-quantile raw→P(correct), Laplace-smoothed per bin, per predictor and policy; F = filter-first primary, R = r126-compatible):
- **within**: train on prompt routes + first 80 decode tokens of each trace; calibrate on those train candidates; evaluate the last 80 decode tokens (400 test tokens pooled).
- **LOPO**: for each prompt, train tables + calibration on the other four traces (all routes), add the held-out prompt's prefill routes (observed before decode), evaluate its 160 decode tokens (800 test tokens pooled).
Test-time tables update causally online; a test token never informs its own prediction. Rounds 126/127 calibrated leave-one-token-out over all decode labels; that is the optimism removed here.

### 12.1 Within-trace held-out (last 80 decode tokens per trace)

`xlayer_all/N8` (F filter-first / R r126-compatible); R pool = non-resident among top-8 raw, F pool = top-8 non-resident:

| test set | step ms | misses/tok | R cand/tok | R uP | R uR | R rawP | R gate adm/tok | R gate prec | R corr/tok | R wrong/tok | R realized ms/tok | F adm/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r127_p1 | 46.8 | 29.51 | 9.50 | 40.9% | 13.2% | 60.0% | 3.56 | 55.8% | 1.99 | 1.57 | **+0.112** | 0 |
| r127_p2 | 36.7 | 30.01 | 11.04 | 27.6% | 10.2% | 55.7% | 8.88 | 30.6% | 2.71 | 6.16 | **−0.940** | 0 |
| r127_p3 | 40.5 | 31.26 | 14.88 | 24.5% | 11.7% | 55.1% | 5.06 | 42.5% | 2.15 | 2.91 | **−0.208** | 0 |
| r129_p4b | 41.5 | 21.91 | 3.26 | 41.0% | 6.1% | 58.8% | 2.67 | 45.3% | 1.21 | 1.46 | **−0.068** | 0 |
| r129_p5b | 38.7 | 42.74 | 14.71 | 35.8% | 12.3% | 55.1% | 7.00 | 46.8% | 3.27 | 3.73 | **−0.123** | 0 |
| **pooled** | **40.84** | **31.09** | **10.68** | **32.2%** | **11.1%** | **57.0%** | **5.43** | **41.7%** | **2.27** | **3.17** | **−0.245 (−0.60%)** | **0** |

- **F policy never admits an `xlayer_all` candidate**: its raw pool is 343–375 candidates/tok at only 3.2–6.3% useful precision (11–24 correct/tok, pooled 16.4), so first-half calibration maps every raw score to p_cal < 0.25. The filter-first policy has plenty of correct misses but cannot identify them.
- The R policy's positive result on r127_p1 (+0.112) is not reproducible across prompts: p2/p3/p4b/p5b are negative, pooled **−0.245 ms/tok**.
- Calibration over-admission explains it. Within pooled `xlayer_all` R: test mean p_cal 0.491 vs empirical 0.322; buckets [0.25,0.5) p=0.357/emp 0.223 (n=2084), [0.5,0.75) p=0.595/emp 0.399 (1934), [0.75,1] p=0.803/emp 0.553 (253). First-half R useful precision was 43.2 / 56.7 / 49.3 / 60.7 / 44.4% (p1/p2/p3/p4b/p5b) but second-half was 40.9 / 27.6 / 24.5 / 41.0 / 35.8%; the first-half calibration maps p2's top three train quantiles (≈75% of candidates) to p_cal 0.516–0.769, and the gate then admits 8.88/tok at only 30.6% late-token precision (p3: 5.06/tok at 42.5%). The r126/r127 LOO calibration saw all tokens' labels and avoided this; held-out calibration does not.

Predictor comparison, within pooled, N=8 (gate at default p*=0.5, full contention):

| predictor | policy | cand/tok | uP | uR | rawP | adm/tok | gate prec | corr/tok | wrong/tok | realized ms/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xlayer_all | F | 364.13 | 4.5% | 53.0% | 57.0% | 0.00 | — | 0.00 | 0.00 | 0.000 |
| xlayer_all | R | 10.68 | 32.2% | 11.1% | 57.0% | 5.43 | 41.7% | 2.27 | 3.17 | −0.245 |
| temporal | F/R | 0.00 | — | — | 43.1% | 0.00 | — | 0.00 | 0.00 | 0.000 |
| hot | F | 378.40 | 3.1% | 38.2% | 32.6% | 0.00 | — | 0.00 | 0.00 | 0.000 |
| token | F | 38.81 | 18.9% | 23.6% | 61.2% | 6.94 | 54.1% | 3.76 | 3.19 | **+0.156** |
| token | R | 16.54 | 35.6% | 19.0% | 61.2% | 6.73 | 55.1% | 3.71 | 3.02 | **+0.187** |
| bigram | F | 33.99 | 20.8% | 22.8% | 61.8% | 7.73 | 52.3% | 4.04 | 3.69 | **+0.097** |
| bigram | R | 17.00 | 35.4% | 19.3% | 61.8% | 7.49 | 53.4% | 4.00 | 3.49 | **+0.140** |
| combined | R | 51.97 | 17.8% | 29.8% | 56.9% | 9.48 | 36.9% | 3.50 | 5.99 | −0.677 |
| combined_cal | R | 51.97 | 17.8% | 29.8% | 4.7% | 8.86 | 50.8% | 4.50 | 4.36 | +0.037 |

Temporal useful candidates are zero on the held-out half (previous-token experts are already resident except at the prompt→decode boundary); hot is resident by preload. Token/bigram are the only predictors with positive pooled realized, but both stay below +0.5 ms/tok. Their calibration is better at the top: token F top bucket [0.75,1] p=0.849/emp 0.785 (n=237), bigram F p=0.815/emp 0.768 (n=276), which is why one trace can show a strong skewed result (below).

### 12.2 LOPO cross-prompt held-out (5 folds × 160 decode = 800 test tokens)

| predictor | policy | cand/tok | uP | uR | rawP | adm/tok | gate prec | corr/tok | realized ms/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xlayer_all | F | 376.00 | 4.6% | 51.0% | 54.0% | 0.00 | — | 0.00 | 0.000 |
| xlayer_all | R | 39.39 | 16.3% | 18.9% | 54.0% | 0.00 | — | 0.00 | 0.000 |
| temporal | F/R | 0.13 | 41.2% | 0.2% | 42.6% | 0.04 | 41.4% | 0.01 | −0.002 |
| token | F | 161.39 | 7.4% | 34.9% | 51.3% | 0.00 | — | 0.00 | 0.000 |
| token | R | 56.27 | 16.3% | 26.9% | 51.3% | 0.00 | — | 0.00 | 0.000 |
| bigram | F | 124.75 | 9.3% | 34.1% | 54.6% | 0.00 | — | 0.00 | 0.000 |
| bigram | R | 52.83 | 18.2% | 28.1% | 54.6% | 0.00 | — | 0.00 | 0.000 |
| combined_cal | R | 204.18 | 7.4% | 44.3% | 5.3% | 0.00 | — | 0.00 | 0.000 |

Per-fold `xlayer_all` R useful precision: r127_p1 15.6%, p2 24.1%, p3 14.6%, p4b 8.5%, p5b 21.8% (vs 32.2% within pooled). Calibration is well-behaved on average but low: `xlayer_all` R train empirical precision 13.9–17.6% across folds, held-out mean p_cal 0.145 vs empirical 0.163; the highest test bucket is [0.25,0.5) (p=0.282/emp 0.369), so **no candidate passes p* = 0.5** and the gate correctly admits 0/tok for every predictor except temporal's 0.04/tok at 41.4% (realized −0.002). Token R test mean p 0.153/emp 0.163; bigram R 0.181/0.182. Cross-prompt co-activation (and token/bigram) priors are prompt-specific at these sample sizes; LOPO gives no positive signal.

### 12.3 Contention and eviction sensitivity

Pooled within-trace, N=8, F policy (primary); R is shown for `xlayer_all` in the table above. `s=alpha*t_copy`, `w=beta*t_copy`; `eviction_1x` sets `w=2*t_copy` (lost copy + one evicted hot copy), p*=0.667:

| scenario | p* | xlayer_all | temporal | token | bigram | combined | combined_cal |
|---|---:|---|---|---|---|---|---|
| full hide, full contention (default) | 0.500 | 0.00/—/0.000 | 0/—/0.000 | 6.94/54%/+0.156 | 7.73/52%/+0.097 | 0/—/0.000 | 0/—/0.000 |
| half hide, full contention | 0.667 | 0/—/0.000 | 0/—/0.000 | 2.22/57%/−0.089 | 2.45/56%/−0.104 | 0/—/0.000 | 0/—/0.000 |
| half hide, half contention | 0.500 | 0/—/0.000 | 0/—/0.000 | 6.94/54%/+0.078 | 7.73/52%/+0.049 | 0/—/0.000 | 0/—/0.000 |
| full hide, half contention | 0.333 | 0/—/0.000 | 0/—/0.000 | 16.86/34%/+0.016 | 10.76/48%/+0.647 | 0/—/0.000 | 0/—/0.000 |
| full hide, no contention | 0.000 | 364.13/5%/+4.488 | 0/—/0.000 | 38.81/19%/+2.001 | 33.99/21%/+1.929 | 378.40/5%/+5.031 | 378.40/5%/+4.823 |
| eviction 1×, full contention | 0.667 | 0/—/0.000 | 0/—/0.000 | 2.22/57%/−0.178 | 2.45/56%/−0.207 | 0/—/0.000 | 0/—/0.000 |

Cells are `adm/tok / precision / realized ms/tok` for the **F (filter-first) policy**; R-policy results are in §12.1–12.2. With no contention everything is admitted and the upper bound is +4.5 to +5.0 ms/tok (the all-candidate pool); with half contention only bigram on the F pool clears +0.5 (+0.647 at 48% precision) and token sits at +0.016. Under the default full-contention gate the best is token F +0.156. Under the 1× eviction-cost scenario F-policy token/bigram turn negative: 2.22/tok at 57% → −0.178 and 2.45/tok at 56% → −0.207 (the admitted set is ~56–57% precision, below the 66.7% eviction break-even), and `xlayer_all` F admits 0. R policy is not in the sensitivity table, but its eviction result can be bounded from the held-out calibration buckets: token R's only bucket above 0.667 is [0.75,1] (p_cal 0.93, empirical 0.785, 0.59/tok) → (0.785−2×0.215)×0.59×0.2725 ≈ **+0.06 ms/tok**; bigram R's is [0.75,1] (0.815, empirical 0.768, 0.69/tok) → **≈ +0.06 ms/tok**; any admitted [0.5,0.75) candidates have ≤52.8% empirical precision and only lose at `w=2t`. `xlayer_all` R's only bucket above 0.667 is [0.75,1] (0.803, empirical 0.553, 0.63/tok) → **≈ −0.06 ms/tok**. Thus no policy clears +0.5 ms/tok under eviction. LOPO sensitivity (F policy): full contention only temporal −0.002; half hide/half contention temporal +0.004, bigram 5.80/tok at 15% −0.432; zero contention xlayer_all F +4.740, token +3.241, bigram +3.171, combined +5.604; eviction all 0. So no realistic-contention cell in LOPO is positive.

### 12.4 Single-trace outlier and the only lead

`r129_p4b` (civics; high hit 92.1%, only 19.44 misses/tok, repetitive output with 88 token repeats / 42 bigram repeats) is the one trace where a predictor clears the full-contention bars on held-out tokens: token F gate 2.96/tok at **78.5%** calibrated precision, 2.33 correct/tok, **+0.460 ms/tok**; bigram F 3.45/tok at **76.8%**, 2.65 correct/tok, **+0.504 ms/tok**. This is a single 80-token trace and it is not robust: under 1× eviction cost both fall to **+0.286 ms/tok** (2.33−2×0.64 and 2.65−2×0.80 copies), pooled across the five traces token/bigram realize +0.19/+0.14 at 55/53% precision, and LOPO admits 0 for token/bigram. It does suggest token/bigram-conditioned routing can be highly predictable on repetitive/high-hit outputs; a real test needs held-out prompts with more repetition and online calibration updates.

### 12.5 Verdict vs go/no-go (Round-129)

Go/no-go bar: held-out calibrated precision ≥0.55, ≥2 correct misses/tok, realized ≥+0.5 ms/tok **including eviction**, on held-out tokens/prompts.

| bar | best held-out evidence | result |
|---|---|---|
| calibrated precision ≥0.55 | within pooled token R 55.1% (F 54.1%), bigram R 53.4%, xlayer_all R 41.7%; LOPO temporal 41.4%, all others admit 0; p4b bigram 76.8% outlier | **fail** pooled/LOPO; only the p4b outlier passes |
| ≥2 correct misses/tok | within pooled token R 3.71, bigram R 4.00, xlayer_all R 2.27; LOPO temporal 0.01, others 0 | passes within pooled for token/bigram/xlayer_all; **fails LOPO** (0) |
| realized ≥+0.5 ms/tok incl. eviction | within pooled best default full-contention token R +0.187, bigram R +0.140, xlayer_all R −0.245; 1× eviction: F-policy token −0.178, bigram −0.207; R-policy bounds token/bigram ≈+0.06, xlayer_all ≈−0.06; LOPO ≤+0.002; p4b bigram +0.504 full but +0.286 eviction | **fail** (no robust cell) |

**Verdict: TUNE / do not wire next-layer prefetch now.** Held-out calibration removes the r127 positive signal: the `xlayer_all` cross-layer predictor over-admits late decode tokens and loses −0.245 ms/tok pooled within-trace and admits nothing cross-prompt. Token/bigram predictors are the only held-out lead (pooled +0.19/+0.14 ms/tok, one repetitive trace +0.50) but fail the +0.5 ms/tok bar, eviction cost, and LOPO. Cheapest next steps remain (1) hot-set/preload/eviction tuning (5 fewer misses/tok = 1.36 ms/tok, larger than anything the gate realizes here), (2) a token/bigram-focused predictor with **online calibration updates** and held-out prompts/64-slot traces when VRAM allows, (3) before any wiring, reproduce held-out tokens + LOPO on a production 64-slot trace and simulate cache feedback/eviction. Do not wire on r126/r127 LOO numbers.

**Limitations specific to Round-129.** Reduced cache 52/51 slots/layer, not production 64 (production allocation failed twice; see above); current WDDM budget 5.4–6.0 GiB. Five prompts, 800 decode tokens total (400 within-test, 800 LOPO-test); 3/5 prompts are from r127 with p2/p3 exact prompt strings unlogged; one model/quant/timing regime (Qwen3-30B IQ3_XXS); `t_copy` still the 6.9 GB/s doc figure, not re-measured; step ms from each trace's own `decode_step avg`; eviction modelled crudely as +1 copy, no actual prefetch/cache-feedback simulation and no transfer-queue/host overhead; tables update causally online while calibration is frozen from train (the optional `--freeze-tables` strict variant is more pessimistic still). Trace-on/off parity was not repeated this round; r127's parity checks (hits/ids identical, trace-on stderr matching engine counters) were confirmed again by trace consistency checks on all five traces.

**Artifacts (ignored `tools/ref/scan_work/`).** `r129_prefetch_replay.json` (full per-trace/per-fold metrics, calibrations, sweeps), `r129_prefetch_replay.txt` (report), `r129_prefetch_replay.err`; new traces `r129_p4b_{trace.jsonl,on.log,on.out}`, `r129_p5b_{trace.jsonl,on.log,on.out}`; failed production attempts `r129_p1_on.log`, `r129_p1b_on.log`; r126-trace CLI checks `r129_r126trace_check.{json,txt,err}` (run-log timing + baseline print) and `r129_r126trace_baseonly.{json,txt,err}` (baseline-log timing fallback, 38.5 ms/tok); working dir `r129_try/` (r126 reference `r126_ref.py`, candidate-validation scripts, frozen-table pilot `r129_wip_r127_eval.*`, WIP patch copies).

```powershell
# production attempts (failed VRAM alloc at 65/64/63 slots/layer; 5600 MiB requested)
$env:R127_CACHE_MIB='5600'
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r127_run.py `
  tools\ref\scan_work\r129_p1b_trace.jsonl tools\ref\scan_work\r129_p1b_on.log `
  tools\ref\scan_work\r129_p1b_on.out "<prompt>" 161
# reduced-cache new prompts (52 slots; 160 decode tokens each)
$env:R127_CACHE_MIB='4500'
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r127_run.py `
  tools\ref\scan_work\r129_p4b_trace.jsonl tools\ref\scan_work\r129_p4b_on.log `
  tools\ref\scan_work\r129_p4b_on.out "Explain how a bill becomes a law in the United States. Then describe three checks and balances that prevent one branch from becoming too powerful." 161
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r127_run.py `
  tools\ref\scan_work\r129_p5b_trace.jsonl tools\ref\scan_work\r129_p5b_on.log `
  tools\ref\scan_work\r129_p5b_on.out "Write a Python function that returns the longest palindromic substring of a string. Explain the algorithm and its time complexity." 161
# replay (within + LOPO; ~4 min on 5 traces)
python tools\ref\prefetch_replay.py `
  --trace "tools\ref\scan_work\r127_p1_trace.jsonl,tools\ref\scan_work\r127_p2_trace.jsonl,tools\ref\scan_work\r127_p3_trace.jsonl,tools\ref\scan_work\r129_p4b_trace.jsonl,tools\ref\scan_work\r129_p5b_trace.jsonl" `
  --run-log "tools\ref\scan_work\r127_p1_on.log,tools\ref\scan_work\r127_p2_on.log,tools\ref\scan_work\r127_p3_on.log,tools\ref\scan_work\r129_p4b_on.log,tools\ref\scan_work\r129_p5b_on.log" `
  --ids-out "tools\ref\scan_work\r127_p1_on.out,tools\ref\scan_work\r127_p2_on.out,tools\ref\scan_work\r127_p3_on.out,tools\ref\scan_work\r129_p4b_on.out,tools\ref\scan_work\r129_p5b_on.out" `
  --json-out tools\ref\scan_work\r129_prefetch_replay.json > tools\ref\scan_work\r129_prefetch_replay.txt 2> tools\ref\scan_work\r129_prefetch_replay.err
python tools\ref\prefetch_replay.py --self-test
```
