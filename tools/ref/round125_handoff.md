# Round 125 handoff — radix-select end-to-end validation + Qwen4 JSON retest

No code changes this round (docs/measurements only). Follow-up to round 124
(`d47bf3c`) and the round-123 Qwen4 JSON caveat.

## GPU availability caveat (important for future rounds)

During round 124 and the start of round 125, Qwen4 failed `vkAllocateMemory`
(11 KB / 64 MB / 100 MB) and fell back to host QSA or CPU reference. During
round 125 allocations recovered, but **individual attempts still fail
transiently**:

- `[qwen4-gpu] QSA GPU attention: state alloc failed (ctx 8192, 100 MiB...)`
  → host QSA attention (~3× slower)
- `qwen4exp CPU reference backend` → whole model on CPU (0.7 tok/s)
- `[qwen4-gpu] PLE pipeline init failed ... using host PLE`

A valid measurement needs stderr to show `GPU dense+MoE+head backend` and
`QSA GPU attention: ctx=<N>, <MiB> K/V+pool state` **without** those fallback
lines. The runner `tools/ref/scan_work/qwen4_ab.py` detects bad attempts at
~20 s, kills them, waits, and retries (up to 6) — e.g. 4096 A/B needed 2 retries
for off and 2 for on. Do not trust a single run without checking stderr.

## Measured (full GPU QSA, greedy, temp 0)

### 4096-token prompt (`prefill4096.txt`, repeated 8-id phrase; ctx 8192)

| | radix off (`INF_QWEN4_QSA_RADIX=0`) | radix on (default) | delta |
|---|---|---|---|
| prefill | 113,675.3 ms (36.0 tok/s) | **110,364.3 ms** (37.1 tok/s) | **−3.31 s, −2.9 %** |
| decode (2-gen) | 34.8 ms/step | **31.3 ms/step** | **−3.5 ms, −10.1 %** |
| text | `" is Paris"` | `" is Paris"` | identical |

Both final runs: `QSA GPU attention: ctx=8192, 100 MiB K/V+pool state (q8_0)`,
`GPU dense+MoE+head backend`.

### 2058-token prompt (`prefill2058.txt`, ctx 4096)

| | radix off | radix on | delta |
|---|---|---|---|
| prefill | 52,766.3 ms (39.0 tok/s) | **52,558.1 ms** (39.2 tok/s) | −208 ms, −0.4 % |
| decode (2-gen) | 32.7 ms/step | 32.3 ms/step | −0.4 ms |
| text | `" The capital"` | `" The capital"` | identical |

Only the last ~7 tokens are sparse (`n_cells > 2051`), so the main path is
unchanged apart from those; identical output confirms the new select set is
correct in production.

### Qwen4 JSON mode retest (full GPU, ctx 1024, 248k vocab; `serve123b.py`)

| prompt | time | output |
|---|---|---|
| capital/country for France | 2.19 s | `{"capital": "Paris", "country": "France"}` |
| Tokyo + Japanese city/greeting | 1.80 s | `{"city": "東京", "country": "日本", "greeting": "こんにちは"}` |
| `items`: 3 objects name+price | 3.94 s | `{"items": [{"name": "Widget", "price": 9.99}, {"name": "Gadget", "price": 24.50}, {"name": "Doohickey", "price": 14.75}]}` |

All valid JSON, finish `stop`, full GPU path. Closes the round-123 "Qwen4 GPU
run blocked by vkAllocateMemory" caveat.

## Commands used

- `python tools/ref/scan_work/qwen4_ab.py tools/ref/scan_work/prefill2058.txt 4096 2`
- `python tools/ref/scan_work/qwen4_ab.py tools/ref/scan_work/prefill4096.txt 8192 2`
- `python tools/ref/scan_work/serve123b.py` (retry loop, detects GPU/QSA/PLE fallbacks)
- `prefill4096.txt` = `prefill2058.txt` id list repeated/sliced to 4096 ids.
- Raw attempt files: `tools/ref/scan_work/ab_radix_{off,on}_prefill{2058,4096}.txt.{err,out}`,
  `serve125_qwen4.err` (ignored).

## Docs updated

`docs/MODELS/qwen4.md` (perf table 4096 row, long-context bullet, QSA/sparse
bench+e2e, no-batching, QSA limit, JSON serving, tests, handoffs),
`docs/STATUS.md` (Qwen4 perf + milestone 125 + next steps), `docs/OPERATIONS.md`
(JSON live Qwen4, radix env/timings), `README.md` (Qwen4 perf row, status
1–125), `docs/IMPLEMENTATION_PLAN.md` (P2/P7), `docs/PRIOR_ART.md` (§6 QSA
selection + rounds), `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`,
`tools/ref/round124_handoff.md` addendum, this handoff.
`check_links.py --all`: 36 files, 0 problems.

## Tests

No code changes; prior full run green: engine 60 passed + 14 ignored, gguf 10,
model 3, serve 15, tokenizer 4.

## Next

- 8k/16k/32k end-to-end prefill/decode A/B for radix select (only 4096
  measured; 32k bench select still 3.3 ms/layer) — use `qwen4_ab.py` with a
  longer repeated fixture and ctx 16384/32768; expect more retries under VRAM
  pressure.
- Qwen4 prefill batching B=8..32 (biggest remaining win); row-oriented
  8-heads/KV QSA attention; MTP vs DFlash2.
- Serving: tools/function-calling pass-through, `json_schema`; FSM fuzz test;
  Qwen4 JSON streaming retest / stop behavior with GPU.
- P7: Magnitude-style prefetch offline replay; femto phase-2 Vulkan PTQ1_0 +
  FWHT.
