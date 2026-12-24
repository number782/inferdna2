import io

# ---------------------------------------------------------------- prefetch report
p = 'tools/ref/prefetch_replay.md'
s = open(p, encoding='utf-8').read()

top_old = 'Re-run on a longer/multi-prompt trace before spending the 1–2 wk integration; meanwhile hot-set/protect/cache tuning is a cheaper lever.'
top_new = '''Re-run on a longer/multi-prompt trace before spending the 1–2 wk integration; meanwhile hot-set/protect/cache tuning is a cheaper lever.

**Round-127 update (reduced-cache longer traces; see §11): TUNE still.** Three 160-decode-token traces at 52/51 slots per layer (reduced from 64 under VRAM pressure) replayed with the verified r126 script give a **positive but sub-threshold** signal: xlayer_all/N8 admits 1.7–3.3/tok at 56–63% calibrated precision, realized **+0.09–0.18 ms/tok (0.2–0.4%)** under full contention and +0.23–0.40 ms/tok at half contention; correct misses/tok 1.1–1.9 (<2) and realized gain <+0.5 ms/tok go/no-go threshold. Longer steady-state decode + smaller cache flipped the r126 sign (−0.15 ms/tok) but production 64-slot traces and held-out evaluation are still needed before wiring.'''
assert top_old in s
s = s.replace(top_old, top_new, 1)

sec = '''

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
python tools\\ref\\scan_work\\gpu_lock.py 600 -- python tools\\ref\\scan_work\\r127_run.py `
  tools\\ref\\scan_work\\r127_p1_trace.jsonl tools\\ref\\scan_work\\r127_p1_on.log `
  tools\\ref\\scan_work\\r127_p1_on.out "<prompt>" 160
python tools\\ref\\prefetch_replay.py --trace tools\\ref\\scan_work\\r127_p1_trace.jsonl `
  --run-log tools\\ref\\scan_work\\r127_p1_on.log --json-out tools\\ref\\scan_work\\r127_p1_replay.json
```
'''
s = s.rstrip() + sec
open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ---------------------------------------------------------------- STATUS
rw('docs/STATUS.md', [
    ('''  - **Prefetch follow-up not delivered:** the longer multi-prompt trace /
    held-out replay teammate did not produce a new trace (GPU contention);
    round-126 TUNE/do-not-wire verdict stands.''',
     '''  - **Prefetch longer-trace follow-up (partially salvaged):** planned 64-slot
    multi-prompt trace + held-out rewrite was blocked by VRAM pressure (64
    slots failed allocation; auto-shrank to 52/51). Three 160-decode traces at
    reduced cache were replayed with the verified r126 script: xlayer_all/N8
    admits 1.7–3.3/tok at 56–63% calibrated precision → **+0.09–0.18 ms/tok**
    full contention (+0.23–0.40 half), sign flip vs r126's −0.15 but still
    below ≥2 correct/tok and +0.5 ms/tok go/no-go; **TUNE stands**. WIP rewrite
    reverted (patch under scan_work); see `prefetch_replay.md` §11.'''),
    ('   not wire yet** (41% useful precision; need longer traces/better predictors;\n   round-127 longer-trace follow-up blocked by GPU contention, verdict unchanged);',
     '   not wire yet** (41% useful precision; need longer traces/better predictors;\n   round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full\n   contention — sign flip but still below go/no-go; TUNE stands);'),
])

# ---------------------------------------------------------------- ROUNDS
rw('docs/HISTORY/ROUNDS.md', [
    ('''- **Blocked / not done:** Qwen4 rows 4096/8k A/B and 16k/32k e2e could not run:
  Qwen4 GPU init failed `vkAllocateMemory` even at `--ctx 512` (desktop/game
  held VRAM); row kernel stays default off, 16k/32k pending. Longer prefetch
  trace/held-out follow-up did not complete (GPU contention); r126 TUNE verdict
  stands. No prefetch/rows code changes this round.''',
     '''- **Prefetch longer-trace salvage:** the held-out script rewrite stayed
  unverified and was reverted (patch under `scan_work/`); the 64-slot cache
  failed alloc under VRAM pressure and auto-shrank to 52/51 slots/layer. Three
  **160-decode-token** traces (sky/Python/train prompts) were replayed with
  the verified r126 script: xlayer_all/N8 gate at full contention admits
  2.25–2.56 / 1.73–1.94 / 3.08–3.34 per tok at 61.9–63.0 / 61.6–62.0 /
  55.6–56.0% precision → **+0.146–0.179 / +0.109–0.129 / +0.094–0.118 ms/tok**
  (0.23–0.38% of step; half-contention +0.23–0.40; zero +0.76–1.29); raw
  xlayer_all/N8 useful precision 42.1/36.0/35.5%. Sign flip vs r126 −0.15
  ms/tok, but correct/tok 1.1–1.9 (<2) and realized <+0.5 ms/tok, reduced
  cache + LOO only → **TUNE still, do not wire** (`prefetch_replay.md` §11).
- **Blocked / not done:** Qwen4 rows 4096/8k A/B and 16k/32k e2e could not run:
  Qwen4 GPU init failed `vkAllocateMemory` even at `--ctx 512` (desktop/game
  held VRAM); row kernel stays default off, 16k/32k pending. No
  prefetch/rows production code changes this round (prefetch script reverted).'''),
])

# ---------------------------------------------------------------- PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('   Round-127 longer-trace follow-up was blocked by GPU/VRAM contention; r126\n   verdict stands.',
     '   Round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full\n   contention (sign flip vs r126 −0.15) but below the ≥2 correct/tok and\n   +0.5 ms/tok go/no-go; held-out rewrite unverified/reverted; TUNE stands.'),
])

# ---------------------------------------------------------------- handoff 127
rw('tools/ref/round127_handoff.md', [
    ('''- **Prefetch longer-trace/held-out follow-up:** launched (`prefetch-long`) but
  no new trace/replay artifact was produced (GPU contention; agent stalled);
  r126 TUNE/do-not-wire verdict stands. No prefetch files changed.''',
     '''- **Prefetch longer-trace/held-out follow-up (partial salvage):** 64-slot
  cache failed allocation under VRAM pressure and auto-shrank; three
  **160-decode-token** traces at 52/51 slots/layer were captured and replayed
  with the verified r126 script (the unverified rewrite was reverted; WIP
  patch saved under `scan_work/`). At default full contention, xlayer_all/N8
  admits 2.25–2.56 / 1.73–1.94 / 3.08–3.34 per tok at 61.9–63.0 / 61.6–62.0 /
  55.6–56.0% precision → **+0.146–0.179 / +0.109–0.129 / +0.094–0.118 ms/tok**
  (half-contention +0.23–0.40; zero +0.76–1.29; raw useful precision
  42.1/36.0/35.5%). Sign flips vs r126 (−0.15), but correct/tok 1.1–1.9 (<2)
  and realized <+0.5 ms/tok, LOO + reduced cache → **still TUNE / do not
  wire** (`tools/ref/prefetch_replay.md` §11).'''),
])

print('round 127 prefetch salvage docs updated')
