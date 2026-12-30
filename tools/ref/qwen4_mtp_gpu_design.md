# Qwen4 `blk.40` GPU MTP draft + batched verify — implementation plan

Measured round 13 (32 slots, `--spec mtp --spec-k 2`, `qwen4-mtp` feature):
host draft 148–170 ms/round (head now on GPU), sequential verify 162–204 ms/round,
snapshot rollback + feed ~120–180 ms/round → **5.5–6.1 tok/s** vs **15.6–17.7 tok/s**
non-spec. Strata on the same RX 6600M gets 37.9 tok/s with `--mtp blk.40 --spec 3`.
Goal: beat non-spec by moving the remaining draft stages and the verify onto the GPU.

Round 14 milestone (`d222bd4`): added on-device `q35_argmax` after the GPU
head (`INF_QWEN4_MTP_GPU_ARGMAX=1`), cutting the per-draft readback from
1 MB logits to 8 bytes: `"2+2"` 4.4 → **6.5 tok/s** (225.8 → 154.1 ms/step),
greedy exact on Germany/France/2+2. Verified that argmax must be dispatched
in the same submit right after `gemv_i8_q8k0` on `MtpHeadGpu::ho`.

Round 15 milestone: `MtpDenseGpu::open` now stages **all 27 dense `blk.40`
tensors (56.8 MiB)** in VRAM alongside the 515.3 MiB MTP head (`mats[0..27]`
available via `Qwen4Gpu::mtp_dense_mats()`), with a graceful host-dense
fallback if staging fails. This completes step 1 of the GPU draft plan;
steps 2–5 (own MTP QSA state, GPU draft orchestration, batched verify,
parity/speed gate) remain.

Step 2 note (verified by reading `qsa_prep.comp` and `prepare_qsa`): the GPU
QSA kernels can be reused directly for MTP's own KV/pool with `ctx = 64`
(~0.1 MiB per state buffer), providing `o_buf` slots 0..4 = idx_q(512),
idx_k(128), qg(8192), kraw(512), vraw(512) via the existing `gemv_q8k0`
kernels on `mats[0..5]`, followed by `qsa_prep` (norms_off = MTP's own
packed norms for q/k/idx_q/idx_k), `qsa_select` (dense at <= 2051 cells),
`qsa_attend_gqa`, and `attn_output` (`mats[3]`). Key caveat: `qsa_prep`
requires `(l * 768)` as norms offset, so MTP needs its own `qsa_norms`
region appended to the existing buffer (10th norm slot) — do **not** reuse
a target layer's gamma. Steps 3–5 remain the critical path.

Round 17 milestone: `qsa_norms` now has an extra 768-f32 slot at
`l = n_layer = 40` packed from `blk.40.attn_q_norm/attn_k_norm/
indexer.q_norm/indexer.k_norm` when `INF_QWEN4_MTP` is set
(`[qwen4-mtp] QSA norms packed at norm slot 40`). This enables
`qsa_prep` dispatch with `layer = 40` for the MTP QSA step using the
existing norm descriptor layout. Remaining: own khist/vhist/pool buffers +
descriptor sets (`ctx = 64`), then steps 3–5.

Round 18 milestone: `MtpQsaGpu::open` allocates the MTP's **own**
`khist`/`vhist`/`pool` (`ctx = 64`, ~0.1 MiB), `tmp`, `sel`, `attn` buffers
and cached `qsa_prep` / `qsa_select` / `qsa_attend` descriptor sets
(`[qwen4-mtp] own QSA GPU state: ctx 64 (layer 40)`). This completes step 2
of the GPU draft plan; steps 3–5 (GPU draft orchestration, batched target
verify, parity/speed gate) remain.

## Existing building blocks

- `Qwen4Gpu` (Vulkan) already has: dense Q8_0/Q6_K/Q4_K/IQ GEMV, `mhc_norm`/`mhc_lo`/
  `mhc_mixed`/`mhc_combine`, QSA prep/select/attend (`qsa_layer_gpu`), GDN pipeline,
  GPU-decided MoE (`record_moe_gpu`, `moe_select`, `moe_cache_copy`, `gemv_q6k_gateup_dev`,
  `gemv_q6k_down_dev`), ring command buffers, `Q4SN` snapshots (`snapshot_state`/
  `restore_state`), and `MtpHeadGpu` (`gemv_i8_q8k0`, 515.3 MiB Q8_0 head on device).
- `Qwen4Cpu` has the grouped CPU MoE (`ExpertQ6KQ8Rows`) and batched layer path
  (`gdn_layer_batch_gpu`, `qsa_layer_batch_gpu`), plus exact `Q4SN` rollback in
  `session.rs`.
- `Qwen4Mtp` (host reference, `qwen4_mtp.rs`) defines exact `blk.40` math:
  `enorm`/`hnorm` → `eh_proj [4096,2048]` per hc stream → mHC attn read →
  QSA attention with **own** KV/pool → mHC combine → mHC FFN read → 256-expert
  top-8 Q8_0 MoE + shared expert → mHC combine → `hc_head` mix → `out_mat` (on GPU).

## Implementation steps (in dependency order)

1. **MTP GPU weight staging (`MtpBlockGpu`)** — load the ~197 MiB of dense
   `blk.40.*` Q8_0/F32/BF16 tensors (`attn_q/k/v/output`, `q/k_norm`,
   `indexer.q/k_proj`, `hc_attn_*`, `hc_ffn_*`, `nextn.eh_proj`, `nextn.hc_head_*`,
   router, shared experts) into a device-local `WBuf` with descriptor sets; keep
   the three 272 MiB routed-expert tensors mmap'd on the host (or imported arena).
   VRAM cost ~197 MiB dense + 515 MiB head + ~50 MiB own QSA state = ~760 MiB;
   fits at 28–32 cache slots on an 8 GB RX 6600M. Extend `MtpHeadGpu::open` to
   open the whole block.
2. **MTP QSA state** — allocate own `khist`/`vhist`/`pool` using the existing
   `qsa_prep`/`qsa_select_score`/`qsa_select_topk`/`qsa_attend_rows` kernels and
   descriptor sets, sized `max_drafts` (<= 16) rather than ctx (a few MiB).
   Reuse `QsaGpu` layout with `slot = 0` dedicated to MTP; `pos` is the MTP
   draft chain position (0..15), **not** the target position.
3. **Host-orchestrated GPU draft round** — execute `nextn` norms + `eh_proj`
   (`gemv_q8k0`/`gemv_i8_q8k0` per stream), `mhc_stage` with MTP gamma/down/up,
   MTP QSA prep/select/attend + `attn_output` + combine, `mhc_stage` for FFN,
   router + grouped MTP top-8 Q8_0 experts (AMD `sdot4` / CPU-share pool can
   stay for the 256 experts initially) + shared expert, combine, `hc_head` mix,
   and `MtpHeadGpu` logits. Chained drafts reuse the returned `h` residual on
   device without host round-trips; only the argmax token id per draft is read
   back (~4 B/step), not the 248,320-logit vector (currently ~1 MB readback).
4. **Batched target verify** — feed `[anchor] + drafts` (`<= 16` rows) through
   `gdn_layer_batch_gpu` / `qsa_layer_batch_gpu` / `batch_cpu_moe_*` or
   `record_moe_gpu` for `k` rows, compute logits for all `k` rows in one head
   pass, and return `lds[0..k]`. Extend `Qwen4Cpu::verify_drafts` to call this
   instead of `step()` in a loop (now 3 sequential 64 ms steps = ~180 ms).
   Keep the existing `Q4SN` snapshot rollback in `session.rs` (exact greedy).
5. **Validate parity & speed** — greedy ids must match non-spec on Germany,
   France, `"2+2"` at `--spec-k 1,2,3` (32 tokens each); measure tok/s at 32
   slots vs 15.6 non-spec. Only then enable `qwen4-mtp` by default.

## Risk notes

- MTP Q8_0 expert dot order differs slightly from host f32; `gemv_i8_q8k0`
  head showed max|Δ| 0.0518 / rms 0.00992 without changing greedy ids on tested
  prompts; verify near-ties (Germany margin 0.018) after each stage.
- The 197 MiB dense + 515 MiB head + ~50 MiB own QSA pushes 41 slots down to
  ~28–32 slots; benchmark both cache hit rate and draft speed to pick the
  net-best configuration (Strata uses 538 GPU experts and 1.04 GiB cache).
- `session.rs` rollback currently restores a `Q4SN` snapshot and decodes the
  accepted drafts one-by-one; folding that into the batched verify path avoids
  another ~120 ms/round.

## Current status (round 36, main `354ef0b`)

All 5 steps of the original plan have been implemented behind the opt-in
`qwen4-mtp` feature, with exact greedy parity on Germany/France/`"2+2"` at
`--spec-k 1,2,3` and 217/0/44 tests at every checkpoint:

| Step | Landed | Result |
|---|---|---|
| 1. Stage `blk.40` dense (56.8 MiB) + head (515.3 MiB) + slot-40 QSA norms | `f8acee9`, `f344b96`, `e3fdb9a` | `eh_proj` and `qsa_prep` (q/gate/K/V) bit-exact vs host under `INF_QWEN4_MTP_GPU_COMPARE` |
| 2. Own MTP QSA state (`ctx=64`) + `rope_pos` split from KV cell index | `8eedbe5`, `1f37c32`, `8f47af5` | target QSA parity unchanged; MTP `qsa_prep` K/V matches host to q8_0 rounding |
| 3. GPU draft chain (eh_proj → mHC → QSA → combine → mHC FFN read → host/GPU MoE → head+argmax), chained draft token ids, prompt catch-up | `6feee20`, `1357b9a`, `76f603c` | acceptance 34.8% → 55–73% |
| 4. Batched target verify (`finish_head_row`) | `710ffd2` | greedy-exact, **4.6 vs 5.8 tok/s** (3×248k logits readback dominates) |
| 5. Speed gate | — | **NOT MET**: best `--spec mtp` **6.6 tok/s** (k=1) vs **15.6 tok/s** non-spec at 36 slots |

Opt-in experiments measured slower (kept off by default):
`INF_QWEN4_MTP_BATCH_VERIFY=1`, `INF_QWEN4_MTP_GPU_MOE=1`
(6.2 vs 7.1 tok/s), `INF_QWEN4_MTP_VERIFY_SNAPS=1` (4.9 vs 6.6 tok/s;
`snapshot_state()` ~40 ms > replay it saves). `INF_QWEN4_MTP_LOCKSTEP=0`
showed lockstep `mtp_qsa_advance` costs only ~3 ms/token.

Per-round cost at k=1 (36 slots, `"2+2"`): draft ~40–90 ms (2 drafts),
verify ~160–260 ms (2–3 sequential target steps), rollback/replay ~120–160 ms
(Q4SN restore + 1–2 accepted-token `decode_token` calls). Each accepted draft
is computed **twice** (verify + replay). To beat 15.6 tok/s, the remaining
path is **device-resident Q4SN checkpoints** (restore via device→device copy,
~0.1 ms instead of ~40 ms host round-trip) so rollback skips replay entirely,
combined with a single fused verify+head pass that returns target argmaxes
without 3×248k logits readback.

Round 37 cross-prompt verification (36 slots, k=1, 32 tokens,
`INF_QWEN4_BATCH=1`, `INF_QWEN4_MTP_GPU_DRAFT=1`):
- `"The capital of Germany is"`: MTP **7.2 tok/s** (71.9% accepted) vs non-spec **20.0 tok/s**; greedy ids exact.
- `"The capital of France is"`: MTP **7.3 tok/s** (68.8% accepted) vs non-spec **19.9 tok/s**; greedy ids exact.
- `"The answer to 2+2 is"`: MTP **6.6 tok/s** (61.1% accepted) vs non-spec **15.6 tok/s**; greedy ids exact.

Improvement from round 13 (1.8 tok/s) to round 37 (6.6–7.3 tok/s) is ~4×,
with exact greedy parity, but the speed gate (>non-spec) is still ~2.7× away.

Round 39 (`5c2119a`): disabled MTP adaptive draft-window growth by default
(`INF_MTP_ADAPTIVE=1` restores it), matching the RDNA2 dead-ends finding
(`cx/mtp-adaptive`: −7.01% on gfx1030). Greedy-exact A/B at 36 slots, 32
tokens: `"2+2"` 6.6 → **8.5 tok/s**, Germany 7.2 → **8.8**, France 7.3 → **8.9**.
**Still ~2× slower than our non-spec baseline (15.6–20.0 tok/s) and only 22%
of Strata's 37.9 tok/s.** Not a pass. The remaining work is architectural:
fused verify + device-resident checkpoints so accepted drafts are never
recomputed during rollback.

Round 41 (`INF_QWEN4_MTP` slot cap): requesting 41 cache slots with MTP
enabled starved the 515 MiB GPU MTP head (`vkAllocateMemory` failed → host
248k-logits head fallback: Germany **3.6 tok/s**). Capping MTP cache slots to
36 reserves headroom for the MTP head and restores **9.3 tok/s** on Germany
(100% acceptance, exact greedy ids). Plain end-user invocation (`--spec mtp
--mtp ... --spec-k 1`, default 32 slots, no env tuning) gives **6.0 tok/s**
vs non-spec 20.0 tok/s. Still far short of Strata's 37.9 tok/s.

## Honest assessment at round 50

Round 42 (`67a28fe`): skip `Q4SN` restore + replay on full acceptance
(verify already fed accepted drafts). Best verified tuning (36 slots,
`--spec-k 1`, `INF_QWEN4_BATCH=1`, `INF_QWEN4_MTP_GPU_DRAFT=1`,
`INF_QWEN4_CACHE_SLOTS=36`) with exact greedy parity: **12.4 / 12.2 / 10.4
tok/s** on Germany / France / `"2+2"` vs **20.0 / 19.9 / 15.6 tok/s**
non-spec and **37.9 tok/s** Strata on the same RX 6600M. That is ~7× faster
than our starting 1.8 tok/s host-draft MTP, but **fails the goal**: still
~1.6× slower than our own non-spec baseline and ~3× slower than Strata.

Why the remaining gap is structural, not a missing flag or tuning knob:
- k=1 emits ~2 tokens per round at the cost of **3 target compute steps**
  (verify `x0`, verify `x1`, feed `next` ≈ 150 ms) plus ~50 ms draft;
  non-spec does 2 target steps for 2 tokens (≈ 100 ms).
- Rejected rounds (~5–40%) still pay `Q4SN` restore (~40 ms host copy) plus
  replay of accepted drafts; device-resident snapshot attempts hung.
- Batched verify, GPU MoE, on-device argmax, verify-time snapshots, and
  next-token pipelining were all implemented and measured **slower or
  parity-broken** on this hardware (see `docs/IMPLEMENTATION.md`).

Passing the goal requires the Strata-style fused GPU path: verify both
drafted tokens in one GPU layer-major pass, compute target argmaxes on device
without 248k logits readback, and keep device-resident checkpoints so
accepted drafts are never recomputed. That is a large rewrite beyond the
opt-in `qwen4-mtp` work landed here. The feature stays opt-in/off by default.

## Round 54–56 update: device-resident Q4SN checkpoints landed

`d6fed3a` implemented `Qwen4Gpu::snapshot_dev`/`restore_dev`: all recurrent
state regions copied into a fixed 128 MiB device-local buffer in **one submit
on a dedicated command buffer**, with no host round-trip (~40 ms saved per
rejection rollback). `0e37afc` converted it to a slot vector (slot 0 =
pre-verify base, slot `i+1` = per-draft verify snapshot). Enabled by default
for MTP (`INF_QWEN4_MTP_DEV_SNAP=0` restores host snapshots).

Greedy-exact A/B at 36 slots, 32 tokens, k=1, tuned env:
- Germany: **12.2 → 13.9 tok/s**
- France: **12.2 → 13.8 tok/s**
- `"2+2"`: **10.4 → 11.6 tok/s**

`INF_QWEN4_MTP_VERIFY_SNAPS=1` (capture a device snapshot after every verify
step to skip rejection replay) is now greedy-exact with the slot vector, but
**slower** (9.9 vs 14.3 Germany, 8.8 vs 11.5 `"2+2"`): copying 63 MiB on
every round costs more than the ~10–40% rejection replays it saves; kept off.

**Still fails the goal:** 13.9 / 13.8 / 11.6 tok/s vs 20.0 / 19.9 / 15.6
non-spec and 37.9 Strata. The remaining gap is the host-orchestrated target
verify (3 target steps + 1 draft per ~2 emitted tokens) and 63 MiB Q4SN
state copies; beating non-spec requires a fused GPU verify+head pipeline.

## Round 58 update: lazy f32 expert cache

`5f06822` caches dequantized Q8_0 `blk.40` expert gate/up/down f32 rows
(`Mutex<HashMap<expert, (Arc<Vec<f32>>, ...)>>`) on first selection;
`matvec_f32_par` then runs on cached f32 rows. Steady-state `draft_ms` fell
from ~53 to ~32–36 ms for 2 drafts. Greedy-exact A/B at 36 slots, 32 tokens:
**14.6 / 14.7 / 11.9 tok/s** (Germany / France / `"2+2"`), 14.9 tok/s over
64 tokens on Germany. k=2 remains worse (10.9 tok/s over 64 tokens).

**Still fails the goal:** ~1.35× below our non-spec baseline (20.0 tok/s) and
~2.6× below Strata (37.9 tok/s). Steady-state per-round is now draft ~34 ms
+ verify ~85 ms (2 sequential target steps) + rest ~40 ms ≈ 160 ms per 3
tokens (~53 ms/token vs non-spec 50 ms/token); the remaining gap is cold
start, rejection rounds, and the extra draft/next-feed compute.

## Round 60–61 update: early-exit verify; long-run measurement

`c6156fa`: `verify_drafts_with_snaps` stops verifying the rejected suffix as
soon as `argmax(lg)` disagrees with the next drafted token (saves ~40 ms on
anchor-rejection rounds). Greedy-exact A/B over 64 tokens: Germany 15.2 →
**15.9 tok/s**, `"2+2"` 12.3 → **12.7 tok/s**.

Long-run 256-token Germany A/B (36 slots, k=1, tuned env, exact greedy ids):
MTP **17.3 tok/s** (95.5% accepted) vs non-spec **23.3 tok/s**. Non-spec
benefits more from warm GPU expert caching over long answers. **Still ~25%
below our own non-spec baseline and ~54% below Strata's 37.9 tok/s.**

Round 67 final 512-token Germany A/B (36 slots, k=1, tuned env, exact greedy
ids): MTP **15.4 tok/s** (92.7% accepted) vs non-spec **20.7 tok/s**; k=1
remains best (k=2 13.9, k=3 12.5 over 256 tokens). The ~25% gap persists on
long answers. Beating non-spec requires reducing target steps per emitted
token below 1 via a fused GPU verify+head pipeline; no incremental flag or
cache changes can do that.
