# Docs sweep for rounds 108-111 (QSA K/V f16 -> q8, GQA-shared experiment +
# sparse >2051 validation, Qwen4 prefix-reuse snapshots).

def rep(s, old, new, name=''):
    assert old in s, f'{name}: anchor not found: {old[:80]!r}'
    return s.replace(old, new, 1)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-107)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-111)', 'MUSE')
    s = rep(s,
            'QSA attention on GPU + one wait per token (round 107)**.',
            'QSA attention on GPU + one wait per token (round 107), QSA K/V f16/q8 history + sparse >2051 validation + Qwen4 prefix reuse (rounds 108-111)**.',
            'MUSE')
    s = rep(s, 'the round-96..107 sections below.', 'the round-96..111 sections below.', 'MUSE')
    s = rep(s, '## Why',
            'Rounds 108-111 shrink the QSA K/V history from f32 to f16 (340 MiB at\nctx 16384) and q8_0 (200 MiB, cache 90 -> 87 slots; @32k 400 MiB/82 slots vs\n59), validate the sparse path end-to-end on a 2058-token prompt (host f32,\nf16, q8 and GQA all produce identical greedy ids), implement a GQA-shared\nattention kernel (correct, but slower on RX 6600M -> env opt-in only), and add\nfull-state snapshots for Qwen4 so chat/serve reuse prompt prefixes\n(`cached_tokens` 17/17 on repeats, 64/90 on a long-prefix turn).\n\n## Why', 'MUSE')
    s = rep(s, '6. **Qwen4 / other engines**: **round 107:',
            '6. **Qwen4 / other engines**: **round 111: QSA K/V f16 -> q8 history, sparse >2051 validated, prefix reuse.** '
            'Round 108: QSA K/V history packed half2 (f16), 660 -> 340 MiB @16k, cache 76 -> 83 slots, logits drift ~1.3e-4, ids exact. '
            'Round 109: q8_0 K/V (per-32 block: f32 scale + 32 int8), 200 MiB @16k / 400 MiB @32k, cache 87/82 slots; '
            '`INF_QWEN4_QSA_KV=f16` keeps the near-lossless layout; greedy ids exact, q8 logits drift ~0.02-0.03 (short) / ~0.4 (2058-token prefill, ids exact). '
            'Round 110: GQA-shared 2-WG attention kernel (8 query heads share shared-decoded K/V, online softmax) validated <=3.7e-7 vs 16-WG but slower at every tested n on RX 6600M (2 CUs, barriers; 16-WG q8 K/V already L2/L1-served) -> default off, `INF_QWEN4_QSA_GQA=1/auto` opt-in; '
            'sparse >2051 end-to-end 2058-token prompt: host f32 prefill 127.3s/decode 96.5ms vs GPU q8 60.5s/35.5ms, identical greedy ids. '
            'Round 111: Qwen4 full-state snapshots (Q4SN: GDN conv/delta 30 layers, PLE hist, QSA K/V 0..pos + pooled blocks + raw ring, tokens); '
            'Session no longer forces Qwen4 replay; serve identical prompt cached 17/17 (315 vs 1199 ms), turn2 cached 13/40, long-prefix cached 64/90 with content identical to fresh replay; '
            'save ~40ms/restore ~15ms, snapshot ~67 MiB at short prefix. '
            'Round 107: QSA attention on GPU', 'MUSE')
    add = '''## Rounds 108-111: QSA K/V f16/q8, sparse validation, Qwen4 prefix reuse

- **Round 108 (QSA K/V f16):** K/V history packed as half2 (2 values/u32 word)
  in `qsa_prep`/`qsa_attend`; indexer pool stays f32. State 660 -> 340 MiB at
  ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 slots at ctx 32768 (was
  1320/59). Greedy ids exact 8/24/48-gen + 30-token prompt; logits drift
  ~1.3e-4 (f16 storage); bench dense 1.2e-4 / sparse 2.4e-7; 48-gen 32.8-32.9
  vs host 34.3 ms.
- **Round 109 (QSA K/V q8_0):** default history is 8 blocks of 32 values per
  KV head row; each block = f32 scale + 32 signed int8 (9 words, 1.125 B/val).
  State 200 MiB @16k (cache 87), 400 MiB @32k (cache 82). `INF_QWEN4_QSA_KV=f16`
  restores the round-108 layout. Greedy ids exact 8/24/48-gen and 30-token
  prompt; logits drift -0.02..-0.03 short context, up to ~0.4 at 2058-token
  prefill (recurrent/MoE amplification; ids identical). Bench dense 9.7e-4,
  sparse 2100 6.4e-7. 48-gen 33.0-33.2 vs host 34.2-34.5 ms.
- **Round 110 (GQA-shared attention + sparse end-to-end):** `qsa_attend_gqa`
  (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online softmax) matches the
  16-WG kernel to <=3.7e-7 on dense n=600 and 8.4e-7 sparse vs CPU, but is
  slower: 2.82 vs 2.33 ms at n_sel 2041 (host-visible bench), 39.8 vs 35.5 ms
  decode at 2058 tokens. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto`
  opts in. 2058-token prompt: host f32 QSA prefill 127.3 s / decode 96.5 ms;
  GPU q8 60.5 s / 35.5 ms; f16 62.6 s / 37.4 ms; GQA 64.9 s / 39.8 ms; all
  produce greedy ids `[561,6511,314,9338,369,11751,13,561]`; raw logits differ
  by 0.1-0.5 across the four (long-prefix sensitivity), q8 vs host 0.38.
- **Round 111 (Qwen4 prefix reuse):** `Q4SN` v1 snapshots in `Qwen4Gpu`:
  GDN conv (2.9 MiB) + delta (30 x 2 MiB) state per recurrent layer, PLE conv
  history, QSA K/V cells `0..pos`, completed pooled blocks + 4-cell raw ring
  per QSA layer, tokens. `Runner`/`Session` snapshot hooks; removed the Qwen4
  `reuse=0` special case. Save ~40 ms / restore ~15 ms (16 MiB staged copies);
  ~67 MiB at short prefixes, ~270 MiB at full 16k. Serve: identical prompt
  full reuse (`cached_tokens=17`, prompt 0 ms, 315 vs 1199 ms total, same
  content); turn2 `cached_tokens=13/40` (1264 vs 2057 ms, same content);
  long-prefix turn `cached_tokens=64/90` (1060 vs 3400 ms, `Rome.` identical).
  Host-fallback modes keep full replay (`supports_state_snapshot()==false`).

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    return s

if 'rounds 95-111' not in open('docs/MUSE_LAYER_OFFLOAD.md', encoding='utf-8').read():
    rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 107 done:'
    new = '''Status: **round 111 done: QSA K/V f16/q8 history, sparse >2051 validation, Qwen4 prefix-reuse snapshots.** Rounds 108-111: K/V history packed half2 (`qsa_prep`/`qsa_attend`; 660->340 MiB @16k, cache 76->83) then q8_0 (per-32 block f32 scale + 32 int8; 200 MiB @16k / 400 @32k, cache 87/82; `INF_QWEN4_QSA_KV=f16` near-lossless mode); greedy ids exact (8/24/48-gen, 30-token prompt), q8 logits drift ~0.02-0.03 short / ~0.4 at 2058-token prefill; `qsa_attend_gqa` 2-WG shared-K/V kernel validated <=3.7e-7 vs 16-WG but slower on RX 6600M (env opt-in, default 16-WG); 2058-token sparse end-to-end: host f32 vs GPU f16/q8/GQA identical greedy ids, GPU q8 35.5 ms/step vs host 96.5 ms, prefill 60.5 vs 127.3 s; Qwen4 `Q4SN` full-state snapshots (GDN conv/delta, PLE hist, QSA K/V 0..pos + pooled + raw ring, tokens) + Session prefix reuse: identical prompt cached 17/17 (315 vs 1199 ms), long-prefix turn cached 64/90 (1060 vs 3400 ms, same content), save ~40 ms/restore ~15 ms. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. Status: **round 107 done:'''
    s = rep(s, old, new, 'M6')
    oldb = '- Round 107: QSA attention on GPU + one host wait per token.'
    bullet = '''- Round 111: Qwen4 prompt-prefix reuse via full-state snapshots.
  - `Q4SN` v1 in `qwen4_gpu.rs`: 16-word header (magic/version/pos/tokens/layers/qsa_n/ctx/kvw/fmt/maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), token ids, then device regions: GDN conv + delta per recurrent layer (30 layers; 60 MiB delta + 2.9 MiB conv), PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks `0..pos/4` + full 4-cell raw ring per QSA layer. Staged copies via a reusable 16 MiB host-cached buffer; restore writes + transfer->compute barrier; layout/ctx/fmt/bytes validated.
  - `qwen4_cpu.rs`: `supports_state_snapshot`, `snapshot_state`, `restore_state`, `prefill_with_snapshots`; `runner.rs` Qwen4 arms; `session.rs` removed `Qwen4 => reuse = 0`. Snapshot support only when GPU MoE + GPU QSA state active; host fallback modes keep full replay.
  - Cost/validation: snapshot ~66.4-67.4 MiB at pos 17/64/93; save ~40 ms (16 MiB staging; 56 ms at 2 MiB), restore ~15 ms. `serve` (ctx 4096, q8, temp 0): identical prompt -> restore prefill snapshot pos 17, `cached_tokens=17`, prompt 0 ms, total 315 vs 1199 ms, same content; turn2 (17-token prompt) -> restore pos 13, `cached_tokens=13/40`, total 1264 vs fresh 2057 ms, same `"The capital of Germany is **Berlin**."`; long-prefix (68-token prompt) -> restore pos 64 (QSA K/V + 16 pooled blocks + raw ring + GDN), `cached_tokens=64/90`, total 1060 vs fresh 3400 ms, `"Rome."` identical. Logits/ids unchanged: 17.572979/16.172733/16.088610, 48-gen 32.5 ms, prompt 284.4 ms.
  - Limits: multi-turn cached tokens stop at the assistant-header boundary when re-tokenized assistant text differs from generated ids (identical prompts get full reuse); GDN snapshot dominates size/time (~63 MiB, ~40 ms); ~270 MiB per 16k snapshot; host RAM for snapshot store.
- Round 110: GQA-shared long-context attention experiment + sparse >2051 end-to-end.
  - `shaders/qsa_attend_gqa.comp` (grid 2, local 256, forced wave32 -> 8 subgroups/heads per KV head, shared-decoded `s_k`/`s_v`, online softmax; q8 only), `qsa_attend_gqa` kernel, `gqa_set`, `qsa_use_gqa` (`INF_QWEN4_QSA_GQA=1/auto`; default off).
  - Validation: dense kernel-vs-kernel n=100/300/600 <=3.7e-7; sparse 2100 GQA 8.4e-7 vs CPU (16-WG 6.4e-7); short forced GQA == 16-WG logits. Slower: bench n_sel 2041 16-WG 2.33 ms vs GQA 2.82 ms; decode at 603 tokens 35.1 vs 35.8 ms; at 2058 35.5 vs 39.8 ms (2 WGs = 2 CUs, 2 barriers/cell; 16-WG q8 K/V already L2/L1-served).
  - Sparse end-to-end 2058-token prompt (ctx 4096): host f32 127.3 s/96.5 ms, q8 16-WG 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, q8 GQA 64.9 s/39.8 ms; greedy ids identical `[561,6511,314,9338,369,11751,13,561]`; raw logits differ 0.1-0.5 across these (long-prefix/MoE sensitivity; q8 vs host 0.38). Bench `qsa_gpu_bench` extended with kernel cross-check + dual-kernel timing.
- Round 109: QSA K/V history q8_0 at write time (f16 selectable).
  - `qsa_prep`/`qsa_attend`: K/V row = 8 blocks x (f32 scale + 32 int8) = 72 words; cell 144 words (576 B per K/V buffer); indexer pool f32. `shaders/qsa_prep_f16.comp`/`qsa_attend_f16.comp` + `qsa_prep_f16`/`qsa_attend_f16` kernels; `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects f16 layout/buffers; `prepare_qsa` logs format.
  - State: ctx 16384 200 MiB/cache 87 slots (f16 340/83); ctx 32768 400 MiB/cache 82 (f16 680/75). Logits q8 17.572979/16.172733/16.088610 vs f32 17.591297/16.203794/16.121712 (-0.018/-0.031/-0.033); f16 17.591164/16.203777/16.121567 (~1.3e-4). Greedy ids exact 8/24/48-gen and 30-token prompt; bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms.
- Round 108: QSA K/V history f16 at write time.
  - `qsa_prep`/`qsa_attend`: K/V history as packed half2 words (`s_k[512]` raw normalized + `s_kfin`; pack after RoPE); indexer pool/tmp f32. State 660 -> 340 MiB @16k (cache 76 -> 83), @32k 680 MiB/cache 75 (was 1320/59); `qsa_gpu_bench` validates over f16-rounded history (IEEE helpers).
  - Correctness: dense 8 tokens 1.20e-4, sparse 2100 2.38e-7; greedy ids 8/24/48-gen exact (`gpu==host` 48) and 30-token prompt identical; logits 17.591164/16.203777/16.121567 vs f32 17.591297/16.203794/16.121712. 48-gen 32.8-32.9 vs host 34.3 ms.
- Round 107: QSA attention on GPU + one wait per token.'''
    s = rep(s, oldb, bullet, 'M6')
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.112 Round 108: QSA K/V history f16 at write time
K/V history packed half2 (one u32 word = 2 values); indexer pool stays f32.
State 660 -> 340 MiB at ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 slots at
ctx 32768 (was 1320/59). Greedy ids exact (8/24/48-gen, 30-token prompt);
f16 rounding drift ~1.3e-4 logits; bench dense 1.2e-4 / sparse 2.4e-7; 48-gen
32.8-32.9 vs host 34.3 ms.

### 2.113 Round 109: QSA K/V history q8_0 at write time
Per-KV-head row: 8 blocks of 32 values, each block = f32 scale + 32 signed int8
(9 words, 1.125 B/value); cell 144 words; K/V buffers 200 MiB total at ctx
16384 (cache 87 slots), 400 MiB/82 slots at 32768. `INF_QWEN4_QSA_KV=f16`
selects the round-108 near-lossless f16 layout. Greedy ids exact; q8 logits
drift -0.018/-0.031/-0.033 short context (up to ~0.4 at 2058-token prefill,
ids identical); bench dense 9.7e-4, sparse 6.4e-7; 33.0-33.2 vs host 34.2-34.5
ms.

### 2.114 Round 110: GQA-shared attention experiment + sparse >2051 end-to-end
`qsa_attend_gqa` (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online
softmax) matches the 16-WG kernel to <=3.7e-7 (dense n=600) and 8.4e-7 sparse
vs CPU, but is slower on RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs
35.5 ms decode at 2058 tokens): only 2 CUs + 2 barriers/cell, while 16-WG q8
K/V is already L1/L2-served. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto`
opts in. 2058-token prompt (ctx 4096): host f32 QSA 127.3 s prefill / 96.5 ms
decode; GPU q8 60.5 s / 35.5 ms; f16 62.6 s / 37.4 ms; GQA 64.9 s / 39.8 ms;
all greedy ids `[561,6511,314,9338,369,11751,13,561]`. Raw logits differ
0.1-0.5 across these runs (long-prefix/MoE near-tie sensitivity; q8 vs host
f32 0.38) while ids agree.

### 2.115 Round 111: Qwen4 prompt-prefix reuse via full-state snapshots
`Q4SN` v1: GDN conv + delta per recurrent layer (30 x 2 MiB delta + 2.9 MiB
conv), PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks +
4-cell raw ring per QSA layer, tokens; 16 MiB staged copies. `Runner`/`Session`
snapshot hooks; Qwen4 `reuse=0` special case removed. Snapshot ~67 MiB at
short prefixes (~270 MiB at full 16k); save ~40 ms, restore ~15 ms.
Validation (serve, ctx 4096, q8, temp 0): identical prompt full reuse
(`cached_tokens=17`, prompt 0 ms, 315 vs 1199 ms, same content); turn2
`cached_tokens=13/40` (1264 vs fresh 2057 ms, same "Berlin" answer); long
prefix `cached_tokens=64/90` (1060 vs 3400 ms, "Rome." identical). Host
fallback modes keep full replay.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = s.replace('rounds 70-107', 'rounds 70-111')
    s = s.replace('rounds 95-107', 'rounds 95-111')
    s = s.replace('M6 sections 2.74-2.111', 'M6 sections 2.74-2.115')
    old = 'Round 107 (QSA attention on GPU + one wait per token; ids exact, logits ~4e-6):'
    new = '''Round 111 (Qwen4 prompt-prefix reuse via full-state snapshots; `cached_tokens`
17/17, 64/90, same content):
`Q4SN` v1 in `qwen4_gpu.rs`/`qwen4_cpu.rs`: header + tokens + GDN conv/delta
per recurrent layer (30 x 2 MiB delta + 2.9 MiB conv) + PLE conv history +
QSA K/V cells `0..pos` + completed pooled blocks + 4-cell raw ring per QSA
layer; 16 MiB host-cached staging. `Runner`/`Session` snapshot hooks (removed
Qwen4 `reuse=0`); support only when GPU MoE + GPU QSA state active (host
fallback modes replay). Save ~40 ms / restore ~15 ms; snapshot ~67 MiB short
prefix (~270 MiB at 16k). Serve (ctx 4096, q8, temp 0): identical prompt ->
`cached_tokens=17`, prompt 0 ms, total 315 vs 1199 ms, same content; turn2 ->
`cached_tokens=13/40`, 1264 vs fresh 2057 ms, same `"Berlin"` answer;
long-prefix -> `cached_tokens=64/90`, 1060 vs 3400 ms, `"Rome."` identical.
Logits/ids unchanged. Limits: re-tokenized assistant text stops LCP at the
header boundary; GDN state dominates snapshot size/time. M6 §2.115,
`round111_handoff.md`.

Round 110 (GQA-shared attention experiment + sparse >2051 end-to-end):
`shaders/qsa_attend_gqa.comp` (2 WGs, 8 wave32 subgroups, shared-decoded K/V,
online softmax, q8 only) + `qsa_attend_gqa` kernel / `gqa_set` /
`INF_QWEN4_QSA_GQA=1|auto` (default off: 16-WG is faster on RX 6600M). Kernel
cross-check <=3.7e-7 dense n=600, 8.4e-7 sparse vs CPU; slower at every tested
n (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058 tokens).
2058-token prompt (ctx 4096): host f32 QSA 127.3 s/96.5 ms, GPU q8 60.5 s/
35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; greedy ids identical
`[561,6511,314,9338,369,11751,13,561]`; raw logits 0.1-0.5 apart (long-prefix
sensitivity). M6 §2.114, `round110_handoff.md`.

Round 109 (QSA K/V history q8_0; f16 selectable):
K/V row = 8 blocks x (f32 scale + 32 signed int8) = 72 words; cell 144 words
(576 B/buffer); `qsa_prep`/`qsa_attend`; f16 variants kept as
`qsa_prep_f16.comp`/`qsa_attend_f16.comp`, `INF_QWEN4_QSA_KV=f16` (near
lossless). State 200 MiB @16k / 400 @32k, cache 87/82 slots (was 340/83 and
680/75 f16; 660/76 and 1320/59 f32). Greedy ids exact (8/24/48-gen, 30-token
prompt); q8 logits -0.018/-0.031/-0.033 vs f32 short context; bench dense
9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms. M6 §2.113,
`round109_handoff.md`.

Round 108 (QSA K/V history f16 at write time):
K/V history packed half2; indexer pool f32. State 660 -> 340 MiB @16k (cache
76 -> 83 slots), 680 MiB/75 @32k; logits drift ~1.3e-4; greedy ids exact
(8/24/48-gen; 30-token prompt); bench dense 1.20e-4, sparse 2.38e-7; 48-gen
32.8-32.9 vs host 34.3 ms. M6 §2.112, `round108_handoff.md`.

Round 107 (QSA attention on GPU + one wait per token; ids exact, logits ~4e-6):'''
    s = rep(s, old, new, 'README')
    old = '- **Qwen4 QSA attention on GPU + one wait per token (round 107)**: QSA'
    new = '''- **Qwen4 prefix reuse + QSA K/V f16/q8 + sparse/GQA validation (rounds 108-111)**:
  QSA K/V history f16 (340 MiB @16k) -> q8_0 (200 MiB @16k, 400 @32k; cache
  87/82 slots); `INF_QWEN4_QSA_KV=f16` near-lossless mode; GQA-shared kernel
  validated but slower (env opt-in); 2058-token sparse end-to-end ids identical
  (GPU q8 35.5 vs host 96.5 ms/step); Qwen4 `Q4SN` full-state snapshots +
  Session prefix reuse (`cached_tokens` 17/17, 13/40, 64/90; same content;
  save ~40 ms/restore ~15 ms). `docs/MUSE_LAYER_OFFLOAD.md` (rounds 108-111),
  M6 §2.112-2.115 / `round108..111_handoff.md`.

- **Qwen4 QSA attention on GPU + one wait per token (round 107)**: QSA'''
    s = rep(s, old, new, 'README')
    s = s.replace('M6 §2.111 / `tools/ref/round107_handoff.md`.',
                  'M6 §2.115 / `tools/ref/round111_handoff.md` (also round108-110 handoffs).')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-107)', '# Stretch objective status (rounds 1-111)', 'S')
    s = rep(s, 'M6_RESULTS 2.29-2.111', 'M6_RESULTS 2.29-2.115', 'S')
    s = rep(s, 'README rounds 1-68 + 70-107', 'README rounds 1-68 + 70-111', 'S')
    s = rep(s, '| Layer offload (rounds 95-107) |', '| Layer offload (rounds 95-111) |', 'S')
    s = rep(s, 'Qwen4 DLD/MTP. |',
            'Rounds 108-111: QSA K/V history f16 (340 MiB @16k, cache 83) -> q8_0 (200 MiB @16k / 400 @32k, cache 87/82; `INF_QWEN4_QSA_KV=f16` near-lossless); greedy ids exact, q8 logits drift ~0.02-0.03 short / ~0.4 at 2058-token prefill; GQA-shared 2-WG kernel correct but slower (env opt-in); 2058-token sparse end-to-end identical ids across host f32/f16/q8/GQA (GPU q8 35.5 vs host 96.5 ms/step, 60.5 vs 127.3 s prefill); Qwen4 `Q4SN` full-state snapshots + Session prefix reuse (`cached_tokens` 17/17, 13/40, 64/90; same content; save ~40 ms/restore ~15 ms, ~67 MiB short prefix). Qwen4 DLD/MTP. |', 'S')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    return s.rstrip() + '''

- **ADR-45 — QSA K/V history f16 then q8_0 (rounds 108-109).** K/V history is
  no longer f32. Round 108 packed half2 (one u32 word = 2 values): 660 -> 340
  MiB at ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 @32k; greedy ids exact,
  logits drift ~1.3e-4. Round 109 made q8_0 the default: per KV head row 8
  blocks of 32 values, each block = f32 scale + 32 signed int8 (9 words,
  1.125 B/value), cell 144 words; state 200 MiB @16k (cache 87) / 400 MiB @32k
  (cache 82). `INF_QWEN4_QSA_KV=f16` selects the f16 shaders/buffers
  (`qsa_prep_f16`, `qsa_attend_f16`); `prepare_qsa` logs the format. Accuracy:
  greedy ids exact 8/24/48-gen and 30-token prompt; q8 logits drift
  -0.018/-0.031/-0.033 short context (up to ~0.4 at 2058-token prefill, ids
  identical); f16 ~1.3e-4; host fallback bit-exact. Bench dense 9.7e-4 (q8) /
  1.2e-4 (f16), sparse 6.4e-7 / 2.4e-7.
- **ADR-46 — GQA-shared attention: validated but not enabled (round 110).**
  `qsa_attend_gqa` (grid 2, local 256, forced wave32 => 8 subgroups/heads per
  KV head, shared-decoded `s_k`/`s_v`, online softmax, q8 only) matches 16-WG
  to <=3.7e-7 dense n=600 / 8.4e-7 sparse vs CPU, but is slower on RX 6600M
  (2 CUs + 2 barriers/cell; 16-WG q8 K/V already served by L1/L2/Infinity
  cache): 2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058
  tokens. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto` opts in. Sparse
  >2051 validated end-to-end on a 2058-token prompt: host f32 127.3 s/96.5 ms,
  GPU q8 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical
  greedy ids `[561,6511,314,9338,369,11751,13,561]`; raw logits differ
  0.1-0.5 across runs (long-prefix/MoE near-tie sensitivity).
- **ADR-47 — Qwen4 prompt-prefix reuse via full-state snapshots (round 111).**
  `Q4SN` v1 serializes: 16-word header (magic/version/pos/tokens/layers/qsa_n/
  ctx/kvw/fmt/maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), tokens, GDN
  conv + delta per recurrent layer (30 layers: 2.9 MiB conv + 60 MiB delta),
  PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks + 4-cell
  raw ring per QSA layer. Staged copies via reusable 16 MiB host-cached buffer;
  restore writes + transfer->compute barrier; layout validated. `Qwen4Cpu`/
  `Runner` snapshot hooks; `Session` no longer forces `reuse=0`. Save ~40 ms /
  restore ~15 ms; ~67 MiB short prefix, ~270 MiB at full 16k. Serve: identical
  prompt `cached_tokens=17` (315 vs 1199 ms), turn2 13/40 (1264 vs 2057 ms),
  long-prefix 64/90 (1060 vs 3400 ms), content identical to fresh replay.
  Host fallback modes keep full replay (`supports_state_snapshot()==false`).
  Limits: re-tokenized assistant text stops LCP at header boundary; GDN state
  dominates snapshot size/time; snapshot store in host RAM.
'''
rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-107,', '## 4b. Example: muse-glimmer (rounds 70-111,', 'EF')
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.111 / `round107_handoff.md`.'
    add = old + '''
- Rounds 108-111: QSA K/V history f16 (340 MiB @16k, cache 83) then q8_0
  (200 MiB @16k / 400 @32k, cache 87/82; `INF_QWEN4_QSA_KV=f16` near-lossless);
  GQA-shared 2-WG attention kernel correct (<=3.7e-7) but slower -> env
  opt-in; 2058-token sparse end-to-end (host f32 127.3 s/96.5 ms, GPU q8
  60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical greedy
  ids; raw logits 0.1-0.5 apart from long-prefix sensitivity); Qwen4 `Q4SN`
  full-state snapshots (GDN conv/delta, PLE hist, QSA K/V 0..pos + pooled +
  raw ring, tokens) + Session prefix reuse (identical prompt 17/17, turn2
  13/40, long-prefix 64/90; ~40 ms save/~15 ms restore; ~67 MiB short prefix).
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.112-2.115 / `round108..111_handoff.md`.'''
    s = rep(s, old, add, 'EF')
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    return s.rstrip() + '''

## Round 108: QSA K/V f16 at write time (ids exact, logits ~1.3e-4)
- K/V history packed half2; state 660 -> 340 MiB @16k (cache 76 -> 83 slots),
  680 MiB/75 @32k (was 1320/59).
- Greedy ids exact 8/24/48-gen + 30-token prompt; logits 17.591164/
  16.203777/16.121567 vs f32 17.591297/16.203794/16.121712; bench dense
  1.20e-4, sparse 2100 2.38e-7; 48-gen 32.8-32.9 vs host 34.3 ms.
- `INF_QWEN4_HOST_QSA=1`/`INF_QWEN4_HOST_MOE=1` unchanged.

## Round 109: QSA K/V q8_0 at write time (ids exact, logits ~0.02-0.03)
- Per-32 block: f32 scale + 32 int8; state 200 MiB @16k (cache 87) / 400 @32k
  (cache 82); `INF_QWEN4_QSA_KV=f16` restores the f16 layout.
- Greedy ids exact 8/24/48-gen + 30-token prompt; q8 logits 17.572979/
  16.172733/16.088610 vs f32 17.591297/16.203794/16.121712; f16 17.591164/
  16.203777/16.121567. Bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2
  vs host 34.2-34.5 ms.

## Round 110: GQA-shared attention experiment + sparse >2051 end-to-end
- `qsa_attend_gqa` (2 WGs, 8 subgroups, shared-decoded K/V, online softmax)
  matches 16-WG to <=3.7e-7 (dense n=600) / 8.4e-7 sparse vs CPU; slower on
  RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058
  tokens) -> default off, `INF_QWEN4_QSA_GQA=1|auto` opt-in.
- 2058-token prompt (ctx 4096): host f32 QSA prefill 127.3 s / decode 96.5 ms,
  logits 23.273930/16.921879/14.006200; GPU q8 60.5 s / 35.5 ms, logits
  23.651573/17.039284/14.279766; f16 62.6 s / 37.4 ms, logits 23.333849/
  17.255909/14.505426; q8 GQA 64.9 s / 39.8 ms, logits 23.693226/17.195621/
  14.662106. All greedy ids `[561,6511,314,9338,369,11751,13,561]`.
  Long-prefix raw-logit sensitivity 0.1-0.5 (q8 vs host 0.38); greedy ids
  agree. Use f16/host when a long-context near-tie matters.

## Round 111: Qwen4 prefix reuse via full-state snapshots
- `Q4SN` v1: GDN conv/delta per recurrent layer, PLE hist, QSA K/V 0..pos +
  pooled blocks + raw ring, tokens; 16 MiB staged copies; save ~40 ms / restore
  ~15 ms; ~67 MiB short prefix (~270 MiB @16k).
- Serve (ctx 4096, q8, temp 0): identical prompt `cached_tokens=17`, prompt
  0 ms, total 315 vs 1199 ms, same content; turn2 `cached_tokens=13/40`,
  1264 vs fresh 2057 ms, same `"The capital of Germany is **Berlin**."`;
  long-prefix (68-token prompt) `cached_tokens=64/90`, 1060 vs fresh 3400 ms,
  `"Rome."` identical (`reuse==fresh: True`).
- Short logits/ids unchanged: 17.572979/16.172733/16.088610; 48-gen 32.5 ms,
  prompt 284.4 ms. Host-fallback modes keep full replay.
'''
rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 108 (QSA K/V f16; M6 2.112).** K/V history packed half2 in `qsa_prep`/`qsa_attend`; indexer pool f32; state 660->340 MiB @16k (cache 76->83), 680 MiB/75 @32k; ids exact 8/24/48-gen + 30-token prompt; f16 logits drift ~1.3e-4; bench dense 1.20e-4/sparse 2.38e-7; 48-gen 32.8-32.9 vs host 34.3 ms. `round108_handoff.md`.

**Round 109 (QSA K/V q8_0; M6 2.113).** Default K/V history q8_0: per-32 block f32 scale + 32 int8; state 200 MiB @16k (cache 87), 400 MiB @32k (cache 82); `INF_QWEN4_QSA_KV=f16` keeps the f16 layout (`qsa_prep_f16`/`qsa_attend_f16`). Greedy ids exact 8/24/48-gen + 30-token prompt; q8 logits 17.572979/16.172733/16.088610 (-0.018/-0.031/-0.033 vs f32 short; up to ~0.4 at 2058-token prefill, ids identical); f16 17.591164/16.203777/16.121567; bench dense 9.68e-4/sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms. `round109_handoff.md`.

**Round 110 (GQA-shared attention + sparse >2051 end-to-end; M6 2.114).** `qsa_attend_gqa` (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online softmax) validated <=3.7e-7 vs 16-WG (dense n=600), 8.4e-7 sparse vs CPU, but slower on RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms at 2058 tokens) -> default 16-WG, `INF_QWEN4_QSA_GQA=1|auto` opt-in. 2058-token prompt: host f32 QSA 127.3 s/96.5 ms; GPU q8 60.5 s/35.5 ms; f16 62.6 s/37.4 ms; GQA 64.9 s/39.8 ms; greedy ids identical `[561,6511,314,9338,369,11751,13,561]`; raw logits 0.1-0.5 apart (long-prefix sensitivity; q8 vs host 0.38). `round110_handoff.md`.

**Round 111 (Qwen4 prefix reuse; M6 2.115).** `Q4SN` v1 snapshots: GDN conv/delta per recurrent layer (30 x 2 MiB delta), PLE hist, QSA K/V 0..pos + pooled blocks + raw ring, tokens; 16 MiB staged copies; save ~40 ms/restore ~15 ms; ~67 MiB short prefix (~270 MiB @16k); `Runner`/`Session` hooks, Qwen4 `reuse=0` removed. Serve: identical prompt `cached_tokens=17` (315 vs 1199 ms, same content), turn2 13/40 (1264 vs 2057 ms), long-prefix 64/90 (1060 vs 3400 ms, `Rome.` identical). Logits/ids unchanged; host fallback modes keep full replay. `round111_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Rounds 108-111 (M6 2.112-2.115).** `shaders/qsa_prep.comp`/`qsa_attend.comp` K/V f16 -> q8_0 histories (`qsa_prep_f16`/`qsa_attend_f16` env-selectable), `qsa_attend_gqa` experiment, `qsa_gpu_bench` cross-checks, `Qwen4Gpu::snapshot_state`/`restore_state` (`Q4SN`), `Qwen4Cpu` snapshot hooks, `Runner`/`Session` prefix reuse. QSA state 660 -> 340 -> 200 MiB @16k; cache 76 -> 83 -> 87 slots; 2058-token sparse validated; prefix reuse 17/17, 13/40, 64/90.
'''),
    ('docs/m6_validation.txt', '''

Rounds 108-111 (QSA K/V f16 -> q8, GQA-shared experiment + sparse validation, prefix reuse)
- Round 108: K/V history packed half2; state 660->340 MiB @16k (cache 76->83), 680 MiB/75 @32k; ids exact; logits 17.591164/16.203777/16.121567; bench dense 1.20e-4, sparse 2.38e-7; 48-gen 32.8-32.9 vs host 34.3 ms.
- Round 109: q8_0 K/V (per-32: f32 scale + 32 int8, 9 words/block); state 200 MiB @16k (cache 87), 400 @32k (cache 82); `INF_QWEN4_QSA_KV=f16`; ids exact; q8 logits 17.572979/16.172733/16.088610 short (-0.018/-0.031/-0.033), up to ~0.4 at 2058-token prefill with identical ids; bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms.
- Round 110: `qsa_attend_gqa` 2-WG shared-decode online-softmax: kernel diff <=3.7e-7 dense n=600, 8.4e-7 sparse vs CPU; slower (2.82 vs 2.33 ms @n_sel 2041; 39.8 vs 35.5 ms decode @2058); default off (`INF_QWEN4_QSA_GQA=1|auto`). 2058-token prompt: host f32 127.3 s/96.5 ms; q8 60.5 s/35.5 ms; f16 62.6 s/37.4 ms; GQA 64.9 s/39.8 ms; ids identical `[561,6511,314,9338,369,11751,13,561]`; logits differ 0.1-0.5 (long-prefix/MoE near-tie sensitivity).
- Round 111: `Q4SN` snapshots: GDN conv/delta (30 x 2 MiB + 2.9 MiB), PLE hist, QSA K/V 0..pos + pooled blocks + raw ring, tokens; save ~40 ms/restore ~15 ms (16 MiB staging); ~67 MiB short prefix (~270 MiB @16k). Serve: identical prompt `cached_tokens=17` (315 vs 1199 ms), turn2 13/40 (1264 vs 2057 ms, same `"Berlin"` answer), long-prefix 64/90 (1060 vs 3400 ms, `"Rome."` identical). Logits/ids unchanged (17.572979/16.172733/16.088610; 48-gen 32.5 ms).
- Tests: cargo test --release --workspace green (engine 45 + 13 ignored at the time; later +1 ignored snapshot test, gguf 7, model 1, serve 6, tokenizer 2).
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'INF_QWEN4_HOST_QSA fallback); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = ('INF_QWEN4_HOST_QSA fallback); rounds 108-111: QSA K/V history f16 then q8_0 (660->340->200 MiB @16k, cache 76->83->87 slots; INF_QWEN4_QSA_KV=f16 near-lossless; q8 logits drift ~0.03 short / ~0.4 at 2k prefill with exact ids), GQA-shared 2-WG kernel validated <=3.7e-7 but slower (env opt-in), 2058-token sparse end-to-end identical ids (GPU q8 35.5 vs host 96.5 ms/step), Qwen4 Q4SN full-state snapshots + Session prefix reuse (cached_tokens 17/17, 13/40, 64/90; ~40 ms save/~15 ms restore); see docs/MUSE_LAYER_OFFLOAD.md" },')
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r108-111 docs updated')
