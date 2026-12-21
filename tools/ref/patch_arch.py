p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
old='''- Rollback for a future speculative verifier is trivial: KV is position-addressed,
  so rejecting drafted tokens is `set_pos(pos + accepted)` + truncating `kv_tokens`.'''
new='''- Rollback for the speculative verifier (round 24, implemented): KV is position-
  addressed, so rejecting drafted tokens is `set_pos(pos + accepted)` + truncating
  `kv_tokens` and re-feeding the replacement token; see 6.5.'''
assert old in t
t=t.replace(old,new,1)
marker='## 7. KV cache and attention'
spec='''### 6.5 Speculative decoding (round 24; opt-in, greedy only)

For greedy decoding (`SamplingParams::is_greedy`) and `--spec prompt` or
`--spec draft`, the loop maintains the invariant: target and draft KV contain
the same token sequence `kv_tokens` = prompt + emitted tokens fed so far, and the
target `logits` predict the next token. Prompt lookup proposes up to k tokens by
copying the continuation of the most recent earlier `ngram` match in
`history`; draft mode proposes k tokens by greedy decoding a dense draft model
(Qwen3-0.6B) whose KV is kept in lockstep (prefill suffix after LCP reuse,
accepted-token feed, rollback `set_pos`). `Runner::verify_drafts(d[0..k])` runs
one target forward pass over the block: dense uses `rmsnorm(count=m)` + batched
lm_head GEMM into `[8][vocab]` capture buffers; MoE forces the sequential
grouped chunk path (`prefill_grouped_chunk` / `_ernie`) with the same batched
head, so all draft positions share expert loads. With existing logits L0 and
captured Ld[i] (after d[i]), the first mismatch r compares argmax(L0/Ld[i-1])
with d[i]; emitted = d[0..r] + target token (replacement, or bonus token when
r == k). Target/draft KV roll back to `base + min(emitted, r)`; accepted drafts
are appended to `kv_tokens`; on continuing, the replacement token is fed to both
models. EOS/stop-id emit nothing and stop; stop strings emit then trim; `max_new`
may truncate a block; in all stop cases KV == kv_tokens. Non-greedy calls run
the original loop unchanged (a loaded draft is still fed each emitted token so
its KV stays valid).

Correctness: greedy ids match `--spec off` on Qwen3-30B IQ3_XXS (draft and
prompt lookup), dense Qwen3-0.6B, and ERNIE prompt lookup, including stop-id,
max-new and non-greedy-with-draft checks (M6_RESULTS 2.28, m6_validation
round 24). Speed: **slower than baseline** on this engine - small-m verification
through batched prefill/grouped kernels is ~2x slower per token than decode
(30B IQ draft k=4: verify 249-270 ms per 4 drafts; grouped FFN 264.6 ms for
m=4), and draft cost is 25-29 ms/block; dense m=4 verify costs 24.2 ms vs
~27 ms for 4 decode steps. Kept default-off pending a decode-shaped/fused
verifier or MTP/DFlash drafters. Rationale: decode at high cache hit is
compute/launch-bound, so spec only pays if verification preserves decode
efficiency (or expert/cache misses dominate).

'''
assert marker in t
t=t.replace(marker, spec+marker,1)
# performance model paragraph insertion at start of measured revisions
old2='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 23'''
new2='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 24
> (spec v1 + Stage-0 spikes):** speculative decoding v1 (prompt lookup + dense
> draft; greedy-exact, draft KV rollback) is correct but slower than baseline
> (30B IQ p2 64-gen draft k=4 13.8 vs 30.7 t/s, accepted 50/55; dense 0.6B 32-gen
> prompt lookup 92.0 vs 146.2 t/s; ERNIE 24-gen prompt lookup 11.7 vs 25.4 t/s)
> because small-m verification is 2x slower per token than decode; default off.
> Bench matrix (ctx4096 f16, 3 runs): 30B IQ p2/p8 warm medians 750/1324 ms
> prefill (73.3/163.9 t/s) and 30.2/30.4 t/s gen (33.1/32.9 ms); ERNIE (no
> profile) 1077/1624 ms (52.0/134.2 t/s) and 18.0/16.8 t/s (55.6/59.5 ms), hit
> 66.2 %, upload 216-255 MB per generated token (prefill included) - upload
> bound. Bench hygiene: run 0 cold for expert cache; table MB/tok includes
> prompt bytes. CPU Q4_K GEMV spike: one-thread AVX2 1.5x slower than 6.9 GB/s
> upload; batched 16/8 experts with 4-8 amortized threads 0.36-0.44x upload
> time -> CPU-share positive only with a persistent multi-thread pool (not
> wired; needs IQ/Q6_K kernels and exposed-stall measurement).
> **round 23'''
assert old2 in t
t=t.replace(old2,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ARCH updated')
