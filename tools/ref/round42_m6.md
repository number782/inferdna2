### 2.46 Round 42: qwen35moe expert-cache cap resilience (256 MiB fallback steps)

**Finding.** `INF_Q35MOE_CACHE_MB` values above 4096 on the 40-layer 35B-A3B model
(4352 / 4608 / 5120) previously hit the 32-bit offset cap loop, which **halved**
the target (4608→2304, 5120→2560), silently dropping to 49–54 slots/layer.
Measured p2 8-gen then fell from ~18.7 tok/s to 15.5–16.2 tok/s. 4096 MiB is in
fact the largest cache that fits the 4 GiB 32-bit table offset limit on this
model (4078.1 MiB cache + IQ tables < 4096 MiB).

**What landed.**
- Both the 4 GiB offset-reduction loop and the allocation-failure retry now
  reduce the requested cache in **256 MiB steps** (down to the 8-slot minimum)
  instead of halving, so an oversized request lands on the largest fitting size
  near the request rather than jumping down by half.
- The engine logs when a request was reduced: `[qwen35moe] cache request 5120 MiB
  exceeds the 4 GiB offset cap; reducing in 256 MiB steps to 4096 MiB`, and the
  cache line reports the effective `INF_Q35MOE_CACHE_MB=4096`.
- Default remains 4096 MiB (now known to be the effective maximum).

**Validation.**
- `INF_Q35MOE_CACHE_MB=4352`, `4608`, `5120` all settle at **87 slots/layer
  (4096 MiB)**; p2 8-gen ids exact `[561,3841,13477,37550,33075,888,279,15217]`,
  gen **427.8–429.5 ms (18.6–18.7 tok/s, 53.5–53.7 ms/tok)**, prompt
  4464–4564 ms (12.1–12.3 tok/s).
- Same requests before the change halved to 2304/2560 MiB (49/54 slots) and
  measured 515.6 ms / 15.5 tok/s and 493.5 ms / 16.2 tok/s (p2 8-gen).
- Build clean; tests pass (gguf 4, engine 5, serve 2, tokenizer 1).

**Notes.** Oversized requests now warn instead of silently halving. Further
qwen35moe speedups would need copy/compute overlap, grouped prefill or higher-
capacity cache (blocked by the 4 GiB 32-bit table offset layout; changing that
layout to 64-bit offsets would allow >4096 MiB caches if VRAM permitted).

'''
