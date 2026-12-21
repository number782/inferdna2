
# Round 60 handoff (qwen35moe per-layer expert cache)
## Done (round 60)
- qwen35moe.rs: removed uniform `slot_stride`; `layer_stride[l]` =
  align16(gate+up+down) (around 1.02 MiB for IQ3_XXS down layers, 1.17 MiB for
  the 3 IQ4_XS down layers), `layer_base[l]` byte base; `layout_for(cap)`;
  `cap_for(mb)` from per_slot_total=sum(layer_stride); staging =
  n_used*max(layer_stride); `fill_staging(l,...)` uses layer stride;
  `stage_experts` chosen/misses hold absolute byte offsets; `append_ffn` copies
  src i*stride -> dst byte offset; goff/uoff/doff = chosen[i] byte offsets
  (fused IQ kernels already take absolute offsets).
- Default cache 4096 MiB: 98 slots/layer, per-slot total 41.38 MiB, 4055.5 MiB
  (was 87 slots, 4078.1 MiB). 99 slots = 4096.9 MiB > u32 offset cap.
## Measurements
- p2 54-token 16-gen: prompt 4076.3 ms (13.2 t/s) vs 4140.6 (13.0); gen
  945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8); ids exact.
- 5-token baseline 8-gen: prompt 884.8 ms (5.7 t/s), gen 655.4 ms (12.2 t/s,
  81.9 ms/step), ids [11751,13,198,760,6511,314,9338,369].
- MTP k4 8-gen: prompt 923.4 ms, gen 1154.5 ms, drafted 10/accepted 7 (70.0%),
  ids exact.
## Validation
- engine 19, gguf 7, model 1, serve 4, tokenizer 1; build clean; q4 plan
  912/912, 0 missing; dense 8-gen unchanged.
## Notes / next
- Remaining time: rounds 15-20. Big qwen35moe gain needs grouped prefill /
  batched MoE verify (design in round-56 handoff) or 64-bit cache offsets
  (allow ~5 GiB cache). Small further cache: per-layer slot counts could put
  spare bytes into IQ3_XXS layers? Total fixed; 99 not possible with u32.
- qwen4exp next: QSA GPU top-k/selection + sparse attention (key pool CPU ref
  exists), GDN GPU/engine (q35 conv/delta/gnorm + sigmoid gate + fused
  projections), grouped MoE CPU/GPU, MTP blk.40 + hc_head, engine wiring.
- Docs: M6 §2.64 (flags §2.65), m6_validation, README (rounds 1-60), ARCH,
  REQ, PLAN.
