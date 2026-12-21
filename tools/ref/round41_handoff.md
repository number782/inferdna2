# Round 41 handoff (split-GGUF loader GgufSet + merged gguf inspection)
## Done (round 41)
- inf-gguf: GgufSet { path, shards, split_count, index }; open(path) detects
  split from split.count or <base>-0000i-of-0000N.gguf; opens all shards from
  any shard path; verifies split.no/count; duplicate tensor names rejected;
  metadata getters from metadata shard (primary = shard with architecture);
  tensor/tensor_with_shard/tensor_bytes/tensors/total_tensors/total_bytes/
  is_split/shard_of.
- split_name_parts + unit test split_name_parsing (gguf tests 4 pass).
- CLI dump_gguf uses GgufSet: split summary/per-shard listing/merged metadata/
  histogram/tensor list with sN tags; single-shard output ~unchanged.
- Validation:
  * qwen4exp shard1 or shard2 path -> split: 2 shards, 912 tensors, 35570.5 MiB
    (shard1 911/14818.1 MiB; shard2 1/20752.4 MiB); arch qwen4exp; merged
    [911] per_layer_token_embd.weight [128,160003584] Q8_0 21760487424 B s2.
  * tokenizer on qwen4exp shard1: "The capital of France is" -> [760,6511,314,
    9338,369], roundtrip ok.
  * Qwen3.5-4B single shard: 441 tensors, 3151.7 MiB, qwen35.
- Docs: M6 2.45 (flags 2.46), validation round41, README, ARCH, REQ, PLAN.
- Build clean; tests pass (gguf 4, model 0, engine 5, serve 2, tokenizer 1).
## Next
- qwen4exp: ModelConfig parse from GgufSet (arch metadata in shard1), then
  engine pieces: BF16 gemm/dequant kernel (host dequant already in inf-gguf),
  mHC 4-stream residual, PLE layer-1 table + n-gram hashing, QSA indexer/kpool
  cache, IQ1_M/IQ2_XXS/IQ2_S/IQ3_S/IQ4_XS expert kernels; compare vs tandem.cpp
  (WSL build /mnt/s/tandem.cpp/build/bin) if runnable.
- MTP blk.40/32; qwen35moe copy/compute overlap or grouped prefill; snapshot
  ring / COW buffers.
## Notes
- GgufSet::primary() picks first shard with general.architecture; qwen4exp
  metadata is in shard1.
- qwen4exp requires opening both shards: 14.8GB + 20.8GB files mmap'd (virtual
  memory; resident as touched). Host has 96GB RAM.
- All tests stop servers; no inferdna2 left running.
