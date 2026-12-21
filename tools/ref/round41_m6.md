### 2.45 Round 41: split-GGUF loader (`GgufSet`) + merged `gguf` inspection

**Why.** The next architecture target, `qwen4exp` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`),
ships as two shards (`-00001-of-00002.gguf` 14818.1 MiB with 911 tensors and all
metadata, `-00002-of-00002.gguf` 20752.4 MiB with only the 20.76 GiB
`per_layer_token_embd.weight [128,160003584] Q8_0` plus `split.*` keys). The old
`Gguf::open` only saw the shard it was given.

**What landed (`crates/inf-gguf`).**
- New `GgufSet { path, shards: Vec<Gguf>, split_count, index }`:
  - `GgufSet::open(path)` detects a split set from `split.count` metadata or the
    `<base>-0000i-of-0000N.gguf` filename convention (any shard path works);
    derives and opens all `1..=count` shards from the same directory, verifies
    `split.no` / `split.count`, and rejects duplicate tensor names across shards.
  - Metadata accessors (`value/get_str/get_u32/get_u64/get_f32/get_bool/
    get_array/get_string_array/architecture/primary`) read from the shard that
    carries the metadata (normally shard 1; split-only shards carry just
    `split.*`).
  - Tensor access is shard-transparent: `tensor(name)`, `tensor_with_shard(name)`,
    `tensor_bytes(name)` (raw quantized bytes from the owning shard's mmap),
    `tensors()` (all tensors with owning shard index), `total_tensors()`,
    `total_bytes()`, `is_split()`.
  - Unit test `split_name_parsing` covers valid names and rejects non-split /
    zero / out-of-range / wrong-width names.
- `inferdna2 gguf <file>` now uses `GgufSet`: prints a split summary (shard
  count, total tensors, per-shard file + tensor count + MiB), merged metadata /
  tokenizer / type histogram, and all tensors with an `sN` shard tag; pointing it
  at either shard resolves the complete model. Single-shard output is unchanged
  apart from "sum of shards" wording.
- Existing `Gguf`, tokenizer, and single-shard paths are untouched.

**Validation.**
- `inferdna2 gguf Qwen4-...-00001-of-00002.gguf` (and the shard-2 path):
  `split: 2 shards, 912 total tensors, 35570.5 MiB total file size`; shard 1 =
  911 tensors / 14818.1 MiB, shard 2 = 1 tensor / 20752.4 MiB; architecture
  `qwen4exp`; tensor `[911] per_layer_token_embd.weight [128, 160003584] Q8_0
  21760487424 B ... s2` merged into the listing; the 912-tensor list includes
  both shards.
- `inferdna2 tok Qwen4-...-00001-of-00002.gguf "The capital of France is"`:
  5 tokens `[760, 6511, 314, 9338, 369]`, pieces `["The","Ġcapital","Ġof",
  "ĠFrance","Ġis"]`, roundtrip ok.
- Single-shard regression: `gguf Qwen3.5-4B` → 441 tensors, 3151.7 MiB,
  architecture `qwen35`; all tests pass (`inferdna2-gguf`: 4 passed).
- `cargo build --release` clean.

**Limits / next.** This is loader groundwork for qwen4exp; no qwen4exp inference
yet. Still needed: `ModelConfig` parsing from `GgufSet` (`qwen4exp` metadata),
BF16 GEMM/dequant kernels (host dequant BF16 already exists in
`inf-gguf::dequantize_row`), mHC 4-stream residual path, PLE layer-1 table +
n-gram hashing, QSA indexer/kpool cache, and IQ1_M/IQ2_XXS/IQ2_S/IQ3_S/IQ4_XS
expert kernels (some already exist for qwen35moe). MTP `blk.40`/`blk.32` also
remains open.

'''
