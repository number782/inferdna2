# Qwen4-35B-A3B llama.cpp reference oracle (captured round 82)

Model: `S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards).
Reference: `tools\llama.cpp\b13413\llama-server.exe -m <shard1> -c 512 -t 8
-ngl 99 --host 127.0.0.1 --port 8100 --no-warmup` (Vulkan + CPU; 8 CPU
threads; blk.40 MTP tensors reported unused/ignored; PLE n-gram table comes
from shard 2 automatically).

## Timing / load
- ready after **49.3 s** load.
- prompt eval: 6277.23 ms / 5 tokens = **1255.45 ms/token (0.80 t/s)**.
- eval: 984.22 ms / 8 tokens = **140.60 ms/token (7.11 t/s)**.
- total: 7261.45 ms / 13 tokens.
- Earlier one-shot `llama-completion` run (`r69_llama_q4.err`, `-n 2`, ctx
  512, `-ngl 99`) was much slower (load 48.7 s, prompt 4635 ms/5, decode
  2246 ms/token); the server run above is the current reference. Both are
  CPU-bound because the 35.5 GB model cannot fit 8 GB VRAM. This is a
  baseline, not a ceiling.

## Greedy oracle (temp 0, top_k 1, seed 1, max_tokens 8)
Prompt: `The capital of France is` (prompt token ids [760, 6511, 314, 9338,
369]; llama `/tokenize` " Paris." -> [11751, 13]).

| step | id | token | logprob |
|---|---|---|---|
| 1 | 11751 | ` Paris` | -1.1066 |
| 2 | 13 | `.` | -0.5572 |
| 3 | 561 | ` The` | -1.5937 |
| 4 | 6511 | ` capital` | -0.1376 |
| 5 | 314 | ` of` | -0.0193 |
| 6 | 9338 | ` France` | -1.3365 |
| 7 | 369 | ` is` | -0.0361 |
| 8 | 524 | ` not` | -0.7493 |

Output ids: `[11751, 13, 561, 6511, 314, 9338, 369, 524]`
Output text: ` Paris. The capital of France is not`
Top-5 logprobs at each step are in `tools/ref/r82_llama_q4_result.json`
(ignored by git; captured via `/v1/completions` with `logprobs: 5`).

## Parity gate for our engine
1. Tokenizer prompt ids equal `[760, 6511, 314, 9338, 369]`.
2. Greedy ids equal `[11751, 13, 561, 6511, 314, 9338, 369, 524]` (exact).
3. Optional numeric gate: first-token logit/logprob within ~0.1 of llama's
   -1.1066 (quant/dequant and kernel association differ slightly); logits
   dump TBD when `--logits`/ids output is added to Qwen4 engine.
4. Short second prompt (e.g. `The capital of France is Paris.`) should
   continue coherently; capture more oracles once the engine runs.


## Round 83 CPU forward result (`Qwen4Cpu`, f32 dense weights)
- Prompt ids `[760,6511,314,9338,369]`; generated
  `[11751,13,561,6511,314,9338,369,11751]` vs oracle
  `[11751,13,561,6511,314,9338,369,524]` — **steps 1-7 exact**.
- Step 8 is a top-2 near-tie: our logprobs `11751 -0.980`, `524 -1.109`;
  llama `524 -0.749`, `11751 -1.549`.
- Step 1 top-5: ours `11751 -1.085, 31586 -2.473, 1259 -2.555, 3750 -2.773,
  7201`; llama `11751 -1.107, 31586 -2.356, 1259 -2.593, 3750 -2.863, 7172`.
  Steps 1-7 top-5 agree to ~0.1-0.2 nats (f32 CPU vs llama quantized path).
- `--dump-logits` first-token logits: `11751 17.591288, 31586 16.203773,
  1259 16.121675, 3750 15.904111, 7201 15.318502`.
- CPU timing (round 83): 5-token prompt 28.0 s, 8 gen 39.0 s (4.87 s/step), load 2.4 s.
- CPU timing (round 84, parallel `INF_QWEN4_THREADS`): prompt 16.45 s, 8 gen 23.76 s (2.97 s/step), wall 43.5 s; logits/ids bit-identical.
  llama b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; `-t 8`:
  prompt 1255 ms/tok, decode 141 ms/tok. f32 KV llama run: same ids/logprobs.
