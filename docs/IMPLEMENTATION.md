# inferdna2 — implementation steps

Build, run, and verification steps for the current codebase. See
[CLI_OPTIONS.md](CLI_OPTIONS.md) for every command-line flag and
[MODELS/qwen4.md](MODELS/qwen4.md) for the Qwen4-35B-A3B UD-Q6_K_XL model.

## 1. Build

```powershell
cd S:\work\inf
$env:INF_GLSLANG = 'S:\work\inf\tools\glslang\bin\glslang.exe'
cargo build --release -p inferdna2-cli -j 4
cargo test --release --workspace -j 4
```

Optional Qwen4 native MTP feature (off by default):

```powershell
cargo build --release -p inferdna2-cli --features qwen4-mtp -j 4
cargo test --release --workspace --features inferdna2-cli/qwen4-mtp -j 4
```

Packaged end-user binary + README: `enduser/inferdna2.exe` and
`enduser/README.txt`.

## 2. Inspect GPU and model

```powershell
.\target\release\inferdna2.exe info
.\target\release\inferdna2.exe gguf 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
.\target\release\inferdna2.exe tok 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf' --file prompt.txt
```

## 3. Run Qwen4-35B-A3B UD-Q6_K_XL

Two shards: `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (pass shard 1;
shard 2 is loaded automatically).

```powershell
$q6 = 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
$env:INF_QWEN4_CACHE_SLOTS = '36'
.\target\release\inferdna2.exe run $q6 --prompt "The capital of Germany is" --raw --max-new 32 --token-ids --ctx 4096
```

Default batch prefill uses grouped CPU mmap MoE (`ExpertQ6KQ8Rows`,
`BATCH_M=15`): p257 9.78 s / p617 22.38 s at 36 slots.
`INF_QWEN4_BATCH_CPU_MOE=0` restores the GPU batch path (13.26 / 38.56 s);
`INF_QWEN4_BATCH_HYBRID=1` splits GDN rows CPU/GPU (10.65 / 25.01 s).

Optional head and KV controls:

| Env | Effect |
|---|---|
| `INF_QWEN4_HEAD_Q6=1` | Q8_0→Q6_K output head (515.3→397.9 MiB, int8 dot) |
| `INF_QWEN4_QSA_KV=f16` | near-lossless QSA K/V (default q8_0) |
| `INF_QWEN4_CACHE_SLOTS=36..41` | expert cache slots/layer (41 quiet; 38 with Q6 head) |

Serve (status logs to stdout; `INF_SERVE_LOG_STDERR=1` for stderr):

```powershell
$env:INF_QWEN4_CACHE_SLOTS = '41'
.\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080
# GET http://127.0.0.1:8080/health
```

## 4. Native Qwen4 MTP (`blk.40`) — work in progress

MTP math probe (host reference, no GPU draft):

```powershell
.\target\release\inferdna2.exe mtpcheck $q6 --mtp 'c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf' --prompt "The capital of Germany is" --max-new 32 --draft-k 3
```

Best measured MTP invocation (tuned, 36 slots, feature build):

```powershell
$env:INF_QWEN4_CACHE_SLOTS = '36'
$env:INF_QWEN4_BATCH = '1'
$env:INF_QWEN4_MTP_GPU_DRAFT = '1'
.\target\release\inferdna2.exe run $q6 --spec mtp --mtp 'c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf' --spec-k 1 --prompt "The capital of Germany is" --raw --max-new 32 --token-ids
```

MTP implementation steps (in `crates/inferdna2-engine/src/qwen4_gpu.rs`,
`qwen4_cpu.rs`, `qwen4_mtp.rs`, `runner.rs`, and
`crates/inferdna2-serve/src/session.rs`):

1. `--mtp <path>` sets `INF_QWEN4_MTP` before `Qwen4Gpu::open` so the GPU
   stages `blk.40` dense weights (56.8 MiB, `MtpDenseGpu`) and `output.weight`
   (515.3 MiB Q8_0, `MtpHeadGpu`), plus the slot-40 QSA norms.
2. `MtpQsaGpu::open` allocates MTP's own `khist`/`vhist`/`pool` (`ctx=64`),
   `o` (5×`O_SLOT`), `tmp`, `sel`, `attn`, and cached descriptor sets for the
   5 QSA input projections + `wo`.
3. `MtpHeadGpu::head_and_argmax` dispatches `gemv_i8_q8k0` + `q35_argmax`
   and reads 8 bytes (token id + max logit).
4. `Runner::mtp_qwen4_draft` in `session.rs` returns drafted token ids
   directly; `Qwen4Cpu::mtp_chain_h` carries the chained draft residual.
5. `MtpDenseGpu::draft_attn_stage` (`INF_QWEN4_MTP_GPU_DRAFT=1`) runs GPU
   `eh_proj` → mHC attn read → `MtpQsaGpu::step` → combine → mHC FFN read;
   host `Qwen4Mtp::moe_and_head` does FFN/MoE + `hc_head` mix; GPU head +
   argmax finishes the draft.
6. `MtpDenseGpu::mtp_qsa_advance` (`prep_only`) runs on each accepted target
   token in `Qwen4Cpu::decode_token` to keep MTP QSA in lockstep. At the end of
   batch prefill (`INF_QWEN4_BATCH=1`), `mtp_qsa_catchup` reads each row's
   post-layer residual from `batch_res` and advances MTP QSA over the prompt
   (`h_0=0`, `h_q=residual[q-1]`, `rope_pos=kv_pos=q`), lifting draft acceptance
   from 34.8% to 55.0% on `"2+2"`.
7. `session.rs` verifies the draft block with `Qwen4Cpu::verify_drafts`,
   enforces greedy argmax acceptance, and rolls back via `Q4SN`
   `snapshot_state`/`restore_state` + accepted-token decode. On full acceptance
   (`keep_drafts == k`), restore and replay are skipped because verify already
   fed every accepted draft in order. MTP adaptive draft-window growth is off
   by default (`INF_MTP_ADAPTIVE=1` restores it). When `INF_QWEN4_MTP` is set,
   the expert cache is capped at 36 slots so the 515 MiB MTP GPU head fits.

Diagnostics: `INF_QWEN4_MTP_GPU_HEAD=0` (host head),
`INF_QWEN4_MTP_GPU_ARGMAX=1` (8 B argmax readback),
`INF_QWEN4_MTP_GPU_DRAFT=1` (GPU draft attention),
`INF_QWEN4_MTP_GPU_COMPARE=1` (host-vs-GPU draft residual diff),
`INF_SPEC_DEBUG=1` (per-round draft/verify ms).

Known status (greedy-exact on Germany/France/`"2+2"` at 36 slots, 64 tokens,
k=1, tuned env above): **15.9 / 14.7 / 12.7 tok/s** vs **20.0 / 19.9 / 15.6**
non-spec and **37.9 tok/s Strata** reference. Over 256 tokens on Germany:
**17.3 tok/s MTP (95.5% accepted)** vs **23.3 tok/s non-spec**. Plain
invocation (default 32 slots, no env tuning) gives 6.0 tok/s. Device-resident
Q4SN checkpoints (128 MiB VRAM, default on) + lazy f32 expert cache + early
exit on known rejection cut per-round cost to draft ~34 ms + verify ~85 ms +
`decode_token(next)` ~42 ms ≈ 160 ms per 3 tokens. `--spec mtp` therefore
stays feature-gated; beating non-spec requires a fused GPU verify+head path.

Additional opt-in experiments (all greedy-exact, all measured slower on this
hardware, off by default):
- `INF_QWEN4_MTP_GPU_MOE=1`: GPU `blk.40` shared + top-8 routed Q8_0 experts
  (`MtpMoeGpu`); 6.2 vs 7.1 tok/s (52.9% vs 73.3% acceptance) due to 9 GPU
  submits per draft and minor GEMV numeric drift.
- `INF_QWEN4_MTP_VERIFY_SNAPS=1`: capture `snapshot_state()` after each verify
  token and restore the accepted prefix directly; 4.9 vs 6.6 tok/s because each
  full recurrent-state snapshot costs ~40 ms, more than the replay it saves.
- `INF_QWEN4_MTP_GPU_MOE=1` / `INF_QWEN4_MTP_BATCH_VERIFY=1` /
  `INF_MTP_PIPELINE=1` / coalesced snapshot staging / on-device verify argmax:
  all measured slower or parity-broken; see `tools/ref/qwen4_mtp_gpu_design.md`.
- `INF_QWEN4_MTP_VERIFY_SNAPS=1` (slotted device snapshots per verify step):
  greedy-exact but 9.9 vs 14.3 tok/s (63 MiB copy every round > saved replays).
- `INF_MTP_EARLY_EXIT=0` disables early-exit verify (default on: 15.2 → 15.9
  tok/s on Germany over 64 tokens); `INF_QWEN4_MTP_EXPERT_CACHE=0` disables the
  lazy f32 expert cache (default on: 13.9 → 14.6 tok/s).

## 5. Long prompts and >32k

```powershell
.\target\release\inferdna2.exe run $q6 --prompt-file long_prompt.txt --raw --max-new 32 --ctx 40960
```

`tok --file` counts tokens without loading the GPU. ctx 40960 with 36 slots
uses 500 MiB q8_0 QSA state; f16 QSA needs 850 MiB (~32 slots).

## 6. Qwen4 quant compatibility (measured on RX 6600M)

| Model | Fast GPU MoE path | Measured non-spec tok/s | MTP tok/s |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q6_K_XL` (2-shard) | Q6_K routed, `batch_cpu_moe` + `record_moe_gpu` | 20.0 (32 tok) / 23.3 (256) | 15.9 (64) / 17.3 (256) |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`S:\qwen4\qwen4-35b-iq3`) | IQ2_XXS/IQ3_S routed, `record_moe_gpu` IQ path (no `INF_QWEN4_BATCH=1`) | 25.2 (64 tok) | 16.3 (64) |
| `Qwen4-35B-A3B-UD-Q4_K_XL` (2-shard) | requires `INF_QWEN4_HOST_MOE=1` (Q4_K/Q5_K routed unsupported on GPU) | 18.0 (32 tok) | — |
| `C:\strata\model\trunk40-Qwen4-35B-A3B-UD-Q4_K_XL.gguf` | incompatible (Strata's own tensor names, e.g. `blk.0.attn_qkv_gate.weight`) | — | — |

`INF_QWEN4_Q4K_TO_Q6K=1` converts Q4_K/Q5_K routed experts to Q6_K on load
for `record_moe_gpu`/`batch_cpu_moe`; this inflates the arena 19.9 → 24.6 GiB
and leaves only 12 cache slots (7.4 tok/s), so it is opt-in/off by default.

## 7. Dory2 / Muse-Glimmer / femto-mini notes

- **Dory2**: `S:\qwen4\Dory2.0-4B-Q8_0.gguf` (4.39 GB) exceeds the 32-bit
  GLSL weight-offset limit; `Dory2Gpu::open` converts the required Q8_0 tail
  to Q6_K on load (parallel; ~14 s startup, 17.1 tok/s, exact CPU parity).
  `INF_DORY_Q8_CONVERT_ALL=1` converts all Q8_0 tensors (~29 s startup,
  19.6 tok/s). Other `INF_DORY_*` knobs were slower/parity-changing.
- **Muse-Glimmer**: GGUFs in `S:\qwen4\muse glimmer`; default `--ngl 32` +
  32 CPU threads gives **4.1–4.2 tok/s (241 ms/step)** with exact greedy ids
  (vs 3.9 / 259 ms at `--ngl 31` + 16 threads). `--ngl 34/35` flips a near-tie;
  `INF_MUSE_Q8K=0` is slower. Vision mmproj works via `--mmproj`/`--image`.
- **femto-mini**: GPU default, 17.4 tok/s at 16-gen ctx128 with 3082 expert
  cache slots. `inkling2v` vision supported via
  `--mmproj S:\qwen4\mmproj-femto-mini-1.0_26B-Q8_0.gguf --image <png>`
  (run/chat) and `image_url` (serve); 23 vision blocks, 2x2 spatial merge,
  projector to 2304 dims, `<|content_image|>` placeholder expansion.
