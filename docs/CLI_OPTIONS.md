# inferdna2 CLI options

Generated from `inferdna2 --help` and category help. Build: `cargo build --release -p inferdna2-cli`.

## all commands (default)
```text
inferdna2 - Vulkan inference engine for AMD Radeon (RX 6600 XT / 6600M)
usage:
  inferdna2 --help <category>    help by category: muse, serve, run, chat, bench,
                                qwen4, spec, common, sampling, tools
  inferdna2 info                         show device, queues, features, memory heaps
  inferdna2 m0                           run M0 hardware-spike microbenchmarks
  inferdna2 gguf <model.gguf>            inspect a GGUF file or split GGUF set (metadata + tensors)
  inferdna2 q4 <model.gguf>              qwen4exp inference plan: config, mHC/PLE/QSA/MoE roles, quant gaps
  inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf> [--prompt TEXT] [--prompt-ids a,b,c]
                                          [--max-new N] [--ctx N] [--draft-k K] [--debug]
                                          qwen4exp MTP draft math + greedy acceptance probe (host MTP; target path)
  inferdna2 flow <model.gguf>            feature -> capability -> reusable module flow + gaps (alias: plan)
  inferdna2 tok <model.gguf> <text...>   tokenizer round-trip / piece dump (--chat, --think)
  inferdna2 run <model.gguf> [opts]      generate (qwen3/qwen3moe/ernie4_5-moe/qwen35/qwen35moe/muse-glimmer/qwen4exp/inkling2_loop/dory2)
  inferdna2 chat <model.gguf> [opts]     interactive multi-turn chat (streams tokens; prompt cache)
  inferdna2 bench <model.gguf> [opts]    prefill/decode benchmark table (alias: profile; reports spec stats)
  inferdna2 calibrate <model.gguf>       collect MoE routing histogram -> <model>.profile.json
  inferdna2 serve <model.gguf> [opts]    OpenAI-compatible HTTP server
```

For flags, see the category sections below (`common`, `sampling`, `spec`, `run`,
`chat`, `bench`, `serve`, `muse`, `qwen4`, `tools`).

<details>
<summary>Full default help (verbose, all flags in one list)</summary>

```text
common model flags (run/chat/bench/calibrate/serve):
      --ctx <n>                    KV cache length in tokens (default 16384 MoE / 4096 dense)
      --kv <q8|f16|q4>             KV cache format (default q8; q4 for 128K)
      --chunk <n>                  dense prefill chunk size in tokens (default 128)
      --moe-chunk <n>              MoE grouped-prefill chunk in tokens (default 512; 0 = token-by-token)
      --expert-cache-mib <n>       MoE expert VRAM cache budget in MiB (default 6144; auto-capped to fit VRAM)
                                   (auto-reduced to fit the VRAM budget; minimum ~1130 MiB;
                                   env INF_MOE_CACHE_FIT=1 raises the request to the current VRAM-budget fit)
                                   6144 -> 69-70 slots/layer on Qwen3-30B IQ3_XXS, 41 slots on Q4_K_M (auto-capped)
                                   qwen35moe uses INF_Q35MOE_CACHE_MB (default 4096; max 4096 due 4 GiB offsets;
                                   oversized requests reduce in 256 MiB steps)
```

## muse
```text
Muse-Glimmer / DFlash2 options (run/chat/bench/serve):
  --ngl <n>                decoder layers on Vulkan (default 31 + GPU head; 0 = CPU; 40 = max fit)
  --mmproj <gguf>          vision tower for --image / image_url
  --image <path>           RGB image (repeatable; requires chat template, i.e. no --raw)
  --image-max-tokens <n>   smart_resize budget (default 1024)
  --spec draft --draft <dflash.gguf> --spec-k 14   DFlash2 greedy drafting (max blocks)
  --spec prompt            n-gram prompt lookup (greedy, Muse supported)
  env: INF_MUSE_THREADS, INF_MUSE_BATCH (default 16; 0/1 = token-by-token), INF_MUSE_PROF=1,
       INF_MUSE_Q8K=0 (raw f32 GPU activations), INF_MUSE_GPU_HEAD=0 (CPU Q5_K head),
       INF_MUSE_GPU_ATTN=0 / _MIN=n (default 64), INF_DFLASH_THREADS, INF_DFLASH_DEBUG=1
       INF_VISION_DUMP=<dir> (raw vision tensors), INF_MUSE_ECOQOS=1
```

## serve
```text
serve options (OpenAI-compatible HTTP server):
  inferdna2 serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--model-id ID]
  --max-tokens <n>         default max_tokens (256)
  --think                  default thinking on
  --quiet                  suppress request logs
  --mmproj <gguf>          enable Muse vision image_url parts (data:/file://; no HTTP fetch)
  --image-max-tokens <n>   default 1024
  serve also accepts common model/spec/sampling flags (--ctx, --kv, --spec, --draft, --spec-k,
  --cpu-share, ...). Only greedy requests (temperature 0) use speculation.
  Endpoints: /health, /v1/models, /v1/chat/completions, /v1/completions, /slots, /metrics.
  Logs go to stdout by default; INF_SERVE_LOG_STDERR=1 restores stderr.
```

## run
```text
run options (one-shot generation):
  inferdna2 run <model.gguf> [--prompt TEXT | --prompt-file PATH | --prompt-ids a,b,c | --ids-file PATH]
  --max-new <n>            generated tokens (default 8)
  --raw                    no chat template
  --think                  enable thinking mode in chat template
  --token-ids              print generated token ids
  --dump-logits            print top-5 logits after the prompt
  --stop <str> / --stop-id <n>   stop conditions (repeatable)
  --mmproj / --image / --image-max-tokens   Muse vision (see --help muse)
  Also accepts common model, spec and sampling flags (see --help common, --help spec).
```

## chat
```text
chat options (interactive multi-turn REPL):
  inferdna2 chat <model.gguf> [--max-new N (512)] [--think] [--raw]
  Sampling flags (--temp, --top-k, --top-p, --min-p, --repeat-penalty, --seed) and common flags.
  REPL commands: /exit, /quit, /clear, /think
```

## bench
```text
bench options (prefill/decode table):
  inferdna2 bench <model.gguf> [--prompt TEXT (repeatable)] [--max-new N (32)] [--runs N (2)]
  --raw / --chat            prompt wrapping
  --json                    JSON output (includes spec_drafted / spec_accepted)
  Also accepts --spec / --draft / --spec-k / --spec-ngram and common flags.
```

## qwen4
```text
Qwen4-35B-A3B options (qwen4exp):
  inferdna2 q4 <model.gguf> [--ple-sample]      architecture / PLE sample dump
  inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf> [--prompt TEXT] [--prompt-ids a,b,c]
      [--max-new N (16)] [--ctx N (4096)] [--draft-k K (3)] [--debug]
      Qwen4 MTP draft math + greedy acceptance probe (host MTP; target path)
  run/chat/serve env (qwen4exp):
    INF_QWEN4_CACHE_SLOTS=n          expert cache slots/layer (up to 41 on 8 GB quiet)
    INF_QWEN4_HEAD_Q6=1              Q6_K output head (-117.5 MiB; int8 dot)
    INF_QWEN4_BATCH_CPU_MOE=0        restore GPU batch MoE (default grouped CPU mmap)
    INF_QWEN4_BATCH_HYBRID=1         row-split GDN MoE (odd rows CPU, even GPU)
    INF_QWEN4_QSA_KV=f16             near-lossless QSA K/V (default q8_0)
    INF_QWEN4_HOST_MOE=1 / CPU_SHARE=1 / QSA_HOST_Q8=0|1   fast-mode toggles
    --spec mtp --mtp <mtp.gguf>      opt-in native MTP (requires --features qwen4-mtp)
    INF_QWEN4_MTP_GPU_HEAD=0         host MTP head instead of GPU gemv_i8_q8k0
    INF_QWEN4_MTP_GPU_ARGMAX=1       on-device greedy argmax (8 B readback)
    INF_QWEN4_MTP_GPU_DRAFT=1        GPU blk.40 draft attention + lockstep QSA advance
    INF_QWEN4_MTP_GPU_COMPARE=1      host-vs-GPU MTP draft residual diagnostics
```

</details>

## spec
```text
Speculative decoding options (greedy; run/chat/bench/serve):
  --spec <off|prompt|draft|auto|mtp>       default off
  --draft <model.gguf>                     dense or Muse DFlash2 draft model
  --mtp <mtp.gguf>                         Qwen4 native MTP blk.40 (feature qwen4-mtp)
  --spec-k <n>                             drafted tokens per step (1..=8 / 1..=15 mtp)
  --spec-ngram <n>                         prompt-lookup n-gram (default 3)
  env: INF_SPEC_DEBUG=1
```

## common
```text
Common model flags (run/chat/bench/calibrate/serve):
  --ctx <n>                    KV cache length (default 16384 MoE / 4096 dense)
  --kv <q8|f16|q4>             KV cache format (default q8; q4 for 128K)
  --chunk <n>                  dense prefill chunk (default 128)
  --moe-chunk <n>              MoE grouped prefill chunk (default 512; 0 = sequential)
  --expert-cache-mib <n>       MoE VRAM cache budget (default 6144; auto-capped)
  --profile <path>             MoE expert profile JSON (default <model>.profile.json)
  --cpu-share <n>              CPU-share missed MoE experts on n threads (0 = off)
  --yarn-factor <f> / --yarn-orig-max <n> / --yarn-beta-fast|slow <f> / --yarn-mscale <f>
  --yarn-low <f> / --yarn-high <f> / --yarn-attn-factor <f> / --no-yarn
  --femto-gpu / --femto-cpu    inkling2_loop GPU (default) / CPU reference
  --dory-gpu / --dory-cpu      dory2 Vulkan (default) / CPU reference
  --loops <1..4>               dory2 loop count (default GGUF dory2.num_loops = 4)
  env: INF_SNAP_STRIDE, INF_SNAP_KEEP, INF_SNAP_DEBUG=1, INF_MOE_CACHE_FIT=1
```

## sampling
```text
Sampling flags (run/chat/bench/serve where applicable):
  --temp <f>                   temperature (default 0 greedy; chat/serve 0.7)
  --top-k <n> / --top-p <f> / --min-p <f>
  --repeat-penalty <f> / --presence-penalty <f> / --frequency-penalty <f>
  --seed <n>                   sampling seed
  --stop <str> / --stop-id <n> stop conditions
```

## tools
```text
Inspection / diagnostic commands:
  inferdna2 info                         GPU device, queues, features, memory heaps
  inferdna2 m0                           M0 hardware-spike microbenchmarks
  inferdna2 gguf <model.gguf> [-v]       GGUF metadata + tensors
  inferdna2 q4 <model.gguf>              qwen4exp plan (alias: q4plan, qwen4exp)
  inferdna2 flow <model.gguf>            feature -> capability -> module flow (alias: plan)
  inferdna2 tok <model.gguf> <text...> [--chat] [--think] [--file PATH]
  inferdna2 calibrate <model.gguf> [--out PATH] [--max-new N] [--prompt TEXT | --prompts-file PATH]
```

