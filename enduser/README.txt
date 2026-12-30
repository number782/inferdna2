inferdna2 — Vulkan inference engine (Windows x64, AMD Radeon)
============================================================

This folder contains inferdna2.exe only. No install, no DLLs, no model weights
bundled. Requires an AMD Vulkan driver and GGUF model files already on disk.

QUICK START (PowerShell in this folder)
---------------------------------------
  .\inferdna2.exe info
  .\inferdna2.exe gguf C:\path\to\model.gguf
  .\inferdna2.exe run  C:\path\to\model.gguf --prompt "Hello" --raw --max-new 32 --token-ids
  .\inferdna2.exe chat C:\path\to\model.gguf
  .\inferdna2.exe serve C:\path\to\model.gguf --port 8080
  .\inferdna2.exe --help

HELP BY CATEGORY
----------------
  .\inferdna2.exe --help muse      Muse-Glimmer / DFlash2 / vision (Muse + femto mmproj)
  .\inferdna2.exe --help serve     HTTP server options
  .\inferdna2.exe --help run       one-shot generation
  .\inferdna2.exe --help chat      interactive REPL
  .\inferdna2.exe --help bench     prefill/decode benchmark
  .\inferdna2.exe --help qwen4     Qwen4-35B-A3B options
  .\inferdna2.exe --help spec      speculative decoding
  .\inferdna2.exe --help common    shared model flags
  .\inferdna2.exe --help sampling  sampling flags
  .\inferdna2.exe --help tools     info / gguf / tok / calibrate
  (Repo docs/CLI_OPTIONS.md lists every option in one place.)

COMMANDS
--------
  info                     show GPU device, queues, features, memory heaps
  gguf <model.gguf> [-v]   inspect GGUF metadata and tensors
  run <model.gguf>         generate once (--prompt, --prompt-file, --prompt-ids, --ids-file)
  chat <model.gguf>        interactive multi-turn chat
  bench <model.gguf>       prefill/decode benchmark table
  serve <model.gguf>       OpenAI-compatible HTTP server (logs to stdout)
  tok <model.gguf> <text>  tokenizer round-trip (--file for long text)
  calibrate <model.gguf>   collect MoE routing histogram
  mtpcheck <target> --mtp <mtp.gguf>   Qwen4 MTP acceptance probe
  q4 <model.gguf>          Qwen4 architecture / PLE diagnostics
  flow <model.gguf>        feature -> module flow report

POPULAR FLAGS
-------------
  --ctx 4096               context length in tokens
  --temp 0                 greedy (default for run; chat/serve default 0.7)
  --max-new 32             tokens to generate
  --raw                    skip chat template
  --token-ids              print generated token ids
  --spec off|prompt|draft|auto|mtp   speculative decoding
  --draft <gguf>           draft model
  --cpu-share 4            CPU-share missed MoE experts (Qwen3/Qwen4)

Qwen4-35B-A3B UD-Q6_K_XL on an 8 GB RX 6600M
---------------------------------------------
  .\inferdna2.exe run C:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf `
      --prompt "The capital of France is" --raw --max-new 16 --token-ids --ctx 4096

  Env (optional):
    INF_QWEN4_CACHE_SLOTS=36        expert cache slots/layer (up to 41 quiet)
    INF_QWEN4_HEAD_Q6=1            Q6_K output head (-117.5 MiB)
    INF_QWEN4_QSA_KV=f16           near-lossless QSA K/V
    INF_QWEN4_BATCH_CPU_MOE=0      disable default grouped CPU mmap MoE prefill

NOTES
-----
  * This build is the default release (GPU + grouped CPU batch MoE prefill,
    Q4SN snapshots, stdout serve logging). The optional qwen4-mtp feature
    (native blk.40 MTP draft) is NOT enabled in this binary.
  * Serve status lines go to stdout; set INF_SERVE_LOG_STDERR=1 for stderr.
  * Server binds 127.0.0.1 by default: http://127.0.0.1:8080/health
