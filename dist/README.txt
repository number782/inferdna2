inferdna2 - Vulkan inference engine (Windows x64, AMD Radeon)
=============================================================

Just inferdna2.exe and this README. No install, no DLLs, no model weights
bundled. Requires an AMD Vulkan driver and GGUF model files on disk.

QUICK START (PowerShell in this folder)
---------------------------------------
  .\inferdna2.exe info
  .\inferdna2.exe gguf C:\path\to\model.gguf
  .\inferdna2.exe run  C:\path\to\model.gguf --prompt "Hello" --raw --max-new 32 --token-ids
  .\inferdna2.exe chat C:\path\to\model.gguf
  .\inferdna2.exe serve C:\path\to\model.gguf --port 8080
  .\inferdna2.exe --help

SERVE
-----
  Open http://127.0.0.1:8080 in a browser for the built-in chat console
  (streaming replies, model selector, image attach for vision mmproj models).
  OpenAI-compatible API: /health, /v1/models, /v1/chat/completions,
  /v1/completions, /slots, /metrics.

HELP BY CATEGORY
----------------
  .\inferdna2.exe --help muse      Muse-Glimmer / DFlash2 / vision options
  .\inferdna2.exe --help serve     HTTP server options
  .\inferdna2.exe --help run       one-shot generation
  .\inferdna2.exe --help chat      interactive REPL
  .\inferdna2.exe --help bench     prefill/decode benchmark
  .\inferdna2.exe --help qwen4     Qwen4-35B-A3B options
  .\inferdna2.exe --help spec      speculative decoding
  .\inferdna2.exe --help common    shared model flags
  .\inferdna2.exe --help sampling  sampling flags
  .\inferdna2.exe --help tools     info / gguf / tok / calibrate

COMMANDS
--------
  info     show GPU device, queues, features, memory heaps
  gguf     inspect GGUF metadata and tensors
  run      generate once (--prompt, --prompt-file, --prompt-ids, --ids-file)
  chat     interactive multi-turn chat
  bench    prefill/decode benchmark table
  serve    OpenAI-compatible HTTP server (logs to stdout)
  tok      tokenizer round-trip (--file for long text)
  calibrate  collect MoE routing histogram
  deepseek4-bench  DeepSeek-V4 expert top-k speed/agreement sweep

VISION (--image / image_url)
----------------------------
  --mmproj <vision.gguf> --image <png|jpg>   (requires chat template, no --raw)
  Supported vision towers: Muse-Glimmer (muse-glimmer-1.5),
  femto-mini (inkling2v).

NOTES
-----
  - Qwen4-35B-A3B UD-Q6_K_XL: pass shard 1 of the 2-shard GGUF set;
    shard 2 is loaded automatically.
  - Native Qwen4 MTP requires a build with --features qwen4-mtp and
    --spec mtp --mtp <mtp.gguf>; it is opt-in/off by default.
  - DeepSeek-V4-Flash (3-shard GGUF) runs on a CPU mmap'd reference backend;
    pass shard 1 and expect ~20 s/token (INF_DS4_PROF=1 for layer trace).
