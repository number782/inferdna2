//! `inferdna2` CLI: `info`, `m0`, `gguf`, `tok`, `run`, `chat`, `bench`, `calibrate`,
//! `serve`.

mod m0;
mod ds4_bench;

use inferdna2_engine::{
    argmax, evaluate_mtp, expand_femto_image_placeholders, expand_image_placeholders, FemtoVision,
    KvFormat, MoeStats, MuseVision, Qwen4Cpu, Qwen4Mtp, SamplingParams, VisionEmbeddings,
};
use inferdna2_gguf::{Gguf, GgufSet, GgmlType, Value};
use inferdna2_serve::server::{ServerOpts, run_server};
use inferdna2_serve::session::{ModelConfigOpts, Session, SpecMode, profile_to_json};
use inferdna2_tokenizer::{ChatMessage, Tokenizer};
use inferdna2_vulkan::Vulkan;
use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

/// Number of decode-phase forward passes covered by `decode_ms`.
/// Non-speculative generation samples token 1 from the prefill logits, so N
/// generated tokens cover N-1 decode steps (dividing by N under-reported
/// per-step latency by N/(N-1)); speculative runs report per generated token
/// because a verify pass emits several tokens at once.
fn decode_steps(tokens: usize, spec_drafted: usize) -> usize {
    if spec_drafted > 0 {
        tokens.max(1)
    } else {
        tokens.saturating_sub(1).max(1)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd0 = args.first().map(|s| s.as_str()).unwrap_or("help");
    // Category help: `inferdna2 --help <category>` or `inferdna2 help <category>`
    if cmd0 == "--help" || cmd0 == "-h" || cmd0 == "help" {
        print_help(args.get(1).map(|s| s.as_str()).unwrap_or(""));
        return;
    }
    let cmd = cmd0;
    let rest = if args.len() > 1 { &args[1..] } else { &[][..] };
    let result = match cmd {
        "info" => {
            let vk = Vulkan::new().map_err(|e| e.to_string());
            vk.map(|vk| vk.print_info())
        }
        "m0" => match Vulkan::new() {
            Ok(vk) => {
                vk.print_info();
                m0::run(&vk);
                Ok(())
            }
            Err(e) => Err(e),
        },
    "gguf" => match rest.first() {
        Some(path) => dump_gguf(path, rest.iter().skip(1).any(|a| a == "--verbose" || a == "-v")),
        None => Err("usage: inferdna2 gguf <model.gguf>".into()),
    },
    "q4" | "q4plan" | "qwen4exp" => cmd_q4(rest),
        "flow" | "plan" => cmd_flow(rest),
        "tok" => cmd_tok(rest),
        "run" => cmd_run(rest),
        "chat" => cmd_chat(rest),
        "bench" | "profile" => cmd_bench(rest),
        "mtpcheck" | "q4mtp" => cmd_mtpcheck(rest),
        "deepseek4-bench" => ds4_bench::cmd_deepseek4_bench(&rest.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        "calibrate" => cmd_calibrate(rest),
        "serve" => cmd_serve(rest),
        _ => {
            println!("unknown command '{cmd}' (see inferdna2 --help)");
            Ok(())
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn print_help(category: &str) {
    let c = category.to_ascii_lowercase();
    match c.as_str() {
        "muse" | "dflash" | "dflash2" => {
            println!("Muse-Glimmer / DFlash2 options (run/chat/bench/serve):");
            println!("  --ngl <n>                decoder layers on Vulkan (default 32 + GPU head; 0 = CPU; 40 = max fit)");
            println!("  --mmproj <gguf>          vision tower for --image / image_url");
            println!("  --image <path>           RGB image (repeatable; requires chat template, i.e. no --raw)");
            println!("  --image-max-tokens <n>   smart_resize budget (default 1024)");
            println!("  --spec draft --draft <dflash.gguf> --spec-k 14   DFlash2 greedy drafting (max blocks)");
            println!("  --spec prompt            n-gram prompt lookup (greedy, Muse supported)");
            println!("  env: INF_MUSE_THREADS, INF_MUSE_BATCH (default 16; 0/1 = token-by-token), INF_MUSE_PROF=1,");
            println!("       INF_MUSE_Q8K=0 (raw f32 GPU activations), INF_MUSE_GPU_HEAD=0 (CPU Q5_K head),");
            println!("       INF_MUSE_GPU_ATTN=0 / _MIN=n (default 64), INF_DFLASH_THREADS, INF_DFLASH_DEBUG=1");
            println!("       INF_VISION_DUMP=<dir> (raw vision tensors), INF_MUSE_ECOQOS=1");
            return;
        }
        "serve" | "server" | "http" => {
            println!("serve options (OpenAI-compatible HTTP server):");
            println!("  inferdna2 serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--model-id ID]");
            println!("  --max-tokens <n>         default max_tokens (256)");
            println!("  --think                  default thinking on");
            println!("  --quiet                  suppress request logs");
            println!("  --mmproj <gguf>          enable Muse vision image_url parts (data:/file://; no HTTP fetch)");
            println!("  --image-max-tokens <n>   default 1024");
            println!("  serve also accepts common model/spec/sampling flags (--ctx, --kv, --spec, --draft, --spec-k,");
            println!("  --cpu-share, ...). Only greedy requests (temperature 0) use speculation.");
            println!("  Endpoints: /health, /v1/models, /v1/chat/completions, /v1/completions, /slots, /metrics.");
            println!("  Logs go to stdout by default; INF_SERVE_LOG_STDERR=1 restores stderr.");
            return;
        }
        "run" => {
            println!("run options (one-shot generation):");
            println!("  inferdna2 run <model.gguf> [--prompt TEXT | --prompt-file PATH | --prompt-ids a,b,c | --ids-file PATH]");
            println!("  --max-new <n>            generated tokens (default 8)");
            println!("  --raw                    no chat template");
            println!("  --think                  enable thinking mode in chat template");
            println!("  --token-ids              print generated token ids");
            println!("  --dump-logits            print top-5 logits after the prompt");
            println!("  --stop <str> / --stop-id <n>   stop conditions (repeatable)");
            println!("  --mmproj / --image / --image-max-tokens   Muse vision (see --help muse)");
            println!("  Also accepts common model, spec and sampling flags (see --help common, --help spec).");
            return;
        }
        "chat" | "repl" => {
            println!("chat options (interactive multi-turn REPL):");
            println!("  inferdna2 chat <model.gguf> [--max-new N (512)] [--think] [--raw]");
            println!("  Sampling flags (--temp, --top-k, --top-p, --min-p, --repeat-penalty, --seed) and common flags.");
            println!("  REPL commands: /exit, /quit, /clear, /think");
            return;
        }
        "bench" | "profile" => {
            println!("bench options (prefill/decode table):");
            println!("  inferdna2 bench <model.gguf> [--prompt TEXT (repeatable)] [--max-new N (32)] [--runs N (2)]");
            println!("  --raw / --chat            prompt wrapping");
            println!("  --json                    JSON output (includes spec_drafted / spec_accepted)");
            println!("  Also accepts --spec / --draft / --spec-k / --spec-ngram and common flags.");
            return;
        }
        "qwen4" | "q4" | "mtp" | "mtpcheck" => {
            println!("Qwen4-35B-A3B options (qwen4exp):");
            println!("  inferdna2 q4 <model.gguf> [--ple-sample]      architecture / PLE sample dump");
            println!("  inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf> [--prompt TEXT] [--prompt-ids a,b,c]");
            println!("      [--max-new N (16)] [--ctx N (4096)] [--draft-k K (3)] [--debug]");
            println!("      Qwen4 MTP draft math + greedy acceptance probe (host MTP; target path)");
            println!("  run/chat/serve env (qwen4exp):");
            println!("    INF_QWEN4_CACHE_SLOTS=n          expert cache slots/layer (up to 41 on 8 GB quiet)");
            println!("    INF_QWEN4_HEAD_Q6=1              Q6_K output head (-117.5 MiB; int8 dot)");
            println!("    INF_QWEN4_BATCH_CPU_MOE=0        restore GPU batch MoE (default grouped CPU mmap)");
            println!("    INF_QWEN4_BATCH_HYBRID=1         row-split GDN MoE (odd rows CPU, even GPU)");
            println!("    INF_QWEN4_QSA_KV=f16             near-lossless QSA K/V (default q8_0)");
            println!("    INF_QWEN4_HOST_MOE=1 / CPU_SHARE=1 / QSA_HOST_Q8=0|1   fast-mode toggles");
            println!("    --spec mtp --mtp <mtp.gguf>      opt-in native MTP (requires --features qwen4-mtp)");
            println!("    INF_QWEN4_MTP_GPU_HEAD=0         host MTP head instead of GPU gemv_i8_q8k0");
            return;
        }
        "spec" | "speculative" => {
            println!("Speculative decoding options (greedy; run/chat/bench/serve):");
            println!("  --spec <off|prompt|draft|auto|mtp>       default off");
            println!("  --draft <model.gguf>                     dense or Muse DFlash2 draft model");
            println!("  --mtp <mtp.gguf>                         Qwen4 native MTP blk.40 (feature qwen4-mtp)");
            println!("  --spec-k <n>                             drafted tokens per step (1..=8 / 1..=15 mtp)");
            println!("  --spec-ngram <n>                         prompt-lookup n-gram (default 3)");
            println!("  env: INF_SPEC_DEBUG=1");
            return;
        }
        "common" | "model" => {
            println!("Common model flags (run/chat/bench/calibrate/serve):");
            println!("  --ctx <n>                    KV cache length (default 16384 MoE / 4096 dense)");
            println!("  --kv <q8|f16|q4>             KV cache format (default q8; q4 for 128K)");
            println!("  --chunk <n>                  dense prefill chunk (default 128)");
            println!("  --moe-chunk <n>              MoE grouped prefill chunk (default 512; 0 = sequential)");
            println!("  --expert-cache-mib <n>       MoE VRAM cache budget (default 6144; auto-capped)");
            println!("  --profile <path>             MoE expert profile JSON (default <model>.profile.json)");
            println!("  --cpu-share <n>              CPU-share missed MoE experts on n threads (0 = off)");
            println!("  --yarn-factor <f> / --yarn-orig-max <n> / --yarn-beta-fast|slow <f> / --yarn-mscale <f>");
            println!("  --yarn-low <f> / --yarn-high <f> / --yarn-attn-factor <f> / --no-yarn");
            println!("  --femto-gpu / --femto-cpu    inkling2_loop GPU (default) / CPU reference");
            println!("  --dory-gpu / --dory-cpu      dory2 Vulkan (default) / CPU reference");
            println!("  --loops <1..4>               dory2 loop count (default GGUF dory2.num_loops = 4)");
            println!("  env: INF_SNAP_STRIDE, INF_SNAP_KEEP, INF_SNAP_DEBUG=1, INF_MOE_CACHE_FIT=1");
            return;
        }
        "sampling" => {
            println!("Sampling flags (run/chat/bench/serve where applicable):");
            println!("  --temp <f>                   temperature (default 0 greedy; chat/serve 0.7)");
            println!("  --top-k <n> / --top-p <f> / --min-p <f>");
            println!("  --repeat-penalty <f> / --presence-penalty <f> / --frequency-penalty <f>");
            println!("  --seed <n>                   sampling seed");
            println!("  --stop <str> / --stop-id <n> stop conditions");
            return;
        }
        "tools" | "inspect" | "diag" => {
            println!("Inspection / diagnostic commands:");
            println!("  inferdna2 info                         GPU device, queues, features, memory heaps");
            println!("  inferdna2 m0                           M0 hardware-spike microbenchmarks");
            println!("  inferdna2 gguf <model.gguf> [-v]       GGUF metadata + tensors");
            println!("  inferdna2 q4 <model.gguf>              qwen4exp plan (alias: q4plan, qwen4exp)");
            println!("  inferdna2 flow <model.gguf>            feature -> capability -> module flow (alias: plan)");
            println!("  inferdna2 tok <model.gguf> <text...> [--chat] [--think] [--file PATH]");
            println!("  inferdna2 calibrate <model.gguf> [--out PATH] [--max-new N] [--prompt TEXT | --prompts-file PATH]");
            return;
        }
        "" | "--help" | "-h" | "help" | "all" => {}
        other => {
            println!("unknown help category '{other}'");
            println!("categories: muse, serve, run, chat, bench, qwen4, spec, common, sampling, tools");
            return;
        }
    }
    println!("inferdna2 â€” Vulkan inference engine for the RX 6600 XT");
    println!("usage:");
    println!("  inferdna2 --help <category>    help by category: muse, serve, run, chat, bench,");
    println!("                                qwen4, spec, common, sampling, tools");
    println!("  inferdna2 info                         show device, queues, features, memory heaps");
    println!("  inferdna2 m0                           run M0 hardware-spike microbenchmarks");
    println!("  inferdna2 gguf <model.gguf>            inspect a GGUF file or split GGUF set (metadata + tensors)");
    println!("  inferdna2 q4 <model.gguf>              qwen4exp inference plan: config, mHC/PLE/QSA/MoE roles, quant gaps");
    println!("  inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf> [--prompt TEXT] [--prompt-ids a,b,c]");
    println!("                                          [--max-new N] [--ctx N] [--draft-k K] [--debug]");
    println!("                                          qwen4exp MTP draft math + greedy acceptance probe (host MTP; target path)");
    println!("  inferdna2 flow <model.gguf>            feature -> capability -> reusable module flow + gaps (alias: plan)");
    println!("  inferdna2 tok <model.gguf> <text...>   tokenizer round-trip / piece dump (--chat, --think)");
    println!("  inferdna2 run <model.gguf> [opts]      generate (qwen3/qwen3moe/ernie4_5-moe/qwen35/qwen35moe/muse-glimmer/qwen4exp/inkling2_loop/dory2)");
    println!("  inferdna2 chat <model.gguf> [opts]     interactive multi-turn chat (streams tokens; prompt cache)");
    println!("  inferdna2 bench <model.gguf> [opts]    prefill/decode benchmark table (alias: profile; reports spec stats)");
    println!("  inferdna2 calibrate <model.gguf>       collect MoE routing histogram -> <model>.profile.json");
    println!("  inferdna2 serve <model.gguf> [opts]    OpenAI-compatible HTTP server");
    println!();
    println!("common model flags (run/chat/bench/calibrate/serve):");
    println!("      --ctx <n>                    KV cache length in tokens (default 16384 MoE / 4096 dense)");
    println!("      --kv <q8|f16|q4>             KV cache format (default q8; q4 for 128K)");
    println!("      --chunk <n>                  dense prefill chunk size in tokens (default 128)");
    println!("      --moe-chunk <n>              MoE grouped-prefill chunk in tokens (default 512; 0 = token-by-token)");
    println!("      --expert-cache-mib <n>       MoE expert VRAM cache budget in MiB (default 6144; auto-capped to fit VRAM)");
    println!("                                   (auto-reduced to fit the VRAM budget; minimum ~1130 MiB;");
    println!("                                   env INF_MOE_CACHE_FIT=1 raises the request to the current VRAM-budget fit)");
    println!("                                   6144 -> 69-70 slots/layer on Qwen3-30B IQ3_XXS, 41 slots on Q4_K_M (auto-capped)");
    println!("                                   qwen35moe uses INF_Q35MOE_CACHE_MB (default 4096; max 4096 due 4 GiB offsets;");
    println!("                                   oversized requests reduce in 256 MiB steps)");
    println!("      --femto-gpu / --femto-cpu    inkling2_loop: GPU forward (default) / CPU f32 reference (INF_FEMTO_GPU=0)");
    println!("                                   GPU expert cache INF_FEMTO_GPU_EXPERT_MB (default auto);");
    println!("                                   Vulkan/alloc failure falls back to CPU; GPU snapshots unsupported");
    println!("      --dory-gpu / --dory-cpu      dory2: Vulkan engine (default; run/chat/serve/bench) or CPU f32 reference (oracle/slow; INF_DORY_GPU=0);");
    println!("      --loops <1..4>               dory2: override GGUF dory2.num_loops (run/chat/serve/bench; default 4; INF_DORY_LOOPS);");
    println!("                                   dory2: INF_DORY_KV_MODE=per_loop|last_loop;");
    println!("                                   INF_DORY_CTX (default 4096), INF_DORY_Q8K=1 (Q8_K activation emulation; slower), INF_DORY_GEMV_R4=0, INF_DORY_R4_MIN");
    println!("      --yarn-factor <f>            force YaRN RoPE scaling with factor f (default: auto on when ctx > native)");
    println!("      --yarn-orig-max <n>          YaRN original max position (default 32768)");
    println!("      --yarn-beta-fast <f>         YaRN beta_fast (default 32)");
    println!("      --yarn-beta-slow <f>         YaRN beta_slow (default 1)");
    println!("      --yarn-mscale <f>            YaRN mscale (default 1.0)");
    println!("      --yarn-low <f> / --yarn-high <f> / --yarn-attn-factor <f>   advanced YaRN overrides");
    println!("      --no-yarn                    disable YaRN even beyond the native context");
    println!("      --profile <path>             MoE expert profile JSON (default: auto <model>.profile.json; \"\" disables)");
    println!("      --spec <off|prompt|draft|auto|mtp>  speculative decoding (default off; Muse: prompt, or draft with a DFlash2 GGUF)");
    println!("                                   prompt = n-gram prompt lookup (greedy only; non-greedy falls back to baseline; Muse supported);");
    println!("                                   draft = dense draft model (greedy argmax-exact; non-greedy uses rejection sampling);");
    println!("                                   mtp = native MTP head (qwen35 dense/moe, or Qwen4 blk.40 with --features qwen4-mtp)");
    println!("                                   auto = draft when --draft is given, else prompt");
    println!("      --draft <model.gguf>         draft model for --spec draft|auto: dense (e.g. Qwen3-0.6B)");
    println!("                                   or Muse DFlash2 (`dflash` arch); Muse greedy-only");
    println!("      --mtp <mtp.gguf>             Qwen4 native MTP block (blk.40) for --spec mtp (feature qwen4-mtp)");
    println!("      --spec-k <n>                 draft tokens per step (1..=8 prompt/dense draft, 1..=15 mtp/DFlash2; default 4);");
    println!("                                   prompt/draft adaptive: grows to 8 on full acceptance, shrinks to max(1, accepted)");
    println!("                                   on rejection; mtp: grows to 15 on full acceptance, keeps block length on rejection");
    println!("      --spec-ngram <n>             prompt-lookup n-gram length (default 3)");
    println!("      --cpu-share <n>              CPU-share missed MoE experts on n worker threads (0 = off; Q4_K/Q6_K layers)");
    println!("                                   e.g. --cpu-share 4: default max 1 miss/layer; INF_CPU_SHARE_MIN/MAX override");
    println!("      --ngl <n>                    Muse-Glimmer: offload the first n decoder layers' projections/FFN (and LM head)");
    println!("                                   to Vulkan; default 32 + GPU head (greedy VRAM fit; matches CPU ids on the");
    println!("                                   short/24-token checks), 0 = CPU-only; --ngl 40 uses the max layers that fit");
    println!("                                   (~36 + CPU head at ctx 4096 with VRAM KV; f32-vs-Q8_K near-ties may flip);");
    println!("                                   attention+KV run on the GPU for ctx >= 64 (host attention below that for");
    println!("                                   parity); INF_MUSE_GPU_HEAD=0 keeps the 924 MiB Q5_K head on CPU");
    println!("      --max-new <n>                generated tokens per request (run default 8; chat 512; bench 32)");
    println!();
    println!("sampling flags (run/chat/bench/serve where applicable):");
    println!("      --temp <f>                   temperature (default 0 = greedy; chat 0.7; serve 0.7)");
    println!("      --top-k <n>                  top-k (0 = off)");
    println!("      --top-p <f>                  top-p nucleus (default 1.0 in CLI; chat/serve 0.8)");
    println!("      --min-p <f>                  min-p (default 0)");
    println!("      --repeat-penalty <f>         repetition penalty (default 1.0 = off)");
    println!("      --presence-penalty <f>       subtract once for tokens in history (default 0)");
    println!("      --frequency-penalty <f>      subtract count * f for tokens in history (default 0)");
    println!("      --seed <n>                   sampling seed (default 0; chat/serve vary)");
    println!("      --stop <str>                 stop string (repeatable)");
    println!("      --stop-id <n>                stop token id (repeatable; run/chat)");
    println!();
    println!("run-specific flags:");
    println!("      --mmproj <mmproj.gguf>       vision tower (clip; projector muse-glimmer-1.5 or inkling2v)");
    println!("      --image <path>               RGB image (PNG/JPEG, repeatable) to encode and inject into the prompt");
    println!("                                   (run/chat; requires chat template, i.e. no --raw; Muse / inkling2_loop)");
    println!("      --image-max-tokens <n>       smart_resize budget in merged cells (default 1024; capped by mmproj)");
println!("      --prompt <text>              prompt text (default: \"Hello\")");
println!("      --prompt-file <path>         read prompt text from a UTF-8 file (long prompts)");
    println!("      --prompt-ids <a,b,c>         bypass tokenizer; feed these token ids");
    println!("      --ids-file <path>            read comma/whitespace separated token ids from a file");
    println!("      --max-new <n>                tokens to generate (default 8)");
    println!("      --raw                        do not wrap prompt in the chat template");
    println!("      --think                      enable Qwen3 thinking mode in the chat template");
    println!("      --dump-logits                print top-5 logits after the prompt");
    println!("      --token-ids                  print generated token ids");
    println!();
    println!("chat-specific flags: --max-new <n> (default 512), --think (start with thinking on),");
    println!("      sampling flags above; /exit /quit /clear /think in the REPL.");
    println!("bench-specific flags: --prompt <text> (repeatable; default 2 built-ins), --max-new <n> (32),");
    println!("      --runs <n> (2), --raw/--chat, --json; --spec/--draft/--spec-k/--spec-ngram supported");
    println!("      (rows include spec_drafted/spec_accepted; a [spec] summary line is printed when drafting).");
    println!();
    println!("environment: INF_Q35MOE_CACHE_MB (qwen35moe expert cache MiB, default 4096); INF_QWEN35_CPU=1");
    println!("      (qwen35 dense CPU fallback); INF_Q35_BATCH (qwen35 dense prefill batch tokens, default 16,");
    println!("      0 = token-by-token); INF_Q35MOE_BATCH=0 (qwen35moe token-by-token prefill; default batch 16);");
    println!("      INF_SNAP_STRIDE (periodic prefix snapshot spacing in tokens,");
    println!("      default 16; 0 = off; run/bench default 0 because one-shot runs never reuse them)");
    println!("      / INF_SNAP_KEEP (max prefix snapshots kept, default 8, 1..=16);");
    println!("      INF_SNAP_DEBUG=1 (hybrid snapshot timings); INF_SPEC_DEBUG=1");
    println!("      (per-step spec diagnostics); INF_CPU_SHARE_DEBUG=1 (CPU-share timings); INF_MOE_PROF=1 etc.");
    println!("      Muse DFlash2: INF_DFLASH_THREADS (default INF_MUSE_THREADS/avail, max 16), INF_DFLASH_PROGRESS=1,");
    println!("      INF_DFLASH_DEBUG=1 (per-position candidates/scores); --spec draft --draft <dflash.gguf> --spec-k 14");
    println!("      for max blocks (greedy; snapshots/prefix reuse disabled while drafting).");
    println!("      Muse CPU backend: INF_MUSE_THREADS (default all logical CPUs, max 16; observed 16 best),");
    println!("      INF_MUSE_BATCH (batched prompt prefill chunk, default 16; 0/1 = token-by-token),");
    println!("      INF_MUSE_PROF=1 (per-token stage timings); INF_MUSE_Q8K=0 = raw f32 GPU activations;");
    println!("      INF_MUSE_GPU_ATTN=0 = host attention only, INF_MUSE_GPU_ATTN_MIN=n (default 64) = GPU attention");
    println!("      threshold; INF_MUSE_ATTN_PAR=0 / INF_MUSE_SILU_PAR=0 disable the parallel host attention");
    println!("      heads / CPU-layer SiLU; INF_MUSE_ECOQOS=1 leaves Windows power throttling on");
    println!("      (default off: Windows 11 EcoQoS otherwise parks a windowless process on ~2 cores after ~3 s).");
    println!("      Muse vision: INF_VISION_THREADS (default INF_MUSE_THREADS/avail, max 16),");
    println!("      INF_VISION_PROGRESS=1 (per-layer/total timings), INF_VISION_ONLY=1 (encode+dump, no text run),");
    println!("      INF_VISION_DUMP=<dir> writes raw f32 tensors (after_posemb/pre_ln/encoder_out/projected) for reference diffs.");
    println!("calibrate-specific flags: --out <path> (default <model>.profile.json), --max-new <n> (8),");
    println!("      --prompt <text> (repeatable), --prompts-file <path> (one prompt per line).");
    println!("serve-specific flags: --host <addr> (127.0.0.1), --port <n> (8080), --model-id <id>,");
    println!("      --max-tokens <n> (256), --think (default thinking on), --quiet.");
    println!("      --mmproj <mmproj.gguf> enables vision image_url parts (data: base64/,");
    println!("      file:///local path; no HTTP fetch) in /v1/chat/completions; --image-max-tokens <n> (1024).");
    println!("      serve also accepts the model/spec flags above: --spec prompt|draft|auto");
    println!("      [--draft <gguf>] [--spec-k n], --ctx, --threads, ...; greedy requests only");
    println!("      (temperature 0) use speculation; DFlash2 disables prefix reuse, prompt-lookup reuses.");
}

// ------------------------------------------------------------------ shared flag helpers

fn val<'a>(args: &'a [String], i: &mut usize, name: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("{name} needs a value"))
}

fn p_u32(s: &str, name: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|e| format!("bad {name} '{s}': {e}"))
}

fn p_u64(s: &str, name: &str) -> Result<u64, String> {
    s.parse::<u64>()
        .map_err(|e| format!("bad {name} '{s}': {e}"))
}

fn p_f32(s: &str, name: &str) -> Result<f32, String> {
    s.parse::<f32>()
        .map_err(|e| format!("bad {name} '{s}': {e}"))
}

#[derive(Clone, Debug)]
struct ModelFlags {
    ctx: Option<u32>,
    kv: KvFormat,
    chunk: u32,
    moe_chunk: u32,
    expert_cache_mib: u32,
    yarn_factor: Option<f32>,
    yarn_orig_max: u32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    yarn_mscale: f32,
    yarn_low: Option<f32>,
    yarn_high: Option<f32>,
    yarn_attn_factor: Option<f32>,
    no_yarn: bool,
    profile: Option<String>,
    spec_mode: SpecMode,
    draft_model: Option<String>,
    mtp_model: Option<String>,
    spec_k: u32,
    spec_ngram: u32,
    cpu_share: u32,
    dory_loops: Option<u32>,
    dory_gpu: Option<bool>,
    ngl: Option<u32>,
}

impl Default for ModelFlags {
    fn default() -> Self {
        Self {
            ctx: None,
            kv: KvFormat::Q8,
            chunk: 128,
            moe_chunk: 512,
            expert_cache_mib: 6144,
            yarn_factor: None,
            yarn_orig_max: 32768,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_mscale: 1.0,
            yarn_low: None,
            yarn_high: None,
            yarn_attn_factor: None,
            no_yarn: false,
            profile: None,
            spec_mode: SpecMode::Off,
            draft_model: None,
            mtp_model: None,
            spec_k: 4,
            spec_ngram: 3,
            cpu_share: 0,
            dory_loops: None,
            dory_gpu: None,
            ngl: None,
        }
    }
}

impl ModelFlags {
    fn to_opts(&self) -> ModelConfigOpts {
        ModelConfigOpts {
            ctx: self.ctx,
            kv: self.kv,
            chunk: self.chunk,
            moe_chunk: self.moe_chunk,
            expert_cache_mib: self.expert_cache_mib,
            yarn_factor: self.yarn_factor,
            yarn_orig_max: self.yarn_orig_max,
            yarn_beta_fast: self.yarn_beta_fast,
            yarn_beta_slow: self.yarn_beta_slow,
            yarn_mscale: self.yarn_mscale,
            yarn_low: self.yarn_low,
            yarn_high: self.yarn_high,
            yarn_attn_factor: self.yarn_attn_factor,
            no_yarn: self.no_yarn,
            profile: self.profile.clone(),
            spec_mode: self.spec_mode,
            draft_model: self.draft_model.clone(),
            mtp_model: self.mtp_model.clone(),
            spec_k: self.spec_k,
            spec_ngram: self.spec_ngram,
            cpu_share: self.cpu_share,
            dory_loops: self.dory_loops,
            dory_gpu: self.dory_gpu,
            ngl: self.ngl,
        }
    }
}

fn try_model_flag(mf: &mut ModelFlags, args: &[String], i: &mut usize) -> Result<bool, String> {
    let a = args[*i].as_str();
    match a {
        "--ctx" => mf.ctx = Some(p_u32(val(args, i, a)?, a)?),
        "--kv" => mf.kv = KvFormat::parse(val(args, i, a)?)?,
        "--chunk" => mf.chunk = p_u32(val(args, i, a)?, a)?,
        "--moe-chunk" => mf.moe_chunk = p_u32(val(args, i, a)?, a)?,
        "--expert-cache-mib" => mf.expert_cache_mib = p_u32(val(args, i, a)?, a)?,
        "--yarn-factor" => mf.yarn_factor = Some(p_f32(val(args, i, a)?, a)?),
        "--yarn-orig-max" => mf.yarn_orig_max = p_u32(val(args, i, a)?, a)?,
        "--yarn-beta-fast" => mf.yarn_beta_fast = p_f32(val(args, i, a)?, a)?,
        "--yarn-beta-slow" => mf.yarn_beta_slow = p_f32(val(args, i, a)?, a)?,
        "--yarn-mscale" => mf.yarn_mscale = p_f32(val(args, i, a)?, a)?,
        "--yarn-low" => mf.yarn_low = Some(p_f32(val(args, i, a)?, a)?),
        "--yarn-high" => mf.yarn_high = Some(p_f32(val(args, i, a)?, a)?),
        "--yarn-attn-factor" => mf.yarn_attn_factor = Some(p_f32(val(args, i, a)?, a)?),
        "--no-yarn" => mf.no_yarn = true,
        "--profile" => mf.profile = Some(val(args, i, a)?.to_string()),
        "--spec" => mf.spec_mode = SpecMode::parse(val(args, i, a)?)?,
        "--draft" | "--draft-model" => mf.draft_model = Some(val(args, i, a)?.to_string()),
        "--mtp" => mf.mtp_model = Some(val(args, i, a)?.to_string()),
        "--spec-k" | "--spec-draft-k" => mf.spec_k = p_u32(val(args, i, a)?, a)?,
        "--spec-ngram" => mf.spec_ngram = p_u32(val(args, i, a)?, a)?,
        "--cpu-share" => mf.cpu_share = p_u32(val(args, i, a)?, a)?,
        // Dory 2.0 (`dory2`) common flags: accepted by run/chat/serve/bench/
        // calibrate. `run` also has explicit arms that feed its dedicated
        // dory2 path; these cover the Session-based commands.
        "--loops" => mf.dory_loops = Some(p_u32(val(args, i, a)?, a)?),
        "--dory-gpu" => mf.dory_gpu = Some(true),
        "--dory-cpu" => mf.dory_gpu = Some(false),
        "--ngl" | "-ngl" => mf.ngl = Some(p_u32(val(args, i, a)?, a)?),
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_sampling_flag(
    p: &mut SamplingParams,
    args: &[String],
    i: &mut usize,
) -> Result<bool, String> {
    let a = args[*i].as_str();
    match a {
        "--temp" | "--temperature" => p.temperature = p_f32(val(args, i, a)?, a)?,
        "--top-k" => p.top_k = p_u32(val(args, i, a)?, a)?,
        "--top-p" | "--top_p" => p.top_p = p_f32(val(args, i, a)?, a)?,
        "--min-p" | "--min_p" => p.min_p = p_f32(val(args, i, a)?, a)?,
        "--repeat-penalty" | "--repetition-penalty" => {
            p.repeat_penalty = p_f32(val(args, i, a)?, a)?
        }
        "--presence-penalty" => p.presence_penalty = p_f32(val(args, i, a)?, a)?,
        "--frequency-penalty" => p.frequency_penalty = p_f32(val(args, i, a)?, a)?,
        "--seed" => p.seed = p_u64(val(args, i, a)?, a)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn stats_delta(before: Option<MoeStats>, after: Option<MoeStats>) -> Option<(u64, u64, u64)> {
    match (before, after) {
        (Some(a), Some(b)) => Some((
            b.hits - a.hits,
            b.misses - a.misses,
            b.bytes_uploaded - a.bytes_uploaded,
        )),
        _ => None,
    }
}

// ------------------------------------------------------------------ GGUF dump / tokenizer

fn cmd_q4(rest: &[String]) -> Result<(), String> {
    let path = rest
        .iter()
        .find(|s| !s.starts_with("--"))
        .map(|s| s.as_str())
        .ok_or("usage: inferdna2 q4 <model-gguf> [--ple-sample] (qwen4exp split set: pass either shard)")?;
    let g = GgufSet::open(path)?;
    let lines = inferdna2_engine::qwen4exp_plan(&g)?;
    for l in lines {
        println!("{l}");
    }
    if rest.iter().any(|a| a == "--ple-sample") {
        for l in inferdna2_engine::qwen4exp_ple_sample(&g)? {
            println!("{l}");
        }
    }
    Ok(())
}

fn cmd_flow(rest: &[String]) -> Result<(), String> {
    let path = rest
        .iter()
        .find(|s| !s.starts_with("--"))
        .map(|s| s.as_str())
        .ok_or("usage: inferdna2 flow <model.gguf> (any supported or planned model)")?;
    let g = GgufSet::open(path)?;
    for l in inferdna2_engine::flow_lines(&g, path)? {
        println!("{l}");
    }
    Ok(())
}

fn dump_gguf(path: &str, verbose: bool) -> Result<(), String> {
    let g = GgufSet::open(path)?;
    let p = g.primary();
    println!("file: {path}");
    if g.is_split() {
        println!(
            "split: {} shards, {} total tensors, {:.1} MiB total file size",
            g.split_count,
            g.total_tensors(),
            g.total_bytes() as f64 / 1048576.0
        );
        for (i, s) in g.shards.iter().enumerate() {
            println!(
                "  shard {}: {} ({} tensors, {:.1} MiB)",
                i + 1,
                s.path.display(),
                s.tensors.len(),
                s.file_size as f64 / 1048576.0
            );
        }
    }
    println!(
        "GGUF v{}, {} tensors, {} metadata keys, alignment {}, data offset {}",
        p.version,
        g.total_tensors(),
        p.metadata_order.len(),
        p.alignment,
        p.data_offset
    );
    println!(
        "file size: {:.1} MiB (sum of shards)",
        g.total_bytes() as f64 / 1048576.0
    );
    if let Some(arch) = g.architecture() {
        println!("architecture: {arch}");
    }

    println!("\n-- metadata --");
    for key in &p.metadata_order {
        let v = &p.metadata[key];
        match v {
            Value::Array(arr) => {
                let is_str = arr.iter().all(|x| matches!(x, Value::String(_)));
                if is_str {
                    let preview: Vec<&str> =
                        arr.iter().take(4).filter_map(|x| x.as_str()).collect();
                    println!(
                        "  {key}: array[string] len={} preview={:?}{}",
                        arr.len(),
                        preview,
                        if arr.len() > 4 { " ..." } else { "" }
                    );
                } else {
                    println!("  {key}: array len={}", arr.len());
                }
            }
            Value::String(s) => {
                let shown: String = s.chars().take(120).collect();
                println!(
                    "  {key}: {:?}{}",
                    shown,
                    if s.chars().count() > 120 { " ..." } else { "" }
                );
            }
            other => println!("  {key}: {other:?}"),
        }
    }

    if let (Some(tokens), Some(types)) = (
        g.get_string_array("tokenizer.ggml.tokens"),
        g.get_array("tokenizer.ggml.token_type"),
    ) {
        let mut hist: BTreeMap<i64, usize> = BTreeMap::new();
        for t in types {
            let v = t.as_i64().unwrap_or(-1);
            *hist.entry(v).or_default() += 1;
        }
        println!("\n-- tokenizer --");
        println!("  tokens: {}  token_type histogram: {:?}", tokens.len(), hist);
        for ty in hist.keys() {
            let samples: Vec<String> = tokens
                .iter()
                .zip(types.iter())
                .filter(|(_, t)| t.as_i64() == Some(*ty))
                .map(|(s, _)| s.clone())
                .take(8)
                .collect();
            println!("  type {ty}: {:?}", samples);
        }
    }

    println!("\n-- tensor type histogram --");
    let mut hist: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    let all = g.tensors();
    for (t, _) in &all {
        let e = hist.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.byte_size;
    }
    for (name, (count, bytes)) in &hist {
        println!("  {name:<10} count={count:<4} bytes={bytes}");
    }

    let verbose =
        verbose || std::env::var("INF_GGUF_TENSORS").ok().as_deref() == Some("1");
    println!("\n-- tensors --");
    for (i, (t, shard)) in all.iter().enumerate() {
        let layer_row = t.name.starts_with("blk.");
        let show = verbose
            || all.len() <= 64
            || !layer_row
            || t.name.starts_with("blk.0.");
        if show {
            println!(
                "  [{i:>3}] {:<42} {:?} {:<7} {:>10} B  ({} elems){}",
                t.name,
                t.dims,
                t.ty.name(),
                t.byte_size,
                t.n_elements,
                if g.is_split() {
                    format!(" s{}", shard + 1)
                } else {
                    String::new()
                }
            );
        }
    }
    let _ = GgmlType::Q4_K;
    Ok(())
}

fn cmd_tok(args: &[String]) -> Result<(), String> {
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 tok <model.gguf> <text...> [--chat] [--think] [--file <path>]".into());
    };
    let mut chat = false;
    let mut think = false;
    let mut file: Option<String> = None;
    let mut words: Vec<&str> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--chat" => chat = true,
            "--think" => think = true,
            "--file" => {
                i += 1;
                file = Some(
                    args.get(i)
                        .ok_or("--file needs a path")?
                        .clone(),
                );
            }
            a => words.push(a),
        }
        i += 1;
    }
    let text = match file {
        Some(path) => std::fs::read_to_string(&path)
            .map_err(|e| format!("read --file {path}: {e}"))?,
        None => words.join(" "),
    };
    let g = Gguf::open(model)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let full = if chat {
        tok.render_chat(
            &[ChatMessage {
                role: "user".into(),
                content: text.clone(),
                images: 0,
                ..Default::default()
            }],
            think,
        )?
    } else {
        text.clone()
    };
    let ids = tok.encode(&full);
    println!("special tokens: {}", tok.specials().len());
    println!("tokens ({}): {:?}", ids.len(), ids);
    let pieces: Vec<&str> = ids
        .iter()
        .map(|&i| tok.id_to_token(i).unwrap_or("?"))
        .collect();
    println!("pieces: {:?}", pieces);
    let dec = tok.decode(&ids);
    println!("decoded: {dec:?}");
    println!("roundtrip_ok: {}", dec == full);
    Ok(())
}

// ------------------------------------------------------------------ run

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VisionKind {
    Muse,
    Femto,
}

fn detect_vision_kind(mmproj: &str, arch: &str) -> Result<VisionKind, String> {
    let g = Gguf::open(mmproj)
        .map_err(|e| format!("open mmproj {mmproj}: {e}"))?;
    let proj = g.get_str("clip.vision.projector_type").unwrap_or("");
    let kind = match proj {
        "inkling2v" => VisionKind::Femto,
        "muse-glimmer-1.5" => VisionKind::Muse,
        other => {
            return Err(format!(
                "mmproj projector_type '{other}' unsupported (expected inkling2v or muse-glimmer-1.5)"
            ))
        }
    };
    let ok = match kind {
        VisionKind::Muse => matches!(arch, "muse-glimmer" | "muse_glimmer"),
        VisionKind::Femto => matches!(arch, "inkling2_loop" | "inkling2"),
    };
    if !ok {
        return Err(format!(
            "mmproj projector '{proj}' does not match architecture '{arch}'"
        ));
    }
    Ok(kind)
}

fn encode_images(
    mmproj: &str,
    paths: &[String],
    max_tokens: usize,
    arch: &str,
) -> Result<(Vec<VisionEmbeddings>, VisionKind), String> {
    let kind = detect_vision_kind(mmproj, arch)?;
    enum Model {
        Muse(MuseVision),
        Femto(FemtoVision),
    }
    let (model, summary, dims) = match kind {
        VisionKind::Muse => {
            let m = MuseVision::open(mmproj)?;
            let s = m.config_summary();
            (Model::Muse(m), s, 6656)
        }
        VisionKind::Femto => {
            let m = FemtoVision::open(mmproj)?;
            let s = m.config_summary();
            (Model::Femto(m), s, 2304)
        }
    };
    eprintln!("[vision] mmproj {mmproj} ({summary})");
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let t0 = Instant::now();
        let (w, h) = {
            let (_, w, h) = inferdna2_engine::load_image_rgb(std::path::Path::new(p))?;
            (w, h)
        };
        let emb = match &model {
            Model::Muse(m) => m.encode_file(std::path::Path::new(p), max_tokens)?,
            Model::Femto(m) => m.encode_file(std::path::Path::new(p), max_tokens)?,
        };
        eprintln!(
            "[vision] {}: {}x{} -> {}x{} px, {}x{} patches, {} image embeddings ({dims} dims) in {:.1} s",
            p,
            w,
            h,
            emb.width,
            emb.height,
            emb.grid_w,
            emb.grid_h,
            emb.n_out,
            t0.elapsed().as_secs_f64()
        );
        if std::env::var_os("INF_VISION_PROGRESS").is_some() && !emb.embeddings.is_empty() {
            let mn = emb.embeddings.iter().cloned().fold(f32::INFINITY, f32::min);
            let mx = emb.embeddings.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let rms = (emb.embeddings.iter().map(|&v| v * v as f32).sum::<f32>()
                / emb.embeddings.len() as f32).sqrt();
            eprintln!(
                "[vision] projected min={mn:.5} max={mx:.5} rms={rms:.5} first8={:?}",
                &emb.embeddings[..8.min(emb.embeddings.len())]
            );
        }
        out.push(emb);
    }
    Ok((out, kind))
}

fn expand_vision_placeholders(
    tokens: Vec<u32>,
    images: &[VisionEmbeddings],
    kind: VisionKind,
) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
    match kind {
        VisionKind::Muse => expand_image_placeholders(tokens, images),
        VisionKind::Femto => expand_femto_image_placeholders(tokens, images),
    }
}

/// One-shot `run`/`bench` prefill never reuses prefix snapshots, yet the
/// default `INF_SNAP_STRIDE=16` would copy the KV/GDN state to host up to 8
/// times during a single prefill (~150 ms at 64 tokens, ~490 ms at 512).
/// Default snapshots off for these commands unless the caller asked for them.
fn one_shot_no_snapshots() {
    if std::env::var_os("INF_SNAP_STRIDE").is_none() {
        // SAFETY: called at command entry before any threads are spawned.
        unsafe { std::env::set_var("INF_SNAP_STRIDE", "0") };
    }
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    one_shot_no_snapshots();
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 run <model.gguf> [--prompt TEXT] [--max-new N] ...".into());
    };
    let mut mf = ModelFlags::default();
    let mut prompt: Option<String> = None;
    let mut prompt_ids: Option<Vec<u32>> = None;
    let mut ids_file: Option<String> = None;
    let mut prompt_file: Option<String> = None;
    let mut max_new: usize = 8;
    let mut raw = false;
    let mut think = false;
    let mut dump_logits = false;
    let mut token_ids = false;
    let mut sampling = SamplingParams::default();
    let mut stops: Vec<String> = Vec::new();
    let mut stop_ids: Vec<u32> = Vec::new();
    let mut mmproj: Option<String> = None;
    let mut image_paths: Vec<String> = Vec::new();
    let mut image_max_tokens: usize = 1024;
    let mut dory_loops: u32 = 0;
    let mut dory_gpu: Option<bool> = None;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--prompt" => prompt = Some(val(args, &mut i, a)?.to_string()),
            "--prompt-file" => prompt_file = Some(val(args, &mut i, a)?.to_string()),
            "--prompt-ids" => {
                let s = val(args, &mut i, a)?;
                prompt_ids = Some(
                    s.split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| x.trim().parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| format!("bad --prompt-ids: {e}"))?,
                );
            }
            "--max-new" => max_new = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--ids-file" => ids_file = Some(val(args, &mut i, a)?.to_string()),
            "--raw" => raw = true,
            "--think" => think = true,
            "--dump-logits" => dump_logits = true,
            "--token-ids" => token_ids = true,
            "--stop" => stops.push(val(args, &mut i, a)?.to_string()),
            "--stop-id" => stop_ids.push(p_u32(val(args, &mut i, a)?, a)?),
            "--mmproj" => mmproj = Some(val(args, &mut i, a)?.to_string()),
            "--image" => image_paths.push(val(args, &mut i, a)?.to_string()),
            "--image-max-tokens" => {
                image_max_tokens = p_u32(val(args, &mut i, a)?, a)?.max(4) as usize
            }
            "--femto-gpu" => unsafe {
                // Round 131: opt-in GPU forward for inkling2_loop (default
                // off; equivalent to INF_FEMTO_GPU=1). Falls back to CPU if
                // the Vulkan device/alloc is unavailable.
                std::env::set_var("INF_FEMTO_GPU", "1");
            },
            "--femto-cpu" => unsafe {
                // Round 133: GPU is the default for inkling2_loop in
                // run/chat/serve; force the CPU reference.
                std::env::set_var("INF_FEMTO_GPU", "0");
            },
            "--loops" => {
                // Dory 2.0 (`dory2`): loop count override (1..=max_loops);
                // default uses the GGUF `dory2.num_loops` (4).
                dory_loops = p_u32(val(args, &mut i, a)?, a)?;
            }
            "--dory-gpu" => {
                // Dory 2.0: force the Vulkan engine (default; also INF_DORY_GPU=1).
                dory_gpu = Some(true);
            }
            "--dory-cpu" => {
                // Dory 2.0: force the CPU f32 reference (oracle/slow path).
                dory_gpu = Some(false);
            }
            _ => {
                if try_sampling_flag(&mut sampling, args, &mut i)? {
                    i += 1;
                    continue;
                }
                if try_model_flag(&mut mf, args, &mut i)? {
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{a}' (try `inferdna2 --help`)"));
            }
        }
        i += 1;
    }
    // Round 138 Dory-in-inf: `dory2` runs through the CPU f32 reference first
    // (the Vulkan engine is a later round); bypass Session/Vulkan setup.
    {
        let g = Gguf::open(model)?;
        let cfg0 = inferdna2_model::ModelConfig::from_gguf(&g)?;
        if cfg0.arch == "dory2" {
            return cmd_dory2_cpu(
                &g,
                cfg0,
                model,
                prompt,
                prompt_ids,
                ids_file,
                max_new,
                raw,
                think,
                token_ids,
                dump_logits,
                dory_loops,
                dory_gpu,
            );
        }
    }
    let mut sess = Session::open(model, &mf.to_opts())?;
    let cfg = sess.cfg.clone();
    let mut image_ranges: Vec<(usize, Vec<f32>)> = Vec::new();
    let prompt_ids = if let Some(ids) = prompt_ids {
        ids
    } else if let Some(path) = ids_file {
        let s = std::fs::read_to_string(&path)
            .map_err(|e| format!("read --ids-file {path}: {e}"))?;
        s.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|x| !x.is_empty())
            .map(|x| x.parse::<u32>().map_err(|e| format!("bad id in {path}: {e}")))
            .collect::<Result<Vec<_>, _>>()?
    } else if !image_paths.is_empty() {
        if raw {
            return Err("--image requires chat-template rendering (remove --raw)".into());
        }
        if !matches!(cfg.arch.as_str(), "muse-glimmer" | "muse_glimmer" | "inkling2_loop" | "inkling2") {
            return Err("--image is supported only for the muse-glimmer and inkling2_loop architectures".into());
        }
        let mm = mmproj
            .as_deref()
            .ok_or("--image requires --mmproj <mmproj.gguf>")?;
        let text = prompt.unwrap_or_else(|| "Describe this image.".to_string());
        let (imgs, kind) = encode_images(mm, &image_paths, image_max_tokens, &cfg.arch)?;
        if std::env::var_os("INF_VISION_ONLY").is_some() {
            return Ok(());
        }
        let base = sess.encode_messages(
            &[ChatMessage {
                role: "user".into(),
                content: text,
                images: image_paths.len(),
                ..Default::default()
            }],
            think,
        )?;
        let (ids, ranges) = expand_vision_placeholders(base, &imgs, kind)?;
        image_ranges = ranges;
        ids
    } else {
        let text = if let Some(path) = prompt_file.as_deref() {
            std::fs::read_to_string(path)
                .map_err(|e| format!("read --prompt-file {path}: {e}"))?
        } else {
            prompt.unwrap_or_else(|| "Hello".to_string())
        };
        if raw {
            sess.tok.encode(&text)
        } else {
            sess.encode_messages(
                &[ChatMessage {
                    role: "user".into(),
                    content: text,
                    images: 0,
                    ..Default::default()
                }],
                think,
            )?
        }
    };
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    sess.runner.set_image_embeddings(image_ranges)?;
    if prompt_ids.len() as u32 >= sess.ctx {
        return Err(format!(
            "prompt ({} tokens) does not fit in --ctx {}",
            prompt_ids.len(),
            sess.ctx
        ));
    }
    let yarn_str = sess.yarn_str();
    if cfg.is_moe {
        eprintln!(
            "[moe] {} layers, hidden {}, heads {}/{}, experts top-{}/{}, moe_ffn {}, vocab {}; kv={} ctx={} yarn={}; prompt {} tokens",
            cfg.n_layers, cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.n_experts_used,
            cfg.n_experts, cfg.moe_ffn, cfg.vocab, sess.kv.name(), sess.ctx, yarn_str,
            prompt_ids.len()
        );
    } else {
        eprintln!(
            "[inferdna2] {} layers, hidden {}, heads {}/{}, vocab {}; kv={} ctx={} chunk={} yarn={}; prompt {} tokens",
            cfg.n_layers, cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.vocab,
            sess.kv.name(), sess.ctx, sess.runner.chunk_size(), yarn_str, prompt_ids.len()
        );
        if cfg.arch == "qwen35" {
            let force_cpu = std::env::var("INF_QWEN35_CPU")
                .map(|v| v != "0")
                .unwrap_or(false);
            let gpu = !force_cpu
                && std::env::var("INF_QWEN35_GPU")
                    .map(|v| v != "0")
                    .unwrap_or(true);
            if gpu {
                eprintln!(
            "[inferdna2] qwen35 Vulkan backend (batched prefill; MTP optional via --spec mtp)"
                );
            } else {
                eprintln!(
                    "[inferdna2] qwen35 CPU backend (f32 weights/KV/SSM state; ~2.4 s/token; INF_QWEN35_CPU=1 fallback)"
                );
            }
        }
    }
    if cfg.arch == "muse-glimmer" || cfg.arch == "muse_glimmer" {
        eprintln!(
        "[inferdna2] muse-glimmer backend (mmap weights, Q8_K AVX2 GEMV; shared-decode many-token IQ3_XXS prefill; Vulkan layer offload via --ngl; prompt-lookup / DFlash2 spec via --spec prompt|draft)"
        );
    }
    if cfg.arch == "deepseek4" {
        eprintln!(
            "[inferdna2] deepseek4 CPU reference backend (mmap split GGUF, on-demand row dequantization, mHC + absorbed MLA + MoE; INF_DS4_PROF=1 for layer timings)"
        );
    }
    if dump_logits {
        sess.reset();
        sess.runner.prefill(&prompt_ids)?;
        let logits = sess.runner.logits();
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        for &j in idx.iter().take(5) {
            println!(
                "logit {} {:.6} {:?}",
                j,
                logits[j],
                sess.tok.id_to_token(j as u32).unwrap_or("?")
            );
        }
        // Optional full post-softcap logit vector (f32 LE) for oracle comparison.
        if let Ok(path) = std::env::var("INF_LOGITS_OUT") {
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&path, &bytes)
                .map_err(|e| format!("write --dump-logits output '{path}': {e}"))?;
            eprintln!(
                "[inferdna2] wrote {} logits (f32 LE) to {path}",
                logits.len()
            );
        }
    }
    let params = inferdna2_serve::session::GenParams {
        max_new,
        sampling,
        stop_strings: stops,
        stop_token_ids: stop_ids,
        stop_on_eos: true,
        ..Default::default()
    };
    let mut prev = String::new();
    let mut cb = |_tok: u32, visible: &str| {
        let clean = inferdna2_serve::session::stream_visible(visible);
        let d = inferdna2_serve::session::stream_delta(&prev, clean);
        if !d.is_empty() {
            print!("{d}");
            let _ = std::io::stdout().flush();
        }
        prev = clean.to_string();
    };
    let t0 = Instant::now();
    let res = sess.generate(&prompt_ids, &params, &mut cb)?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let _ = total_ms;
    println!();
    if token_ids {
        println!("generated ids: {:?}", res.tokens);
    }
    if res.cached_tokens > 0 {
        eprintln!(
            "[inferdna2] prompt processed in {:.1} ms ({:.1} tok/s; {} cached, {} new)",
            res.prefill_ms,
            res.prefill_tokens as f64 / (res.prefill_ms / 1000.0).max(1e-9),
            res.cached_tokens,
            res.prefill_tokens
        );
    } else {
        eprintln!(
            "[inferdna2] prompt processed in {:.1} ms ({:.1} tok/s)",
            res.prefill_ms,
            res.prompt_tokens as f64 / (res.prefill_ms / 1000.0).max(1e-9)
        );
    }
    let steps = decode_steps(res.tokens.len(), res.spec_drafted);
    eprintln!(
        "[inferdna2] generated {} tokens in {:.1} ms ({:.1} tok/s); decode_step avg {:.1} ms",
        res.tokens.len(),
        res.decode_ms,
        steps as f64 / (res.decode_ms / 1000.0).max(1e-9),
        res.decode_ms / steps as f64
    );
    if res.spec_drafted > 0 {
        eprintln!(
            "[spec] drafted {} tokens, accepted {} ({:.1}%)",
            res.spec_drafted,
            res.spec_accepted,
            100.0 * res.spec_accepted as f64 / res.spec_drafted as f64
        );
    }
    if let Some(st) = sess.runner.stats() {
        eprintln!("[moe] {}", st.summary());
    }
    Ok(())
}

/// Qwen4 MTP draft probe: run the target greedy trajectory, then the
/// standalone MTP head over it and report per-round greedy acceptance and
/// draft latency. Target speculation itself (batched verify + rollback) is not
/// performed here; this validates the MTP math and measures the acceptance and
/// draft-cost inputs of the MTP round model.
fn cmd_mtpcheck(args: &[String]) -> Result<(), String> {
    let Some(model) = args.first() else {
        return Err(
            "usage: inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf> [--prompt TEXT] [--prompt-ids a,b,c] [--max-new N] [--ctx N] [--draft-k K] [--debug]".into(),
        );
    };
    let mut mtp_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut prompt_ids: Option<Vec<u32>> = None;
    let mut max_new: usize = 16;
    let mut ctx: usize = 4096;
    let mut draft_k: usize = 3;
    let mut debug = false;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--mtp" => mtp_path = Some(val(args, &mut i, a)?.to_string()),
            "--prompt" => prompt = Some(val(args, &mut i, a)?.to_string()),
            "--prompt-ids" => {
                let s = val(args, &mut i, a)?;
                prompt_ids = Some(
                    s.split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| x.trim().parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| format!("bad --prompt-ids: {e}"))?,
                );
            }
            "--max-new" => max_new = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--ctx" => ctx = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--draft-k" => draft_k = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--debug" => debug = true,
            _ => return Err(format!("unknown option '{a}'")),
        }
        i += 1;
    }
    let mtp_path = mtp_path.ok_or("mtpcheck requires --mtp <mtp.gguf>")?;
    if max_new == 0 {
        return Err("--max-new must be >= 1".into());
    }
    let g = Gguf::open(model)?;
    let cfg = inferdna2_model::ModelConfig::from_gguf(&g)?;
    if cfg.arch != "qwen4exp" {
        return Err(format!(
            "mtpcheck: target arch '{}' is not qwen4exp",
            cfg.arch
        ));
    }
    let tok = Tokenizer::from_gguf(&g)?;
    let prompt_ids = if let Some(ids) = prompt_ids {
        ids
    } else {
        let text = prompt.unwrap_or_else(|| "The capital of France is".to_string());
        tok.encode(&text)
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    let prompt_len = prompt_ids.len();
    let mut tgt = Qwen4Cpu::open_with_ctx(model, ctx)?;
    tgt.set_max_ctx(ctx);
    tgt.reset();
    eprintln!(
        "[qwen4-mtp] target: {} prompt tokens, max_new {}, ctx {} (gpu={}, host_moe={})",
        prompt_len,
        max_new,
        ctx,
        tgt.gpu_enabled(),
        std::env::var_os("INF_QWEN4_HOST_MOE").is_some()
    );
    let mut mtp = Qwen4Mtp::open(&cfg, &mtp_path)?;
    // Target greedy trajectory. Every step runs the head so the final residual
    // (MTP h_nextn) is available for every position the drafts need.
    let mut h_rows: Vec<Vec<f32>> = Vec::with_capacity(prompt_len + max_new);
    let mut logits: Vec<f32> = Vec::new();
    let t_pre = Instant::now();
    for &t in &prompt_ids {
        tgt.decode_token(t)?;
        h_rows.push(tgt.last_residual()?);
        logits = tgt.logits();
    }
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let mut gen_toks: Vec<u32> = Vec::with_capacity(max_new);
    let mut decode_ms = 0f64;
    let mut decode_n = 0usize;
    for _ in 0..max_new {
        let t = argmax(&logits);
        gen_toks.push(t);
        if gen_toks.len() >= max_new {
            break;
        }
        let ts = Instant::now();
        tgt.decode_token(t)?;
        decode_ms += ts.elapsed().as_secs_f64() * 1000.0;
        decode_n += 1;
        logits = tgt.logits();
        h_rows.push(tgt.last_residual()?);
    }
    let mut all = prompt_ids.clone();
    all.extend_from_slice(&gen_toks);
    let target_text = tok.decode(&gen_toks);
    let per_step = decode_ms / decode_n.max(1) as f64;
    println!("[qwen4-mtp] target greedy ids: {:?}", gen_toks);
    println!("[qwen4-mtp] target text: {:?}", target_text);
    eprintln!(
        "[qwen4-mtp] target prefill {} tok in {:.1} ms; decode {} steps in {:.1} ms ({:.1} ms/tok)",
        prompt_len, prefill_ms, decode_n, decode_ms, per_step
    );
    let te = Instant::now();
    let ev = evaluate_mtp(&mut mtp, &all, &h_rows, prompt_len, draft_k, debug)?;
    let eval_ms = te.elapsed().as_secs_f64() * 1000.0;
    let rounds = ev.rounds.len().max(1);
    let emitted = ev.covered.saturating_sub(prompt_len);
    let round_stats: Vec<String> = ev
        .rounds
        .iter()
        .map(|r| format!("{}/{}", r.accepted, r.drafts.len()))
        .collect();
    let mtp_only = ev.accepted.saturating_sub(ev.rounds.len());
    println!(
        "[qwen4-mtp] draft_k={draft_k} ({} drafted tokens/round incl. anchor): rounds={} drafted={} accepted={} ({:.1}%) emitted={} tokens/round={:.2} MTP-accepted-after-anchor={} ({} per round)",
        draft_k + 1,
        ev.rounds.len(),
        ev.drafted,
        ev.accepted,
        100.0 * ev.accepted as f64 / ev.drafted.max(1) as f64,
        emitted,
        emitted as f64 / rounds as f64,
        mtp_only,
        mtp_only as f64 / rounds as f64
    );
    println!("[qwen4-mtp] per-round accepted/drafted: {}", round_stats.join(" "));
    let draft_per = ev.draft_ms / ev.drafted.max(1) as f64;
    println!(
        "[qwen4-mtp] MTP draft (host reference): {:.0} ms total, {:.1} ms/draft, {:.1} ms/round; eval total {:.0} ms",
        ev.draft_ms,
        draft_per,
        ev.draft_ms / rounds as f64,
        eval_ms
    );
    // Round cost model: baseline for the same emitted tokens = emitted * target_step.
    // Round cost = batched target verify (k+1 rows) + drafted * draft_per.
    let baseline_round_ms = (emitted as f64 / rounds as f64) * per_step;
    let mtp_round_ms = ev.draft_ms / rounds as f64;
    let verify_budget_ms = baseline_round_ms - mtp_round_ms;
    let rows = draft_k as f64 + 1.0;
    println!(
        "[qwen4-mtp] cost model: target {:.1} ms/tok; emitted {:.2} tok/round; baseline {:.1} ms/round; draft {:.1} ms/round; batched verify budget {:.1} ms/round ({:.1} ms per verified row, {:.0}% of target step)",
        per_step,
        emitted as f64 / rounds as f64,
        baseline_round_ms,
        mtp_round_ms,
        verify_budget_ms,
        verify_budget_ms / rows,
        100.0 * verify_budget_ms / (rows * per_step.max(1e-9))
    );
    Ok(())
}

/// Dory 2.0 (`dory2`) run path (`inferdna2 run dory.gguf ...`): Vulkan engine by
/// default, CPU f32 reference with `--dory-cpu` / `INF_DORY_GPU=0`.
///
/// Raw prompts match llama.cpp-fork raw completion (`--raw`); non-raw renders
/// the GGUF `tokenizer.chat_template` (pixtral tokenizer). Greedy only for now
/// (matching the oracle harness). Env: `INF_DORY_LOOPS` (1..=4),
/// `INF_DORY_KV_MODE` (`per_loop`/`last_loop`), `INF_DORY_THREADS` (CPU ref),
/// `INF_DORY_CTX` (GPU KV size, default 4096).
fn cmd_dory2_cpu(
    g: &Gguf,
    cfg: inferdna2_model::ModelConfig,
    model: &str,
    prompt: Option<String>,
    prompt_ids: Option<Vec<u32>>,
    ids_file: Option<String>,
    max_new: usize,
    raw: bool,
    think: bool,
    token_ids: bool,
    dump_logits: bool,
    loops_override: u32,
    gpu_flag: Option<bool>,
) -> Result<(), String> {
    let d = cfg
        .dory
        .as_ref()
        .ok_or("dory2: ModelConfig has no dory2 section")?;
    let tok = Tokenizer::from_gguf(g)?;
    let pids = if let Some(ids) = prompt_ids {
        ids
    } else if let Some(path) = ids_file {
        let s = std::fs::read_to_string(&path)
            .map_err(|e| format!("read --ids-file {path}: {e}"))?;
        s.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|x| !x.is_empty())
            .map(|x| x.parse::<u32>().map_err(|e| format!("bad id in {path}: {e}")))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let text = prompt.unwrap_or_else(|| "Hello".to_string());
        if raw {
            tok.encode(&text)
        } else {
            let rendered = tok.render_chat(
                &[ChatMessage {
                    role: "user".into(),
                    content: text,
                    images: 0,
                    ..Default::default()
                }],
                think,
            )?;
            tok.encode(&rendered)
        }
    };
    if pids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    if pids.len() + max_new.max(1) > cfg.context_length as usize {
        return Err(format!(
            "prompt ({} tokens) + max_new {} exceeds dory2.context_length {}",
            pids.len(),
            max_new.max(1),
            cfg.context_length
        ));
    }
    let loops = if loops_override > 0 {
        loops_override
    } else {
        std::env::var("INF_DORY_LOOPS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
    };
    let kv_mode = std::env::var("INF_DORY_KV_MODE").ok();
    let gpu = gpu_flag.unwrap_or_else(|| {
        std::env::var("INF_DORY_GPU")
            .map(|v| v != "0")
            .unwrap_or(true)
    });
    let n_predict = max_new.max(1);
    let res = if gpu {
        let ctx = std::env::var("INF_DORY_CTX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4096)
            .max(pids.len() + n_predict + 4);
        let mut eng = inferdna2_engine::Dory2Gpu::load(model, loops, kv_mode.as_deref(), ctx)?;
        eprintln!(
            "[inferdna2] dory2 Vulkan engine: {} physical layers ({} virtual at L={}), kv_mode={}, {} KV slots, {} per-virtual-layer GDP states, max_ctx {}; prompt {} tokens",
            cfg.n_layers,
            eng.virtual_layers(),
            eng.loop_count(),
            eng.kv_cache_mode(),
            eng.n_kv_slots(),
            eng.n_gdp_states(),
            eng.max_ctx(),
            pids.len()
        );
        eng.generate_greedy(&pids, n_predict, dump_logits)?
    } else {
        let mut eng = inferdna2_engine::Dory2Cpu::load_with(model, loops, kv_mode.as_deref())?;
        eprintln!(
            "[inferdna2] dory2 CPU f32 reference: {} physical layers ({} virtual at L={}), kv_mode={}, {} KV slots, {} per-virtual-layer GDP states, {} threads; prompt {} tokens",
            cfg.n_layers,
            eng.virtual_layers(),
            eng.loop_count(),
            eng.kv_cache_mode(),
            eng.n_kv_slots(),
            eng.n_gdp_states(),
            eng.threads(),
            pids.len()
        );
        eng.generate_greedy(&pids, n_predict, dump_logits)?
    };
    if dump_logits {
        let logits = &res.logits[..res.n_vocab.min(res.logits.len())];
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        for &j in idx.iter().take(5) {
            println!(
                "logit {} {:.6} {:?}",
                j,
                logits[j],
                tok.id_to_token(j as u32).unwrap_or("?")
            );
        }
        if let Ok(path) = std::env::var("INF_LOGITS_OUT") {
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&path, &bytes)
                .map_err(|e| format!("write --dump-logits output '{path}': {e}"))?;
            eprintln!(
                "[inferdna2] wrote {} logits (f32 LE) to {path}",
                logits.len()
            );
        }
    }
    let text = tok.decode(&res.generated_ids);
    print!("{text}");
    println!();
    if token_ids {
        println!("generated ids: {:?}", res.generated_ids);
    }
    eprintln!(
        "[inferdna2] prompt processed in {:.1} ms ({:.1} tok/s)",
        res.prefill_seconds * 1000.0,
        pids.len() as f64 / res.prefill_seconds.max(1e-9)
    );
    let steps = decode_steps(res.generated_ids.len(), 0);
    let decode_ms = res.decode_seconds * 1000.0;
    eprintln!(
        "[inferdna2] generated {} tokens in {:.1} ms ({:.1} tok/s); decode_step avg {:.1} ms",
        res.generated_ids.len(),
        decode_ms,
        steps as f64 / res.decode_seconds.max(1e-9),
        decode_ms / steps as f64
    );
    let _ = d;
    Ok(())
}

// ------------------------------------------------------------------ chat

fn cmd_chat(args: &[String]) -> Result<(), String> {
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 chat <model.gguf> [--think] [--max-new N] ...".into());
    };
    let mut mf = ModelFlags::default();
    let mut max_new: usize = 512;
    let mut think = false;
    let mut sampling = SamplingParams {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        ..SamplingParams::default()
    };
    let mut stops: Vec<String> = Vec::new();
    let mut stop_ids: Vec<u32> = Vec::new();
    let mut mmproj: Option<String> = None;
    let mut image_paths: Vec<String> = Vec::new();
    let mut image_max_tokens: usize = 1024;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--max-new" => max_new = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--think" => think = true,
            "--stop" => stops.push(val(args, &mut i, a)?.to_string()),
            "--stop-id" => stop_ids.push(p_u32(val(args, &mut i, a)?, a)?),
            "--mmproj" => mmproj = Some(val(args, &mut i, a)?.to_string()),
            "--image" => image_paths.push(val(args, &mut i, a)?.to_string()),
            "--image-max-tokens" => {
                image_max_tokens = p_u32(val(args, &mut i, a)?, a)?.max(4) as usize
            }
            "--femto-gpu" => unsafe {
                std::env::set_var("INF_FEMTO_GPU", "1");
            },
            "--femto-cpu" => unsafe {
                std::env::set_var("INF_FEMTO_GPU", "0");
            },
            _ => {
                if try_sampling_flag(&mut sampling, args, &mut i)? {
                    i += 1;
                    continue;
                }
                if try_model_flag(&mut mf, args, &mut i)? {
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{a}' (try `inferdna2 --help`)"));
            }
        }
        i += 1;
    }
    let mut sess = Session::open(model, &mf.to_opts())?;
    let cfg = sess.cfg.clone();
    eprintln!(
        "[chat] {} model; {} layers, hidden {}, heads {}/{}, vocab {}; kv={} ctx={} yarn={} template={}",
        if cfg.is_moe { "MoE" } else { "dense" },
        cfg.n_layers,
        cfg.hidden,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab,
        sess.kv.name(),
        sess.ctx,
        sess.yarn_str(),
        if sess.tok.chat_template().is_some() {
            "GGUF Jinja"
        } else {
            "built-in Qwen3 fallback"
        }
    );
    eprintln!("[chat] commands: /exit /quit /clear /think ; Ctrl-C or EOF exits");
    let mut image_data: Vec<VisionEmbeddings> = Vec::new();
    let mut vision_kind = VisionKind::Muse;
    if !image_paths.is_empty() {
        if !matches!(cfg.arch.as_str(), "muse-glimmer" | "muse_glimmer" | "inkling2_loop" | "inkling2") {
            return Err("--image is supported only for the muse-glimmer and inkling2_loop architectures".into());
        }
        let mm = mmproj
            .as_deref()
            .ok_or("--image requires --mmproj <mmproj.gguf>")?;
        let (imgs, kind) = encode_images(mm, &image_paths, image_max_tokens, &cfg.arch)?;
        image_data = imgs;
        vision_kind = kind;
    }
    let mut history: Vec<ChatMessage> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let n = stdin
            .read_line(&mut line)
            .map_err(|e| format!("read stdin: {e}"))?;
        if n == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" | "/q" => break,
            "/clear" => {
                history.clear();
                image_data.clear();
                let _ = sess.runner.set_image_embeddings(Vec::new());
                sess.reset();
                println!("[conversation cleared]");
                continue;
            }
            "/think" => {
                think = !think;
                println!("[thinking {}]", if think { "on" } else { "off" });
                continue;
            }
            _ => {}
        }
        history.push(ChatMessage {
            role: "user".into(),
            content: line.to_string(),
            images: if history.is_empty() && !image_data.is_empty() {
                image_data.len()
            } else {
                0
            },
            ..Default::default()
        });
        let prompt_ids = match sess.encode_messages(&history, think) {
            Ok(base) => {
                if image_data.is_empty() {
                    let _ = sess.runner.set_image_embeddings(Vec::new());
                    base
                } else {
                    match expand_vision_placeholders(base, &image_data, vision_kind) {
                        Ok((ids, ranges)) => {
                            if let Err(e) = sess.runner.set_image_embeddings(ranges) {
                                eprintln!("[chat] image wiring error: {e}");
                                history.pop();
                                continue;
                            }
                            ids
                        }
                        Err(e) => {
                            eprintln!("[chat] image prompt error: {e}");
                            history.pop();
                            continue;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[chat] template error: {e}");
                history.pop();
                continue;
            }
        };
        if prompt_ids.len() >= sess.ctx as usize {
            eprintln!(
                "[chat] conversation ({} tokens) exceeds context {}; use /clear",
                prompt_ids.len(),
                sess.ctx
            );
            history.pop();
            continue;
        }
        let mut s = sampling.clone();
        if s.seed == 0 {
            s.seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1);
        }
        let params = inferdna2_serve::session::GenParams {
            max_new,
        sampling: s,
        stop_strings: stops.clone(),
        stop_token_ids: stop_ids.clone(),
        stop_on_eos: true,
        ..Default::default()
    };
        print!("assistant> ");
        let _ = std::io::stdout().flush();
        let mut prev = String::new();
        let mut cb = |_tok: u32, visible: &str| {
            let clean = inferdna2_serve::session::stream_visible(visible);
            let d = inferdna2_serve::session::stream_delta(&prev, clean);
            if !d.is_empty() {
                print!("{d}");
                let _ = std::io::stdout().flush();
            }
            prev = clean.to_string();
        };
        match sess.generate(&prompt_ids, &params, &mut cb) {
            Ok(res) => {
                println!();
                let steps = decode_steps(res.tokens.len(), res.spec_drafted);
                eprintln!(
                    "[chat] prompt {} tok ({} cached, {} new, {:.0} ms), generated {} tok in {:.0} ms ({:.1} tok/s){}",
                    res.prompt_tokens,
                    res.cached_tokens,
                    res.prefill_tokens,
                    res.prefill_ms,
                    res.tokens.len(),
                    res.decode_ms,
                    steps as f64 / (res.decode_ms / 1000.0).max(1e-9),
                    if res.finish_reason == "stop" { "" } else { " [length]" }
                );
                if res.spec_drafted > 0 {
                    eprintln!(
                        "[spec] drafted {} tokens, accepted {} ({:.1}%)",
                        res.spec_drafted,
                        res.spec_accepted,
                        100.0 * res.spec_accepted as f64 / res.spec_drafted as f64
                    );
                }
                if let Some(st) = sess.runner.stats() {
                    eprintln!("[moe] {}", st.summary());
                }
                history.push(ChatMessage {
                    role: "assistant".into(),
                    content: res.text,
                    images: 0,
                    ..Default::default()
                });
            }
            Err(e) => {
                eprintln!("\n[chat] generation error: {e}");
                history.pop();
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ bench / profile

fn cmd_bench(args: &[String]) -> Result<(), String> {
    one_shot_no_snapshots();
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 bench <model.gguf> [--prompt TEXT]... [--max-new N] [--runs N] [--json]".into());
    };
    let mut mf = ModelFlags::default();
    let mut prompts: Vec<String> = Vec::new();
    let mut max_new: usize = 32;
    let mut runs: usize = 2;
    let mut raw = true;
    let mut think = false;
    let mut json = false;
    let mut sampling = SamplingParams::default();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--prompt" => prompts.push(val(args, &mut i, a)?.to_string()),
            "--max-new" => max_new = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--runs" => runs = p_u32(val(args, &mut i, a)?, a)?.max(1) as usize,
            "--raw" => raw = true,
            "--chat" => raw = false,
            "--think" => think = true,
            "--json" => json = true,
            _ => {
                if try_sampling_flag(&mut sampling, args, &mut i)? {
                    i += 1;
                    continue;
                }
                if try_model_flag(&mut mf, args, &mut i)? {
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{a}' (try `inferdna2 --help`)"));
            }
        }
        i += 1;
    }
    if prompts.is_empty() {
        prompts = vec![
            "The capital of France is".to_string(),
            "Once upon a time, in a small village by the sea,".to_string(),
        ];
    }
    let mut sess = Session::open(model, &mf.to_opts())?;
    let cfg = sess.cfg.clone();
    let yarn_str = sess.yarn_str();
    let params = inferdna2_serve::session::GenParams {
        max_new,
        sampling,
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        stop_on_eos: true,
        ..Default::default()
    };
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut agg_prompt = 0usize;
    let mut agg_gen = 0usize;
    let mut agg_steps = 0usize;
    let mut agg_prefill_ms = 0.0f64;
    let mut agg_decode_ms = 0.0f64;
    if !json {
        eprintln!(
            "[bench] model {model}; {} model, {} layers, hidden {}, experts {}/{} top-{}; kv={} ctx={} yarn={}; runs={} max_new={}",
            if cfg.is_moe { "MoE" } else { "dense" },
            cfg.n_layers,
            cfg.hidden,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.n_experts_used,
            sess.kv.name(),
            sess.ctx,
            yarn_str,
            runs,
            max_new
        );
        println!(
            "{:<4} {:<34} {:>5} {:>5} {:>12} {:>10} {:>9} {:>8} {:>7} {:>9}",
            "run", "prompt", "ptok", "gtok", "prefill t/s", "prefill ms", "gen t/s", "ms/tok", "hit%", "MB/tok"
        );
    }
    for (pi, text) in prompts.iter().enumerate() {
        let ids = if raw {
            sess.tok.encode(text)
        } else {
            sess.encode_messages(
                &[ChatMessage {
                    role: "user".into(),
                    content: text.clone(),
                    images: 0,
                    ..Default::default()
                }],
                think,
            )?
        };
        if ids.is_empty() {
            return Err(format!("bench: prompt {pi} produced zero tokens"));
        }
        for r in 0..runs {
            // Benchmarks measure cold prompt processing: clear the prefix cache.
            sess.reset();
            let before = sess.runner.stats();
            let mut sink = |_t: u32, _v: &str| {};
            let res = sess.generate(&ids, &params, &mut sink)?;
            let after = sess.runner.stats();
            let delta = stats_delta(before, after);
            let p_tps = res.prompt_tokens as f64 / (res.prefill_ms / 1000.0).max(1e-9);
            let steps = decode_steps(res.tokens.len(), res.spec_drafted);
            let g_tps = steps as f64 / (res.decode_ms / 1000.0).max(1e-9);
            agg_prompt += res.prompt_tokens;
            agg_gen += res.tokens.len();
            agg_steps += steps;
            agg_prefill_ms += res.prefill_ms;
            agg_decode_ms += res.decode_ms;
            let short: String = text.chars().take(32).collect();
            if !json {
                let (hit, mbtok) = match delta {
                    Some((h, m, b)) => {
                        let tot = (h + m).max(1) as f64;
                        (format!("{:.1}", 100.0 * h as f64 / tot), format!("{:.1}", b as f64 / 1048576.0 / res.tokens.len().max(1) as f64))
                    }
                    None => ("-".into(), "-".into()),
                };
                println!(
                    "{:<4} {:<34} {:>5} {:>5} {:>12.1} {:>10.1} {:>9.2} {:>8.1} {:>7} {:>9}",
                    r,
                    short,
                    res.prompt_tokens,
                    res.tokens.len(),
                    p_tps,
                    res.prefill_ms,
                    g_tps,
                    res.decode_ms / steps as f64,
                    hit,
                    mbtok
                );
            }
            rows.push(serde_json::json!({
                "prompt": text,
                "run": r,
                "prompt_tokens": res.prompt_tokens,
                "cached_tokens": res.cached_tokens,
                "prefill_tokens": res.prefill_tokens,
                "generated_tokens": res.tokens.len(),
                "prefill_ms": res.prefill_ms,
                "prefill_tps": p_tps,
                "decode_ms": res.decode_ms,
                "decode_steps": steps,
                "decode_tps": g_tps,
                "ms_per_token": res.decode_ms / steps as f64,
                "finish_reason": res.finish_reason,
                "spec_drafted": res.spec_drafted,
                "spec_accepted": res.spec_accepted,
                "moe_hits": delta.map(|d| d.0),
                "moe_misses": delta.map(|d| d.1),
                "moe_bytes": delta.map(|d| d.2),
                "text": res.text,
            }));
        }
    }
    let overall_p = agg_prompt as f64 / (agg_prefill_ms / 1000.0).max(1e-9);
    let overall_g = agg_steps as f64 / (agg_decode_ms / 1000.0).max(1e-9);
    let spec_drafted: usize = rows
        .iter()
        .map(|r| r.get("spec_drafted").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
        .sum();
    let spec_accepted: usize = rows
        .iter()
        .map(|r| r.get("spec_accepted").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
        .sum();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "model": model,
                "kv": sess.kv.name(),
                "ctx": sess.ctx,
                "yarn": yarn_str,
                "runs": rows,
                "overall": {
                    "prompt_tokens": agg_prompt,
                    "generated_tokens": agg_gen,
                    "decode_steps": agg_steps,
                    "prefill_ms": agg_prefill_ms,
                    "prefill_tps": overall_p,
                    "decode_ms": agg_decode_ms,
                    "decode_tps": overall_g,
                }
            }))
            .map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "overall: {} prompt tok, {} gen tok, prefill {:.1} tok/s, gen {:.2} tok/s",
            agg_prompt, agg_gen, overall_p, overall_g
        );
        if spec_drafted > 0 {
            eprintln!(
                "[spec] drafted {} tokens, accepted {} ({:.1}%) over {} generated",
                spec_drafted,
                spec_accepted,
                100.0 * spec_accepted as f64 / spec_drafted as f64,
                agg_gen
            );
        }
        if let Some(st) = sess.runner.stats() {
            eprintln!("[moe] {}", st.summary());
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ calibrate

fn cmd_calibrate(args: &[String]) -> Result<(), String> {
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 calibrate <model.gguf> [--out profile.json] [--max-new N] [--prompt TEXT]...".into());
    };
    let mut mf = ModelFlags::default();
    // Calibrate must not auto-load an existing profile while measuring routing, and
    // defaults to raw prompts/greedy unless overridden.
    mf.profile = Some(String::new());
    let mut max_new: usize = 8;
    let mut prompts: Vec<String> = Vec::new();
    let mut prompts_file: Option<String> = None;
    let mut out: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--max-new" => max_new = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--prompt" => prompts.push(val(args, &mut i, a)?.to_string()),
            "--prompts-file" => prompts_file = Some(val(args, &mut i, a)?.to_string()),
            "--out" => out = Some(val(args, &mut i, a)?.to_string()),
            _ => {
                if try_model_flag(&mut mf, args, &mut i)? {
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{a}' (try `inferdna2 --help`)"));
            }
        }
        i += 1;
    }
    if let Some(path) = &prompts_file {
        let s = std::fs::read_to_string(path)
            .map_err(|e| format!("read --prompts-file {path}: {e}"))?;
        for l in s.lines() {
            let l = l.trim();
            if !l.is_empty() {
                prompts.push(l.to_string());
            }
        }
    }
    if prompts.is_empty() {
        prompts = vec![
            "The capital of France is".into(),
            "Once upon a time, in a small village by the sea,".into(),
            "What is 2+2?".into(),
            "Explain in one sentence why the sky is blue.".into(),
            "Write a short poem about the ocean.".into(),
            "List three prime numbers.".into(),
            "The best way to learn a new language is".into(),
            "In 1969, humans first".into(),
        ];
    }
    let out = out.unwrap_or_else(|| format!("{model}.profile.json"));
    let mut sess = Session::open(model, &mf.to_opts())?;
    if !sess.cfg.is_moe {
        return Err("calibrate: routing profile is only meaningful for MoE models".into());
    }
    let t0 = Instant::now();
    sess.runner.start_calibration();
    let params = inferdna2_serve::session::GenParams {
        max_new,
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        stop_on_eos: true,
        ..Default::default()
    };
    let mut sink = |_t: u32, _v: &str| {};
    for (pi, text) in prompts.iter().enumerate() {
        let ids = sess.tok.encode(text);
        if ids.is_empty() {
            continue;
        }
        sess.reset(); // independent prompts: no prefix reuse across calibration prompts
        let res = sess.generate(&ids, &params, &mut sink)?;
        eprintln!(
            "[calibrate] prompt {}: {} tok ({:.1} s)",
            pi,
            res.prompt_tokens + res.tokens.len(),
            (res.prefill_ms + res.decode_ms) / 1000.0
        );
    }
    let counts = sess
        .runner
        .take_calibration()
        .ok_or("calibrate: no routing counts collected")?;
    let elapsed = t0.elapsed().as_secs();
    let json = profile_to_json(model, &sess.cfg, &counts, elapsed);
    let text = serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?;
    std::fs::write(&out, &text).map_err(|e| format!("write {out}: {e}"))?;
    // Summary: overall hottest experts and per-layer concentration.
    let nl = sess.cfg.n_layers as usize;
    let ne = sess.cfg.n_experts as usize;
    let mut totals = vec![0u64; ne];
    for l in 0..nl {
        for e in 0..ne {
            totals[e] += counts[l * ne + e];
        }
    }
    let mut order: Vec<usize> = (0..ne).collect();
    order.sort_by(|&a, &b| totals[b].cmp(&totals[a]));
    let grand: u64 = totals.iter().sum::<u64>().max(1);
    let top: Vec<(usize, f64)> = order
        .iter()
        .take(8)
        .map(|&e| (e, 100.0 * totals[e] as f64 / grand as f64))
        .collect();
    eprintln!(
        "[calibrate] {} prompts, {} expert selections, {} s -> wrote {}",
        prompts.len(),
        grand,
        elapsed,
        out
    );
    eprintln!("[calibrate] hottest experts overall (id, % of selections): {:?}", top);
    Ok(())
}

// ------------------------------------------------------------------ serve

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let Some(model) = args.first() else {
        return Err("usage: inferdna2 serve <model.gguf> [--host 127.0.0.1] [--port 8080] ...".into());
    };
    let mut mf = ModelFlags::default();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model_id: Option<String> = None;
    let mut default_think = false;
    let mut default_max_tokens: usize = 256;
    let mut quiet = false;
    let mut mmproj: Option<String> = None;
    let mut image_max_tokens: usize = 1024;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--host" => host = val(args, &mut i, a)?.to_string(),
            "--port" => {
                port = val(args, &mut i, a)?
                    .parse::<u16>()
                    .map_err(|e| format!("bad --port: {e}"))?
            }
            "--model-id" => model_id = Some(val(args, &mut i, a)?.to_string()),
            "--max-tokens" => default_max_tokens = p_u32(val(args, &mut i, a)?, a)? as usize,
            "--think" => default_think = true,
            "--quiet" => quiet = true,
            "--mmproj" => mmproj = Some(val(args, &mut i, a)?.to_string()),
            "--image-max-tokens" => {
                image_max_tokens = p_u32(val(args, &mut i, a)?, a)?.max(4) as usize
            }
            _ => {
                if try_model_flag(&mut mf, args, &mut i)? {
                    i += 1;
                    continue;
                }
                return Err(format!("unknown option '{a}' (try `inferdna2 --help`)"));
            }
        }
        i += 1;
    }
    let model_id = model_id.unwrap_or_else(|| {
        std::path::Path::new(model)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "inferdna2".into())
    });
    run_server(ServerOpts {
        host,
        port,
        model: model.to_string(),
        model_id,
        config: mf.to_opts(),
        default_think,
        default_max_tokens,
        quiet,
        mmproj,
        image_max_tokens,
    })
}
