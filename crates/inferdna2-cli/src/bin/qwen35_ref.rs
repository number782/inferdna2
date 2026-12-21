//! CPU reference runner for `qwen35` (Qwen3.5 dense hybrid). Wraps
//! `inferdna2_engine::Qwen35Cpu` (the same backend `inferdna2 run` uses as a
//! fallback until the Vulkan hybrid engine lands) and prints greedy output.
//!
//! usage: inferdna2-qwen35-ref <model.gguf> <prompt> [--max-new N] [--ids]
use std::time::Instant;

use inferdna2_engine::Qwen35Cpu;
use inferdna2_gguf::Gguf;
use inferdna2_tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: inferdna2-qwen35-ref <model.gguf> <prompt> [--max-new N] [--ids]");
        std::process::exit(2);
    }
    let model_path = &args[1];
    let prompt = &args[2];
    let mut max_new = 8usize;
    let mut ids_only = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--max-new" => {
                i += 1;
                max_new = args[i].parse().unwrap();
            }
            "--ids" => ids_only = true,
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let g = Gguf::open(model_path).expect("open gguf");
    let arch = g.architecture().unwrap_or("").to_string();
    if arch != "qwen35" {
        eprintln!("this reference handles qwen35 only (got {arch})");
        std::process::exit(2);
    }
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let prompt_ids = tok.encode(prompt);
    eprintln!("[ref] prompt tokens ({}): {:?}", prompt_ids.len(), prompt_ids);
    if prompt_ids.is_empty() {
        eprintln!("empty prompt");
        std::process::exit(2);
    }
    let mut cpu = Qwen35Cpu::new(&g, 4096).expect("load qwen35 cpu model");
    let t = Instant::now();
    cpu.prefill(&prompt_ids).expect("prefill");
    eprintln!(
        "[ref] prefill {} tokens in {:.1}s",
        prompt_ids.len(),
        t.elapsed().as_secs_f64()
    );
    let mut new_ids = Vec::new();
    for step in 0..max_new {
        let t = Instant::now();
        let logits = cpu.logits();
        if step == 0 && std::env::var("QWEN35_REF_TOP").is_ok() {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let mut bv = f32::NEG_INFINITY;
            for &v in &logits {
                if v > bv {
                    bv = v;
                }
            }
            let mut z = 0f64;
            for &v in &logits {
                z += (v as f64 - bv as f64).exp();
            }
            for &i in idx.iter().take(8) {
                let lp = (logits[i] as f64 - bv as f64) - z.ln();
                eprintln!(
                    "[top] id {} {:?} logit {:.3} logprob {:.3}",
                    i,
                    tok.id_to_token(i as u32).unwrap_or("?"),
                    logits[i],
                    lp
                );
            }
        }
        let mut best = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i as u32;
            }
        }
        new_ids.push(best);
        eprintln!(
            "[ref] gen {step}: id {best} ({:.1}s)",
            t.elapsed().as_secs_f64()
        );
        if step + 1 == max_new {
            break;
        }
        cpu.decode_token(best, true).expect("decode");
    }
    let text = tok.decode(&new_ids);
    if ids_only {
        println!("ids: {:?}", new_ids);
    } else {
        println!("{}", text);
        println!("ids: {:?}", new_ids);
    }
}
