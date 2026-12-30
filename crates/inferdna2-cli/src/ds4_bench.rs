//! DeepSeek-V4-Flash expert top-k sweep bench (`inferdna2 deepseek4-bench`).
//! Measures decode speed and greedy agreement against the model's full
//! `expert_used_count` baseline for reduced top-k values, so the speed vs
//! quality tradeoff of cutting active experts is quantified directly.

use std::time::Instant;

use inferdna2_engine::{Deepseek4Cpu, argmax};
use inferdna2_gguf::{Gguf, GgufSet};
use inferdna2_tokenizer::Tokenizer;

fn usage() -> String {
    "usage: inferdna2 deepseek4-bench <shard1.gguf> [--topk 6,4,3,2] [--prompt TEXT] [--max-new N] [--ctx N]".into()
}

pub fn cmd_deepseek4_bench(args: &[&str]) -> Result<(), String> {
    let mut path: Option<&str> = None;
    let mut topks: Vec<u32> = vec![6, 4, 3, 2];
    let mut prompt = "The capital of France is".to_string();
    let mut max_new = 8usize;
    let mut ctx = 512u32;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--topk" => {
                let v = args.get(i + 1).ok_or_else(|| usage())?;
                topks = v.split(',').filter_map(|s| s.trim().parse().ok())
                    .filter(|&k| k >= 1 && k <= 256).collect();
                if topks.is_empty() { return Err(usage()); }
                i += 2;
            }
            "--prompt" => { prompt = args.get(i + 1).ok_or_else(|| usage())?.to_string(); i += 2; }
            "--max-new" => { max_new = args.get(i + 1).ok_or_else(|| usage())?.parse().map_err(|_| usage())?; i += 2; }
            "--ctx" => { ctx = args.get(i + 1).ok_or_else(|| usage())?.parse().map_err(|_| usage())?; i += 2; }
            other if !other.starts_with('-') && path.is_none() => { path = Some(other); i += 1; }
            other => return Err(format!("unknown arg '{other}' (try --help tools)")),
        }
    }
    let path = path.ok_or_else(|| usage())?;
    let g = GgufSet::open(std::path::Path::new(path))?;
    let tok_g = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&tok_g)?;
    let ids = tok.encode(&prompt);
    println!("prompt: {:?} -> {} tokens", prompt, ids.len());

    let mut baseline: Option<Vec<u32>> = None;
    for &k in &topks {
        let t0 = Instant::now();
        let mut e = Deepseek4Cpu::open(std::path::Path::new(path), ctx as usize)?;
        let full = e.config().n_experts_used;
        e.config_mut().n_experts_used = k;
        e.prefill(&ids)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out_ids = Vec::with_capacity(max_new);
        let t1 = Instant::now();
        for _ in 0..max_new {
            let lg = e.logits();
            let nt = argmax(&lg);
            out_ids.push(nt);
            e.decode(nt)?;
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let tok_s = max_new as f64 / (decode_ms / 1000.0);
        let match_pct = match &baseline {
            None => 100.0,
            Some(b) => 100.0 * out_ids.iter().zip(b.iter()).filter(|(a, b)| a == b).count() as f64
                / out_ids.len().max(1) as f64,
        };
        let first_diff = baseline.as_ref().and_then(|b| {
            out_ids.iter().zip(b.iter()).position(|(a, b)| a != b)
        });
        println!(
            "topk={k:2} (full={full}) | prefill={prefill_ms:8.1} ms | decode={decode_ms:9.1} ms \
             ({tok_s:.3} tok/s) | greedy_match={match_pct:5.1}% | first_diff={:?}",
            first_diff
        );
        if baseline.is_none() {
            baseline = Some(out_ids.clone());
        }
        println!("  ids: {:?}", out_ids);
    }
    Ok(())
}
