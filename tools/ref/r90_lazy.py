p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()

# 1) open GPU before host weight dequant
old_theta="        let theta = cfg.rope_theta;\n\n        let mut layers = Vec::with_capacity(n_layer);\n"
new_theta='''        let theta = cfg.rope_theta;

        // Open the GPU path BEFORE dequantizing host f32 weights: when it
        // succeeds, only the small host vectors still needed by GPU-path host
        // code are dequantized (mHC/HC norms, QSA norms, shared-expert gate),
        // skipping ~2 s of dense dequant and ~10 GiB of host f32 copies.
        let want_gpu = force_gpu
            .unwrap_or_else(|| std::env::var("INF_QWEN4_GPU").map(|v| v != "0").unwrap_or(true));
        let mut gpu = if want_gpu {
            match Qwen4Gpu::open(
                &g,
                n_layer,
                hidden,
                cfg.moe_ffn as usize,
                cfg.n_experts as usize,
                cfg.vocab as usize,
                &q4.recurrent_layers,
                hc,
                lo_rank,
                eps,
                q4.ssm_groups as usize,
                q4.ssm_rank as usize,
                q4.ssm_state as usize,
                q4.ssm_conv as usize,
            ) {
                Ok(gp) => Some(gp),
                Err(err) => {
                    if force_gpu.is_some() {
                        return Err(format!("GPU offload init failed: {err}"));
                    }
                    eprintln!("[qwen4-gpu] init failed ({err}); keeping CPU path");
                    None
                }
            }
        } else {
            None
        };
        let gpu_on = gpu.is_some();

        let mut layers = Vec::with_capacity(n_layer);
'''
assert old_theta in s
s=s.replace(old_theta,new_theta,1)

# 2) conditional layer loading
a=s.index("        for l in 0..n_layer {\n            let pre = format!(\"blk.{l}.\");\n            let t_l = Instant::now();\n            let recur = q4.recurrent_layers.get(l).copied().unwrap_or(false);")
b=s.index("        let ple_layer = q4.ple_layers.first().copied().unwrap_or(1) as usize;")
new_layers='''        for l in 0..n_layer {
            let pre = format!("blk.{l}.");
            let t_l = Instant::now();
            let recur = q4.recurrent_layers.get(l).copied().unwrap_or(false);
            let mixer = if recur {
                MixerW::Gdn(Box::new(if gpu_on {
                    // GDN projections + state aux live on GPU (read from raw
                    // GGUF tensors in Qwen4Gpu::open).
                    GdnW {
                        qkv_gate: Vec::new(),
                        beta_alpha: Vec::new(),
                        conv: Vec::new(),
                        dt: Vec::new(),
                        a: Vec::new(),
                        norm: Vec::new(),
                        ssm_out: Vec::new(),
                    }
                } else {
                    GdnW {
                        qkv_gate: dequant_tensor(&g, &format!("{pre}attn_qkv_gate.weight"))?,
                        beta_alpha: dequant_tensor(&g, &format!("{pre}ssm_beta_alpha.weight"))?,
                        conv: dequant_tensor(&g, &format!("{pre}ssm_conv1d.weight"))?,
                        dt: dequant_tensor(&g, &format!("{pre}ssm_dt.bias"))?,
                        a: dequant_tensor(&g, &format!("{pre}ssm_a"))?,
                        norm: dequant_tensor(&g, &format!("{pre}ssm_norm.weight"))?,
                        ssm_out: dequant_tensor(&g, &format!("{pre}ssm_out.weight"))?,
                    }
                }))
            } else {
                MixerW::Qsa(Box::new(if gpu_on {
                    // QSA projections are on GPU; host attention needs only
                    // the four small norm vectors.
                    QsaW {
                        wq: Vec::new(),
                        wk: Vec::new(),
                        wv: Vec::new(),
                        wo: Vec::new(),
                        q_norm: dequant_tensor(&g, &format!("{pre}attn_q_norm.weight"))?,
                        k_norm: dequant_tensor(&g, &format!("{pre}attn_k_norm.weight"))?,
                        idx_q: Vec::new(),
                        idx_k: Vec::new(),
                        idx_q_norm: dequant_tensor(&g, &format!("{pre}indexer.q_norm.weight"))?,
                        idx_k_norm: dequant_tensor(&g, &format!("{pre}indexer.k_norm.weight"))?,
                    }
                } else {
                    QsaW {
                        wq: dequant_tensor(&g, &format!("{pre}attn_q.weight"))?,
                        wk: dequant_tensor(&g, &format!("{pre}attn_k.weight"))?,
                        wv: dequant_tensor(&g, &format!("{pre}attn_v.weight"))?,
                        wo: dequant_tensor(&g, &format!("{pre}attn_output.weight"))?,
                        q_norm: dequant_tensor(&g, &format!("{pre}attn_q_norm.weight"))?,
                        k_norm: dequant_tensor(&g, &format!("{pre}attn_k_norm.weight"))?,
                        idx_q: dequant_tensor(&g, &format!("{pre}indexer.q_proj.weight"))?,
                        idx_k: dequant_tensor(&g, &format!("{pre}indexer.k_proj.weight"))?,
                        idx_q_norm: dequant_tensor(&g, &format!("{pre}indexer.q_norm.weight"))?,
                        idx_k_norm: dequant_tensor(&g, &format!("{pre}indexer.k_norm.weight"))?,
                    }
                }))
            };
            layers.push(LayerW {
                hc_attn_norm: dequant_tensor(&g, &format!("{pre}hc_attn_norm.weight"))?,
                hc_attn_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_attn_down_inject.weight"))?
                },
                hc_attn_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_attn_up.weight"))?
                },
                hc_ffn_norm: dequant_tensor(&g, &format!("{pre}hc_ffn_norm.weight"))?,
                hc_ffn_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_ffn_down_inject.weight"))?
                },
                hc_ffn_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_ffn_up.weight"))?
                },
                router: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_gate_inp.weight"))?
                },
                shexp_gate_inp: dequant_tensor(&g, &format!("{pre}ffn_gate_inp_shexp.weight"))?,
                shexp_gate: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_gate_shexp.weight"))?
                },
                shexp_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_up_shexp.weight"))?
                },
                shexp_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_down_shexp.weight"))?
                },
                mixer,
            });
            if std::env::var("INF_QWEN4_CPU_LOAD_TRACE").is_ok() {
                eprintln!(
                    "[qwen4-cpu] layer {l} loaded in {:.2}s (total {:.1}s)",
                    t_l.elapsed().as_secs_f64(),
                    t_open.elapsed().as_secs_f64()
                );
            }
        }

'''
s=s[:a]+new_layers+s[b:]

# 3) head lazy load
old_head='''        let head_norm = dequant_tensor(&g, "output_hc_norm.weight")?;
        let head_down = dequant_tensor(&g, "output_hc_down.weight")?;
        let head_up = dequant_tensor(&g, "output_hc_up.weight")?;
        let out_w = dequant_tensor(&g, "output.weight")?;
'''
new_head='''        let head_norm = dequant_tensor(&g, "output_hc_norm.weight")?;
        let head_down = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output_hc_down.weight")?
        };
        let head_up = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output_hc_up.weight")?
        };
        let out_w = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output.weight")?
        };
'''
assert old_head in s
s=s.replace(old_head,new_head,1)

# 4) remove old gpu open block (keep init_ple)
old_gpu='''        // Optional GPU offload for routed/shared MoE + lm_head (bring-up).
        let want_gpu = force_gpu
            .unwrap_or_else(|| std::env::var("INF_QWEN4_GPU").map(|v| v != "0").unwrap_or(true));
        let mut gpu = if want_gpu {
            match Qwen4Gpu::open(
                &g,
                n_layer,
                hidden,
                cfg.moe_ffn as usize,
                cfg.n_experts as usize,
                cfg.vocab as usize,
                &q4.recurrent_layers,
                hc,
                lo_rank,
                eps,
                q4.ssm_groups as usize,
                q4.ssm_rank as usize,
                q4.ssm_state as usize,
                q4.ssm_conv as usize,
            ) {
                Ok(gp) => Some(gp),
                Err(err) => {
                    if force_gpu.is_some() {
                        return Err(format!("GPU offload init failed: {err}"));
                    }
                    eprintln!("[qwen4-gpu] init failed ({err}); keeping CPU path");
                    None
                }
            }
        } else {
            None
        };
'''
assert old_gpu in s
s=s.replace(old_gpu,"",1)

# 5) print out head rows safely when GPU lazy
s=s.replace("            out_w.len() / hidden,\n            hidden\n        );","            if gpu_on { cfg.vocab as usize / hidden } else { out_w.len() / hidden },\n            hidden\n        );",1)

# 6) GPU moe_layer must not touch lazy router host weights
old_fb='''            let logits = match router_logits {
                Some(v) => v.to_vec(),
                None => matvec(&lw.router, n_experts, hidden, x),
            };
'''
new_fb='''            let logits = match router_logits {
                Some(v) => v.to_vec(),
                None => return Err("moe_layer: GPU path requires router logits".into()),
            };
'''
assert old_fb in s
s=s.replace(old_fb,new_fb,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('lazy dequant patched')
