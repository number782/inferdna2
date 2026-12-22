p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()

# 1 remove mhc_mix_gpu wrapper
a=s.index("/// GPU mHC read: full pipeline on Vulkan in one submit (`mhc_mix_pipe`).")
b=s.index("/// GPU head mixer (`mhc_head_mix` with down/up projections on Vulkan).")
s=s[:a]+s[b:]

# 2 lazy: skip hc norms on GPU path too
s=s.replace("                hc_attn_norm: dequant_tensor(&g, &format!(\"{pre}hc_attn_norm.weight\"))?,\n","                hc_attn_norm: if gpu_on {\n                    Vec::new()\n                } else {\n                    dequant_tensor(&g, &format!(\"{pre}hc_attn_norm.weight\"))?\n                },\n",1)
s=s.replace("                hc_ffn_norm: dequant_tensor(&g, &format!(\"{pre}hc_ffn_norm.weight\"))?,\n","                hc_ffn_norm: if gpu_on {\n                    Vec::new()\n                } else {\n                    dequant_tensor(&g, &format!(\"{pre}hc_ffn_norm.weight\"))?\n                },\n",1)

# 3 write initial residual + pending
old='''        let ple_shape = PleShape {
            hc,
            hidden,
            emb_dim: self.ple_emb_dim,
            kern: self.q4.ple_conv as usize,
            ngram: self.q4.ple_ngram as usize,
        };

        for l in 0..self.layers.len() {'''
new='''        let ple_shape = PleShape {
            hc,
            hidden,
            emb_dim: self.ple_emb_dim,
            kern: self.q4.ple_conv as usize,
            ngram: self.q4.ple_ngram as usize,
        };
        if let Some(gpu) = &self.gpu {
            gpu.write_residual(&res)?;
        }
        // GPU path keeps the residual on `mhc_res`; the previous layer's MoE
        // output is combined by the next layer's fused submit (or standalone at
        // the PLE boundary / head).
        let mut pending_block: Option<Vec<f32>> = None;

        for l in 0..self.layers.len() {'''
assert old in s; s=s.replace(old,new,1)

# 4 PLE branch
old='''                let emb_ng = ple_embedding(&self.g, &rows)?;
                if self.gpu.as_ref().map(|g| g.ple_ready()).unwrap_or(false) {
                    self.gpu.as_ref().unwrap().ple_pipe(&mut res, &emb_ng)?;
                } else {'''
new='''                let emb_ng = ple_embedding(&self.g, &rows)?;
                if self.gpu.as_ref().map(|g| g.ple_ready()).unwrap_or(false) {
                    let gpu = self.gpu.as_ref().unwrap();
                    if let Some(b) = pending_block.take() {
                        gpu.combine_block(&b)?;
                    }
                    gpu.ple_pipe(&emb_ng)?;
                } else {'''
assert old in s; s=s.replace(old,new,1)

# 5 GPU attn arm
old='''            let (block, attn_inject): (Vec<f32>, Vec<f32>) = if let Some(gpu) = &self.gpu {
                let lw = &self.layers[l];
                let mhc_mats = gpu.mhc_mats(l, true);
                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        gpu.gdn_mix_pipe(l, mhc_mats, &lw.hc_attn_norm, &res, eps)?
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let (outs, inj) =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, &lw.hc_attn_norm, &res)?;
                        let (iq, raw_key, qg, kraw, vraw) =
                            (&outs[0], &outs[1], &outs[2], &outs[3], &outs[4]);
                        let st = self.qsa[l].as_mut().ok_or("QSA state missing")?;
                        let (attn, _sel, _mask, knew, vnew) = qsa_attention_pre(
                            iq,
                            raw_key,
                            qg,
                            kraw,
                            vraw,
                            pos,
                            &st.k_hist,
                            &st.v_hist,
                            &mut st.pool,
                            &w.q_norm,
                            &w.k_norm,
                            &w.idx_q_norm,
                            &w.idx_k_norm,
                            &qsa_shape,
                        );
                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        let out = gpu.gemv_dense(&mats[5], &attn)?;
                        (out, inj)
                    }
                }
            } else {'''
new='''            let (block, attn_inject): (Vec<f32>, Vec<f32>) = if let Some(gpu) = &self.gpu {
                let lw = &self.layers[l];
                let mhc_mats = gpu.mhc_mats(l, true);
                // The PLE layer already combined the previous MoE block before
                // updating the residual; all other layers fuse that combine
                // into this attn submit.
                let comb: Option<Vec<f32>> = if self.q4.ple_layers.contains(&(l as u32)) {
                    None
                } else {
                    pending_block.take()
                };
                match &lw.mixer {
                    MixerW::Gdn(_) => (
                        gpu.gdn_mix_pipe(l, mhc_mats, comb.as_deref(), eps)?,
                        Vec::new(),
                    ),
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let outs =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, comb.as_deref())?;
                        let (iq, raw_key, qg, kraw, vraw) =
                            (&outs[0], &outs[1], &outs[2], &outs[3], &outs[4]);
                        let st = self.qsa[l].as_mut().ok_or("QSA state missing")?;
                        let (attn, _sel, _mask, knew, vnew) = qsa_attention_pre(
                            iq,
                            raw_key,
                            qg,
                            kraw,
                            vraw,
                            pos,
                            &st.k_hist,
                            &st.v_hist,
                            &mut st.pool,
                            &w.q_norm,
                            &w.k_norm,
                            &w.idx_q_norm,
                            &w.idx_k_norm,
                            &qsa_shape,
                        );
                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        let out = gpu.gemv_dense(&mats[5], &attn)?;
                        (out, Vec::new())
                    }
                }
            } else {'''
assert old in s; s=s.replace(old,new,1)

# 6 combine attn: CPU only
old='''            t_attn += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            mhc_combine(&mut res, &block, &attn_inject, hc, hidden);
            t_comb += ts.elapsed().as_secs_f64();
            // FFN via mHC read.
            let ts = Instant::now();
            let (ffn_mix, router_logits) = if let Some(gpu) = &self.gpu {
                let lw = &self.layers[l];
                mhc_mix_gpu(
                    gpu,
                    gpu.mhc_mats(l, false),
                    &lw.hc_ffn_norm,
                    &res,
                    hc,
                    hidden,
                    lo_rank,
                    eps,
                    Some(l),
                )?
            } else {'''
new='''            t_attn += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            if self.gpu.is_none() {
                mhc_combine(&mut res, &block, &attn_inject, hc, hidden);
            }
            t_comb += ts.elapsed().as_secs_f64();
            // FFN via mHC read (GPU: fused combine(attn) + read + router).
            let ts = Instant::now();
            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
                let (mixed, logits) = gpu.mhc_ffn_pipe(l, Some(&block))?;
                (
                    HcMix {
                        mixed,
                        inject: Vec::new(),
                    },
                    Some(logits),
                )
            } else {'''
assert old in s; s=s.replace(old,new,1)

# 7 moe combine CPU only / pending GPU
old='''            let ts = Instant::now();
            let moe_out = self.moe_layer(l, &ffn_mix.mixed, router_logits.as_deref())?;
            t_moe += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
            t_comb += ts.elapsed().as_secs_f64();'''
new='''            let ts = Instant::now();
            let moe_out = self.moe_layer(l, &ffn_mix.mixed, router_logits.as_deref())?;
            t_moe += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            if self.gpu.is_some() {
                pending_block = Some(moe_out);
            } else {
                mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
            }
            t_comb += ts.elapsed().as_secs_f64();'''
assert old in s; s=s.replace(old,new,1)

# 8 after loop: final combine + download residual
old='''        }
        let ts = Instant::now();
        let ts_head = Instant::now();
        let hvec = if let Some(gpu) = &self.gpu {'''
new='''        }
        if let Some(gpu) = &self.gpu {
            if let Some(b) = pending_block.take() {
                gpu.combine_block(&b)?;
            }
            res = gpu.read_residual();
        }
        let ts = Instant::now();
        let ts_head = Instant::now();
        let hvec = if let Some(gpu) = &self.gpu {'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('cpu path patched')
