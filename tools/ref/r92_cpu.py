p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()

# moe_layer GPU branch
old='''            let (ids, ws) = topk_softmax(&logits, n_used);
            return gpu.moe(
                l,
                &ids,
                &ws,
                x,
                hidden,
                ff,
                &lw.shexp_gate_inp,
            );
        }'''
new='''            let (ids, ws) = topk_softmax(&logits, n_used);
            gpu.moe(l, &ids, &ws, hidden, ff)?;
            return Ok(Vec::new());
        }'''
assert old in s; s=s.replace(old,new,1)

# pending flag
old='''        // GPU path keeps the residual on `mhc_res`; the previous layer's MoE
        // output is combined by the next layer's fused submit (or standalone at
        // the PLE boundary / head).
        let mut pending_block: Option<Vec<f32>> = None;
'''
new='''        // GPU path keeps the residual on `mhc_res` and the previous layer's
        // MoE output in `moe_out_dev`; `pending_moe` says an uncombined MoE
        // block is waiting (consumed by the next attn submit, the PLE submit,
        // or the head submit).
        let mut pending_moe = false;
'''
assert old in s; s=s.replace(old,new,1)

# PLE branch
old='''                if self.gpu.as_ref().map(|g| g.ple_ready()).unwrap_or(false) {
                    let gpu = self.gpu.as_ref().unwrap();
                    if let Some(b) = pending_block.take() {
                        gpu.combine_block(&b)?;
                    }
                    gpu.ple_pipe(&emb_ng)?;
                } else {'''
new='''                if self.gpu.as_ref().map(|g| g.ple_ready()).unwrap_or(false) {
                    let gpu = self.gpu.as_ref().unwrap();
                    gpu.ple_pipe(&emb_ng, pending_moe)?;
                    pending_moe = false;
                } else {'''
assert old in s; s=s.replace(old,new,1)

# attn GPU arm: comb bool, gdn/qsa calls
old='''                // The PLE layer already combined the previous MoE block before
                // updating the residual; all other layers fuse that combine
                // into this attn submit.
                let comb: Option<Vec<f32>> = if self.q4.ple_layers.contains(&(l as u32)) {
                    None
                } else {
                    pending_block.take()
                };
                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        let out = gpu.gdn_mix_pipe(l, mhc_mats, comb.as_deref(), eps)?;
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (out, Vec::new())
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let tsq = Instant::now();
                        let outs =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, comb.as_deref())?;
                        t_qsa_proj += tsq.elapsed().as_secs_f64();'''
new='''                // The PLE layer already combined the previous MoE block before
                // updating the residual; all other layers fuse that combine
                // into this attn submit.
                let comb = if self.q4.ple_layers.contains(&(l as u32)) {
                    false
                } else {
                    let c = pending_moe;
                    pending_moe = false;
                    c
                };
                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        gpu.gdn_mix_pipe(l, mhc_mats, comb, eps)?;
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (Vec::new(), Vec::new())
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let tsq = Instant::now();
                        let outs = gpu.qsa_mix_pipe(l, mats, mhc_mats, comb)?;
                        t_qsa_proj += tsq.elapsed().as_secs_f64();'''
assert old in s; s=s.replace(old,new,1)

# ffn GPU arm
old='''            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
                let (mixed, logits) = match &self.layers[l].mixer {
                    MixerW::Qsa(_) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        gpu.mhc_ffn_pipe(l, None, Some((mats[5], &block)))?
                    }
                    MixerW::Gdn(_) => gpu.mhc_ffn_pipe(l, Some(&block), None)?,
                };
                (
                    HcMix {
                        mixed,
                        inject: Vec::new(),
                    },
                    Some(logits),
                )
            } else {'''
new='''            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
                let logits = match &self.layers[l].mixer {
                    MixerW::Qsa(_) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        gpu.mhc_ffn_pipe(l, Some((mats[5], &block)), false)?
                    }
                    MixerW::Gdn(_) => gpu.mhc_ffn_pipe(l, None, true)?,
                };
                (
                    HcMix {
                        mixed: Vec::new(),
                        inject: Vec::new(),
                    },
                    Some(logits),
                )
            } else {'''
assert old in s; s=s.replace(old,new,1)

# moe combine/pending
old='''            if self.gpu.is_some() {
                pending_block = Some(moe_out);
            } else {
                mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
            }'''
new='''            if self.gpu.is_some() {
                pending_moe = true;
            } else {
                mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
            }'''
assert old in s; s=s.replace(old,new,1)

# head
old='''        let logits = if let Some(gpu) = &self.gpu {
            let last = pending_block.take().unwrap_or_else(|| vec![0.0f32; hidden]);
            gpu.finish_head(&last)?
        } else {'''
new='''        let logits = if let Some(gpu) = &self.gpu {
            gpu.finish_head()?
        } else {'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('cpu step patched')
