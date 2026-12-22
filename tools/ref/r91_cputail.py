p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
# remove now-unused mhc_head_mix_gpu
a=s.index("/// GPU head mixer (`mhc_head_mix` with down/up projections on Vulkan).")
b=s.index("struct GdnW {")
s=s[:a]+s[b:]
# step tail
old='''        if let Some(gpu) = &self.gpu {
            if let Some(b) = pending_block.take() {
                gpu.combine_block(&b)?;
            }
            res = gpu.read_residual();
        }
        let ts = Instant::now();
        let ts_head = Instant::now();
        let hvec = if let Some(gpu) = &self.gpu {
            mhc_head_mix_gpu(
                gpu,
                gpu.head_mats(),
                &self.head_norm,
                &res,
                hc,
                hidden,
                lo_rank,
                eps,
            )?
        } else {
            mhc_head_mix_par(
                &res,
                hc,
                hidden,
                &self.head_norm,
                &self.head_down,
                lo_rank,
                &self.head_up,
                eps,
                nt,
            )
        };
        t_mix_ffn += ts.elapsed().as_secs_f64();
        let ts = Instant::now();
        let logits = if let Some(gpu) = &self.gpu {
            gpu.head(&hvec)?
        } else {
            matvec_rows_par(
                &self.out_w,
                self.cfg.vocab as usize,
                hidden,
                &hvec,
                nt,
            )
        };
        t_mix_ffn += ts.elapsed().as_secs_f64();
        let t_head = ts_head.elapsed().as_secs_f64();
'''
new='''        let ts_head = Instant::now();
        let logits = if let Some(gpu) = &self.gpu {
            let last = pending_block.take().unwrap_or_else(|| vec![0.0f32; hidden]);
            gpu.finish_head(&last)?
        } else {
            let hvec = mhc_head_mix_par(
                &res,
                hc,
                hidden,
                &self.head_norm,
                &self.head_down,
                lo_rank,
                &self.head_up,
                eps,
                nt,
            );
            matvec_rows_par(
                &self.out_w,
                self.cfg.vocab as usize,
                hidden,
                &hvec,
                nt,
            )
        };
        let t_head = ts_head.elapsed().as_secs_f64();
        t_mix_ffn += t_head;
'''
assert old in s; s=s.replace(old,new,1)
# `res` mut warning? still used in CPU path, and GPU writes initial; `res` only mutated in CPU combine; fine.
open(p,'w',encoding='utf-8',newline='').write(s)
print('cpu tail fused')
