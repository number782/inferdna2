p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
# fields
s=s.replace("    mhc_norm_sets: Vec<[vk::DescriptorSet; 2]>,\n    hc_norm_gpu: Buffer,","    mhc_norm_sets: Vec<[vk::DescriptorSet; 2]>,\n    mhc_head_norm_set: vk::DescriptorSet,\n    head_down_set: vk::DescriptorSet,\n    head_up_set: vk::DescriptorSet,\n    head_x_set: vk::DescriptorSet,\n    hc_norm_gpu: Buffer,",1)
# norm loop: append head norm after layer loop and create sets
old='''        let hc_norm_gpu = alloc_bytes(&vk, norm_bytes.len().max(256) as u64)?;
        upload_bytes(&vk, &hc_norm_gpu, &norm_bytes)?;
        drop(norm_bytes);
        let mut mhc_norm_sets: Vec<[vk::DescriptorSet; 2]> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let a = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][0]), (&mhc_xn, 0)],
            );
            let f = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][1]), (&mhc_xn, 0)],
            );
            mhc_norm_sets.push([a, f]);
        }'''
new='''        let hv = load_tensor_f32(&g, "output_hc_norm.weight")?;
        if hv.len() != mhc_dim {
            return Err(format!(
                "output_hc_norm.weight: len {} != mhc_dim {mhc_dim}",
                hv.len()
            ));
        }
        while norm_bytes.len() % 256 != 0 {
            norm_bytes.push(0);
        }
        let head_norm_off = norm_bytes.len() as u64;
        for v in &hv {
            norm_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let hc_norm_gpu = alloc_bytes(&vk, norm_bytes.len().max(256) as u64)?;
        upload_bytes(&vk, &hc_norm_gpu, &norm_bytes)?;
        drop(norm_bytes);
        let mut mhc_norm_sets: Vec<[vk::DescriptorSet; 2]> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let a = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][0]), (&mhc_xn, 0)],
            );
            let f = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][1]), (&mhc_xn, 0)],
            );
            mhc_norm_sets.push([a, f]);
        }
        let mhc_head_norm_set = mk_set(
            &vk,
            &kernels.mhc_norm,
            &[(&mhc_res, 0), (&hc_norm_gpu, head_norm_off), (&mhc_xn, 0)],
        );
        let head_down_set = mk_set(
            &vk,
            &gemv_kernel(&kernels, head_down.ty)?,
            &[(&dense_wb.buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let head_up_set = mk_set(
            &vk,
            &gemv_kernel(&kernels, head_up.ty)?,
            &[(&dense_wb.buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );
        let head_x_set = mk_set(
            &vk,
            &gemv_kernel(&kernels, head_mat.ty)?,
            &[(&head_wb.buf, 0), (&mhc_mix_dev, 0), (&o_buf, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
# struct init
s=s.replace("            hc_norm_gpu,\n            comb_blk,","            mhc_head_norm_set,\n            head_down_set,\n            head_up_set,\n            head_x_set,\n            hc_norm_gpu,\n            comb_blk,",1)
# finish_head method before `    fn read_host(`
anchor="    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {"
method='''    /// Finish a token in one submit: combine the last MoE block into the
    /// device residual -> head mHC read (cached norm, down/lo/up/mixed on
    /// device) -> lm_head GEMV into `o_buf`; returns `logits[vocab]`.
    pub fn finish_head(&self, last_block: &[f32]) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let lo_rank = self.mhc_lo_rank;
        let vocab = self.o_cap;
        self.upload_comb_blk(last_block)?;
        let eps_bits = self.mhc_eps.to_bits();
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.dispatch_combine(self.cmd);
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_head_norm_set,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_down_set,
            &self.head_down,
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_lo.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_lo_set,
            &push_u32s(&[lo_rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [lo_rank.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_up_set,
            &self.head_up,
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_mixed.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_mixed_set_dev,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_x_set,
            &self.head_mat,
            self.head.tab_word,
        )?;
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 4);
        Ok(self.read_host(&self.o_buf, vocab))
    }

'''
assert anchor in s; s=s.replace(anchor,method+anchor,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('finish_head added')
