p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()

# ---- replace old mhc_mix_pipe + add helpers / mhc_ffn_pipe
a=s.index("    /// Full mHC read on GPU in one submit")
b=s.index("    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {")
new1='''    fn upload_comb_blk(&self, blk: &[f32]) -> Result<(), String> {
        let hidden = self.gdn_hidden;
        if blk.len() != hidden {
            return Err(format!(
                "upload_comb_blk: len {} != hidden {hidden}",
                blk.len()
            ));
        }
        unsafe {
            let p = self.vk.map_raw(&self.comb_blk) as *mut f32;
            std::ptr::copy_nonoverlapping(blk.as_ptr(), p, hidden);
            self.vk.unmap(&self.comb_blk);
        }
        Ok(())
    }

    fn dispatch_combine(&self, cmd: vk::CommandBuffer) {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        self.kernels.mhc_combine.dispatch(
            &self.vk,
            cmd,
            self.mhc_combine_set,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, hc as u32, 1],
        );
    }

    /// Standalone `res += blk * 2*sigmoid(mhc_inj)` submit (used at the PLE
    /// boundary and at head time; all other combines are fused into the next
    /// mHC read submit).
    pub fn combine_block(&self, blk: &[f32]) -> Result<(), String> {
        self.upload_comb_blk(blk)?;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.dispatch_combine(self.cmd);
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Initialise the host-visible GPU residual for a token.
    pub fn write_residual(&self, x: &[f32]) -> Result<(), String> {
        let dim = self.mhc_hc * self.gdn_hidden;
        if x.len() != dim {
            return Err(format!("write_residual: len {} != {dim}", x.len()));
        }
        unsafe {
            let p = self.vk.map_raw(&self.mhc_res) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, dim);
            self.vk.unmap(&self.mhc_res);
        }
        Ok(())
    }

    /// Download the final GPU residual for the host-side head mixer.
    pub fn read_residual(&self) -> Vec<f32> {
        self.read_host(&self.mhc_res, self.mhc_hc * self.gdn_hidden)
    }

    /// Fused FFN mHC read: optional `combine(attn block, mhc_inj)` -> mHC read
    /// (norm from cached GPU gamma, residual from `mhc_res`) -> router GEMV,
    /// all in one submit. Returns `(mixed[hidden], router_logits[n_experts])`;
    /// the new inject stays in `mhc_inj` for the next combine.
    pub fn mhc_ffn_pipe(
        &self,
        l: usize,
        comb_block: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let hidden = self.gdn_hidden;
        let mats = self.mhc_mats(l, false);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("mhc_ffn_pipe: layer {l} out of range"))?;
        if let Some(b) = comb_block {
            self.upload_comb_blk(b)?;
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_block.is_some() {
            self.dispatch_combine(self.cmd);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mats, self.mhc_norm_sets[l][1], false)?;
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_router_set,
            &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 3);
        let mixed = self.read_host(&self.mhc_mix, hidden);
        let logits = self.read_host(&self.router_out, self.router_n);
        Ok((mixed, logits))
    }

'''
s=s[:a]+new1+s[b:]

# ---- replace mhc_stage
a=s.index("    /// Append the mHC read (norm -> down -> SiLU/inject -> up -> gated stream")
b=s.index("    /// Fused attention mHC read + GDN layer in ONE submit")
new2='''    /// Append the mHC read (norm -> down -> SiLU/inject -> up -> gated stream
    /// mean) to `cmd`. Residual is read from the persistent `mhc_res`; `norm_set`
    /// selects the cached per-layer gamma; output goes to `mhc_mix_dev` when
    /// `dev_out` else to host-visible `mhc_mix`.
    fn mhc_stage(
        &self,
        cmd: vk::CommandBuffer,
        mats: (MatRef, MatRef),
        norm_set: vk::DescriptorSet,
        dev_out: bool,
    ) -> Result<(), String> {
        let hc = self.mhc_hc;
        let hidden = self.gdn_hidden;
        let lo_rank = self.mhc_lo_rank;
        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not Q8_0",
                    mat.ty.name()
                ));
            }
        }
        let eps_bits = self.mhc_eps.to_bits();
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            cmd,
            norm_set,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            self.mhc_down_set,
            &mats.0,
            self.mhc_tab,
        )?;
        barrier(&self.vk, cmd);
        self.kernels.mhc_lo.dispatch(
            &self.vk,
            cmd,
            self.mhc_lo_set,
            &push_u32s(&[lo_rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [lo_rank.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            self.mhc_up_set,
            &mats.1,
            self.mhc_tab,
        )?;
        barrier(&self.vk, cmd);
        self.kernels.mhc_mixed.dispatch(
            &self.vk,
            cmd,
            if dev_out {
                self.mhc_mixed_set_dev
            } else {
                self.mhc_mixed_set
            },
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1],
        );
        Ok(())
    }

'''
s=s[:a]+new2+s[b:]

# ---- replace gdn_mix_pipe
a=s.index("    /// Fused attention mHC read + GDN layer in ONE submit")
b=s.index("    /// Fused attention mHC read + QSA input projections in ONE submit")
new3='''    /// Fused attention mHC read + GDN layer in ONE submit: optional leading
    /// `combine(previous block, mhc_inj)` -> mHC read into `mhc_mix_dev` -> GDN
    /// (qkv/beta dev sets -> conv -> delta -> gnorm -> ssm_out). Returns the
    /// attention block (gdn_out); the new inject stays in `mhc_inj`.
    pub fn gdn_mix_pipe(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_block: Option<&[f32]>,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let gm = self.gdn_mats(l).ok_or("gdn_mix_pipe: GDN layer missing")?;
        let gs = self
            .gdn_sets
            .get(l)
            .and_then(|o| o.as_ref())
            .ok_or("gdn_mix_pipe: GDN sets missing")?;
        let off = self.gdn_aux_off[l];
        if let Some(b) = comb_block {
            self.upload_comb_blk(b)?;
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_block.is_some() {
            self.dispatch_combine(self.cmd);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, self.cmd);
        let qkv_dev = self
            .gdn_qkv_dev
            .get(l)
            .and_then(|o| *o)
            .ok_or("gdn_mix_pipe: GDN qkv dev set missing")?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            qkv_dev,
            &gm[0],
            self.dense.tab_word,
        )?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.gdn_ba_dev_set,
            &gm[1],
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.q35_conv.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_conv_set,
            &push_u32s(&[
                off[0],
                l as u32 * self.gdn_conv_stride,
                self.gdn_conv_ch as u32,
                self.gdn_convk as u32,
                1,
            ]),
            [(self.gdn_conv_ch as u32).div_ceil(256), 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.q35_delta.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_delta_set,
            &push_u32s(&[
                l as u32 * self.gdn_delta_stride,
                off[1],
                off[2],
                eps.to_bits(),
                self.gdn_groups as u32,
                self.gdn_rank as u32,
                self.gdn_state as u32,
                1,
            ]),
            [self.gdn_rank as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.q4_gnorm.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_gnorm_set,
            &push_u32s(&[
                off[3],
                eps.to_bits(),
                self.gdn_rank as u32,
                self.gdn_state as u32,
                1,
            ]),
            [self.gdn_rank as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            gs.out,
            &gm[2],
            self.dense.tab_word,
        )?;
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 4);
        Ok(self.read_host(&self.gdn_out, self.gdn_hidden))
    }

'''
s=s[:a]+new3+s[b:]

# ---- replace qsa_mix_pipe
a=s.index("    /// Fused attention mHC read + QSA input projections in ONE submit")
b=s.index("    /// mHC read projections for layer")
new4='''    /// Fused attention mHC read + QSA input projections in ONE submit:
    /// optional leading combine -> mHC read into `mhc_mix_dev` -> five GEMVs
    /// (`idx_q, idx_k, wq, wk, wv`) into O slots 0..4. Returns the five
    /// vectors; the new inject stays in `mhc_inj`.
    pub fn qsa_mix_pipe(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        comb_block: Option<&[f32]>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if let Some(b) = comb_block {
            self.upload_comb_blk(b)?;
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_block.is_some() {
            self.dispatch_combine(self.cmd);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, self.cmd);
        for (i, mat) in qsa_mats.iter().take(5).enumerate() {
            self.dispatch_dev(mat, i)?;
        }
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 6);
        let mut outs = Vec::with_capacity(5);
        unsafe {
            let p = self.vk.map_raw(&self.o_buf) as *const f32;
            for (i, mat) in qsa_mats.iter().take(5).enumerate() {
                let n = mat.out_dim as usize;
                let mut v = vec![0f32; n];
                std::ptr::copy_nonoverlapping(p.add(i * O_SLOT), v.as_mut_ptr(), n);
                outs.push(v);
            }
            self.vk.unmap(&self.o_buf);
        }
        Ok(outs)
    }

'''
s=s[:a]+new4+s[b:]
s=s.replace("use crate::qwen4exp::HcMix;\n","",1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('gpu part2 patched')
