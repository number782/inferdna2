p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()

# ---- re-add finish_head before read_host
anchor="    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {"
method='''    /// Finish a token in one submit: combine the last MoE output
    /// (`moe_out_dev`, `mhc_inj`) into the device residual -> head mHC read
    /// (cached norm, head down -> `mhc_lo` -> head up -> `mhc_mixed`) ->
    /// lm_head GEMV into `o_buf`; returns `logits[vocab]`.
    pub fn finish_head(&self) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let lo_rank = self.mhc_lo_rank;
        let vocab = self.o_cap;
        let eps_bits = self.mhc_eps.to_bits();
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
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
            self.mhc_mixed_set,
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
assert anchor in s
s=s.replace(anchor,method+anchor,1)

# ---- PLE: add leading combine option
s=s.replace('''    pub fn ple_pipe(&self, emb: &[f32]) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;''','''    pub fn ple_pipe(&self, emb: &[f32], comb_moe: bool) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;''',1)
old='''        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_key,'''
new='''        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, self.cmd);
        }
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_key,'''
assert old in s; s=s.replace(old,new,1)

# ---- rewrite moe
a=s.index("    /// MoE FFN for one layer: copy the 8 selected experts to scratch, run")
b=s.index("impl Drop for Qwen4Gpu {")
new_moe='''    /// MoE FFN for one layer, all on device: merged expert-cache DMA copies ->
    /// 18 gate/up GEMVs reading X from `mhc_mix_dev` -> one 9-way
    /// `silu_mul_multi` -> 9 down GEMVs -> `moe_reduce_mix` (weighted sum +
    /// shared-expert sigmoid gate) into `moe_out_dev`. No host I/O; the shared
    /// gate vector lives in `shexp_gate_gpu`.
    pub fn moe(
        &self,
        l: usize,
        ids: &[usize],
        ws: &[f32],
        hidden: usize,
        ff: usize,
    ) -> Result<(), String> {
        let t_moe = Instant::now();
        let e = &self.exp[l];
        // ---- expert cache lookup (64 LRU slots/layer) + DMA misses from the
        //      imported host arena into cache slots.
        let mut slots: Vec<usize> = Vec::with_capacity(ids.len());
        let mut gc: Vec<vk::BufferCopy> = Vec::new();
        let mut uc: Vec<vk::BufferCopy> = Vec::new();
        let mut dc: Vec<vk::BufferCopy> = Vec::new();
        let clock = self.cache_clock.get() + 1;
        self.cache_clock.set(clock);
        {
            let mut cids = self.cache_ids.borrow_mut();
            let mut ctick = self.cache_tick.borrow_mut();
            for &ex in ids.iter() {
                let ce = ex as u32;
                let slot = match cids[l].iter().position(|&v| v == ce) {
                    Some(s) => {
                        ctick[l][s] = clock;
                        s
                    }
                    None => {
                        let s = (0..CACHE_SLOTS)
                            .min_by_key(|&s| ctick[l][s])
                            .unwrap_or(0);
                        cids[l][s] = ce;
                        ctick[l][s] = clock;
                        let dst = self.cache_base[l] + s as u64 * e.stride;
                        gc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.gate_b,
                            dst_offset: dst,
                            size: e.gate_b,
                        });
                        uc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.up_b,
                            dst_offset: dst + e.ag,
                            size: e.up_b,
                        });
                        dc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.down_b,
                            dst_offset: dst + e.ag + e.au,
                            size: e.down_b,
                        });
                        s
                    }
                };
                slots.push(slot);
            }
        }
        let [sg, su, sd] = self.shared_mats[l];
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if !gc.is_empty() {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][0]].buffer,
                    self.cache.buf.buffer,
                    &gc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][1]].buffer,
                    self.cache.buf.buffer,
                    &uc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][2]].buffer,
                    self.cache.buf.buffer,
                    &dc,
                );
                self.vk.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
        }
        // Gate/up for the 8 routed experts + shared expert (X = mhc_mix_dev).
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            for (off, ty, os) in [
                (base, e.gate_ty, 2 * k),
                (base + e.ag, e.up_ty, 2 * k + 1),
            ] {
                let mat = MatRef {
                    off: off as u32,
                    ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                };
                self.moe_gate_dispatch(WKind::Cache, &mat, os)?;
            }
        }
        self.moe_gate_dispatch(WKind::Shared, &sg, 16)?;
        self.moe_gate_dispatch(WKind::Shared, &su, 17)?;
        barrier(&self.vk, self.cmd);
        // One dispatch for all 9 SiLU*mul (O slots -> X slots 0..8).
        self.kernels.silu_mul_multi.dispatch(
            &self.vk,
            self.cmd,
            self.moe_silu_set,
            &push_u32s(&[ff as u32]),
            [(ff as u32).div_ceil(64), 9, 1],
        );
        barrier(&self.vk, self.cmd);
        // Down projections read X slot k and write O slot k (shared at 8).
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride + e.ag + e.au;
            let mat = MatRef {
                off: base as u32,
                ty: e.down_ty,
                in_dim: ff as u32,
                out_dim: hidden as u32,
            };
            let set = self.batch_set(WKind::Cache, mat.ty, k, k)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    self.cmd,
                    set,
                    &mat,
                    self.cache.tab_word,
                )?;
            }
        }
        {
            let mut mat = sd;
            mat.in_dim = ff as u32;
            mat.out_dim = hidden as u32;
            let set = self.batch_set(WKind::Shared, mat.ty, 8, 8)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    self.cmd,
                    set,
                    &mat,
                    self.shared.tab_word,
                )?;
            }
        }
        barrier(&self.vk, self.cmd);
        // Weighted sum + shared-expert sigmoid gate -> moe_out_dev.
        let mut pc: Vec<u32> = Vec::with_capacity(11);
        pc.push(hidden as u32);
        pc.push(8u32);
        pc.push((l * hidden) as u32);
        for k in 0..8 {
            pc.push(ws.get(k).copied().unwrap_or(0.0).to_bits());
        }
        self.kernels.moe_reduce_mix.dispatch(
            &self.vk,
            self.cmd,
            self.moe_reduce_set,
            &pc,
            [(hidden as u32).div_ceil(256), 1, 1],
        );
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 29);
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {
            eprintln!(
                "[qwen4-gpu] moe l={} ids={:?} total={:.1}ms",
                l,
                ids,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }
}

'''
s=s[:a]+new_moe+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('gpu methods part2 patched')
