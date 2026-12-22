p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()

# ---- replace upload_comb_blk .. mhc_ffn_pipe .. until read_host
a=s.index("    fn upload_comb_blk(&self, blk: &[f32]) -> Result<(), String> {")
b=s.index("    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {")
new='''    fn gemv_kid(ty: GgmlType) -> Result<(u8, bool), String> {
        if iq_extra_ty_code(ty).is_some() {
            return Ok((7, true));
        }
        match ty {
            GgmlType::Q4_K => Ok((0, false)),
            GgmlType::Q5_K => Ok((1, false)),
            GgmlType::Q6_K => Ok((2, false)),
            GgmlType::Q8_0 => Ok((3, false)),
            GgmlType::BF16 => Ok((4, false)),
            GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL => Ok((5, false)),
            other => Err(format!("unsupported GEMV type {}", other.name())),
        }
    }

    /// Gate/up GEMV set reading X from `mhc_mix_dev` (device ffn mixed) and
    /// writing O slot `os`.
    fn moe_gate_set(&self, kind: WKind, ty: GgmlType, os: usize) -> Result<vk::DescriptorSet, String> {
        let (kid, is_extra) = Self::gemv_kid(ty)?;
        let key = (kind.id(), kid, os as u16);
        if let Some(&set) = self.moe_gate_sets.borrow().get(&key) {
            return Ok(set);
        }
        let wb = self.wbuf(kind);
        let ooff = (os * O_SLOT * 4) as u64;
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&wb.buf, 0),
                    (&self.mhc_mix_dev, 0),
                    (&self.o_buf, ooff),
                    (&self.extra_tab, 0),
                ],
            )
        } else {
            let k = match kid {
                0 => {
                    if gemv_r4_on() {
                        &self.kernels.gemv_q4k_r4
                    } else {
                        &self.kernels.gemv_q4k
                    }
                }
                1 => &self.kernels.gemv_q5k,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q8k0,
                4 => &self.kernels.gemv_bf16,
                _ => &self.kernels.gemv_iq,
            };
            mk_set(
                &self.vk,
                k,
                &[(&wb.buf, 0), (&self.mhc_mix_dev, 0), (&self.o_buf, ooff)],
            )
        };
        self.moe_gate_sets.borrow_mut().insert(key, set);
        Ok(set)
    }

    fn moe_gate_dispatch(&self, kind: WKind, mat: &MatRef, os: usize) -> Result<(), String> {
        let set = self.moe_gate_set(kind, mat.ty, os)?;
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, mat, code, 0)?;
        } else {
            let wb = self.wbuf(kind);
            dispatch_gemv(&self.vk, &self.kernels, self.cmd, set, mat, wb.tab_word)?;
        }
        Ok(())
    }

    fn dispatch_combine(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        self.kernels.mhc_combine.dispatch(
            &self.vk,
            cmd,
            set,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, hc as u32, 1],
        );
    }

    /// Initialise the device-local GPU residual for a token (host staging ->
    /// VRAM copy, one small submit).
    pub fn write_residual(&self, x: &[f32]) -> Result<(), String> {
        let dim = self.mhc_hc * self.gdn_hidden;
        if x.len() != dim {
            return Err(format!("write_residual: len {} != {dim}", x.len()));
        }
        unsafe {
            let p = self.vk.map_raw(&self.res_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, dim);
            self.vk.unmap(&self.res_host);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.res_host.buffer,
                self.mhc_res.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (dim * 4) as u64,
                }],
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
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Download the final device-local residual (debug/tests only; the fused
    /// head reads it on device).
    pub fn read_residual(&self) -> Vec<f32> {
        let dim = self.mhc_hc * self.gdn_hidden;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.mhc_res.buffer,
                self.res_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (dim * 4) as u64,
                }],
            );
        }
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        self.read_host(&self.res_host, dim)
    }

    /// Fused FFN mHC read: either QSA `wo` GEMV (attn -> wo_in -> device
    /// `wo_out`) -> combine, or GDN block combine (`gdn_blk_dev`), then mHC
    /// read onto device `mhc_mix_dev`, then router GEMV reading it directly.
    /// One submit; returns only `router_logits[n_experts]`. The ffn mixed
    /// vector stays on device for the MoE gate/up GEMVs and shared gate.
    pub fn mhc_ffn_pipe(
        &self,
        l: usize,
        wo: Option<(MatRef, &[f32])>,
        comb_gdn: bool,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let mats = self.mhc_mats(l, false);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("mhc_ffn_pipe: layer {l} out of range"))?;
        if let Some((mat, attn)) = wo {
            if attn.len() != mat.in_dim as usize || attn.len() > hidden * 2 {
                return Err(format!(
                    "mhc_ffn_pipe: wo attn len {} != in_dim {}",
                    attn.len(),
                    mat.in_dim
                ));
            }
            unsafe {
                let p = self.vk.map_raw(&self.wo_in) as *mut f32;
                std::ptr::copy_nonoverlapping(attn.as_ptr(), p, attn.len());
                self.vk.unmap(&self.wo_in);
            }
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if let Some((mat, _)) = wo {
            let set = self.wo_set(mat.ty)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    self.cmd,
                    set,
                    &mat,
                    self.dense.tab_word,
                )?;
            }
            barrier(&self.vk, self.cmd);
            self.dispatch_combine(self.cmd, self.mhc_combine_wo_set);
            barrier(&self.vk, self.cmd);
        } else if comb_gdn {
            self.dispatch_combine(self.cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mats, self.mhc_norm_sets[l][1], true)?;
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_router_dev_set,
            &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 3);
        Ok(self.read_host(&self.router_out, self.router_n))
    }

'''
s=s[:a]+new+s[b:]

# ---- gdn_mix_pipe rewrite
a=s.index("    /// Fused attention mHC read + GDN layer in ONE submit:")
b=s.index("    /// Fused attention mHC read + QSA input projections in ONE submit:")
new_gdn='''    /// Fused attention mHC read + GDN layer in ONE submit: optional leading
    /// `combine(previous MoE output, mhc_inj)` from `moe_out_dev` -> mHC read
    /// into `mhc_mix_dev` -> GDN (qkv/beta dev sets -> conv -> delta -> gnorm
    /// -> ssm_out into device `gdn_blk_dev`). One submit; no host read.
    pub fn gdn_mix_pipe(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        eps: f32,
    ) -> Result<(), String> {
        let gm = self.gdn_mats(l).ok_or("gdn_mix_pipe: GDN layer missing")?;
        let gs = self
            .gdn_sets
            .get(l)
            .and_then(|o| o.as_ref())
            .ok_or("gdn_mix_pipe: GDN sets missing")?;
        let off = self.gdn_aux_off[l];
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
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
        Ok(())
    }

'''
s=s[:a]+new_gdn+s[b:]

# ---- qsa_mix_pipe rewrite
a=s.index("    /// Fused attention mHC read + QSA input projections in ONE submit:")
b=s.index("    /// mHC read projections for layer")
new_qsa='''    /// Fused attention mHC read + QSA input projections in ONE submit:
    /// optional leading combine(previous MoE, `moe_out_dev`) -> mHC read into
    /// `mhc_mix_dev` -> five GEMVs (`idx_q, idx_k, wq, wk, wv`) into O slots
    /// 0..4. Returns the five vectors; the new inject stays in `mhc_inj`.
    pub fn qsa_mix_pipe(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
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
s=s[:a]+new_qsa+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('gpu methods part1 patched')
