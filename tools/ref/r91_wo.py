p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
# fields
s=s.replace("    comb_blk: Buffer,\n    mhc_combine_set: vk::DescriptorSet,","    comb_blk: Buffer,\n    mhc_combine_set: vk::DescriptorSet,\n    /// QSA wo fusion: attn (host) -> wo GEMV (dense @ wo_in -> wo_out dev)\n    /// -> combine -> ffn mHC read + router, in one submit.\n    wo_in: Buffer,\n    wo_out: Buffer,\n    wo_sets: std::cell::RefCell<std::collections::HashMap<u8, vk::DescriptorSet>>,\n    mhc_combine_wo_set: vk::DescriptorSet,",1)
old='''        let comb_blk = alloc_f32(&vk, hidden as u64, true)?;
        let mhc_combine_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&comb_blk, 0), (&mhc_inj, 0)],
        );'''
new='''        let comb_blk = alloc_f32(&vk, hidden as u64, true)?;
        let mhc_combine_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&comb_blk, 0), (&mhc_inj, 0)],
        );
        let wo_in = alloc_f32(&vk, hidden as u64, true)?;
        let wo_out = alloc_f32(&vk, hidden as u64, false)?;
        let mhc_combine_wo_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&wo_out, 0), (&mhc_inj, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
old='''            comb_blk,
            mhc_combine_set,
            mhc_lo_set,'''
new='''            comb_blk,
            mhc_combine_set,
            wo_in,
            wo_out,
            wo_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            mhc_combine_wo_set,
            mhc_lo_set,'''
assert old in s; s=s.replace(old,new,1)

# add wo_set helper after dispatch_dev
anchor="    /// Append the mHC read (norm -> down -> SiLU/inject -> up -> gated stream"
helper='''    fn wo_set(&self, ty: GgmlType) -> Result<vk::DescriptorSet, String> {
        let (kid, is_extra) = if iq_extra_ty_code(ty).is_some() {
            (7u8, true)
        } else {
            match ty {
                GgmlType::Q4_K => (0, false),
                GgmlType::Q5_K => (1, false),
                GgmlType::Q6_K => (2, false),
                GgmlType::Q8_0 => (3, false),
                GgmlType::BF16 => (4, false),
                GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::IQ4_NL => (5, false),
                other => return Err(format!("wo_set: unsupported type {}", other.name())),
            }
        };
        if let Some(&s) = self.wo_sets.borrow().get(&kid) {
            return Ok(s);
        }
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&self.dense.buf, 0),
                    (&self.wo_in, 0),
                    (&self.wo_out, 0),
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
                5 => &self.kernels.gemv_iq,
                _ => return Err("wo_set: bad kernel id".into()),
            };
            mk_set(
                &self.vk,
                k,
                &[(&self.dense.buf, 0), (&self.wo_in, 0), (&self.wo_out, 0)],
            )
        };
        self.wo_sets.borrow_mut().insert(kid, set);
        Ok(set)
    }

'''
assert anchor in s; s=s.replace(anchor,helper+anchor,1)

# replace mhc_ffn_pipe with wo-aware version
a=s.index("    /// Fused FFN mHC read: optional `combine(attn block, mhc_inj)`")
b=s.index("    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {")
new='''    /// Fused FFN mHC read: optional leading `wo GEMV -> combine` or
    /// `combine(block, mhc_inj)` -> mHC read (norm from cached GPU gamma,
    /// residual from `mhc_res`) -> router GEMV, all in one submit. Returns
    /// `(mixed[hidden], router_logits[n_experts])`; the new inject stays in
    /// `mhc_inj` for the next combine.
    pub fn mhc_ffn_pipe(
        &self,
        l: usize,
        comb_block: Option<&[f32]>,
        wo: Option<(MatRef, &[f32])>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let hidden = self.gdn_hidden;
        let mats = self.mhc_mats(l, false);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("mhc_ffn_pipe: layer {l} out of range"))?;
        if let Some((_, attn)) = wo {
            if attn.len() != hidden {
                return Err(format!(
                    "mhc_ffn_pipe: wo attn len {} != hidden {hidden}",
                    attn.len()
                ));
            }
            unsafe {
                let p = self.vk.map_raw(&self.wo_in) as *mut f32;
                std::ptr::copy_nonoverlapping(attn.as_ptr(), p, hidden);
                self.vk.unmap(&self.wo_in);
            }
        } else if let Some(b) = comb_block {
            self.upload_comb_blk(b)?;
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
            self.kernels.mhc_combine.dispatch(
                &self.vk,
                self.cmd,
                self.mhc_combine_wo_set,
                &push_u32s(&[hidden as u32, self.mhc_hc as u32]),
                [hidden.div_ceil(256) as u32, self.mhc_hc as u32, 1],
            );
            barrier(&self.vk, self.cmd);
        } else if comb_block.is_some() {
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
s=s[:a]+new+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)

p2=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
t=open(p2,encoding='utf-8').read()
# QSA GPU arm: return attn (pre-wo), don't call gemv_dense
old='''                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        let out = gpu.gemv_dense(&mats[5], &attn)?;
                        (out, Vec::new())
                    }
                }
            } else {'''
new='''                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        // wo is fused into the combine+ffn submit.
                        let _ = mats;
                        (attn, Vec::new())
                    }
                }
            } else {'''
assert old in t; t=t.replace(old,new,1)
# ffn GPU arm: choose wo for QSA or block for GDN
old='''            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
                let (mixed, logits) = gpu.mhc_ffn_pipe(l, Some(&block))?;
                (
                    HcMix {
                        mixed,
                        inject: Vec::new(),
                    },
                    Some(logits),
                )
            } else {'''
new='''            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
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
assert old in t; t=t.replace(old,new,1)
open(p2,'w',encoding='utf-8',newline='').write(t)
print('wo fusion patched')
