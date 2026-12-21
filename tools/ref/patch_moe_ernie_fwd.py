p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
anchor='    fn decode_token_inner(&mut self, token: u32, want_logits: bool) -> Result<(), String> {'
assert anchor in t
code=r'''    /// ERNIE-4.5-MoE token decode: dense layer 0 with IQ4_XS FFN, then 27 MoE
    /// layers (64 experts top-6 + IQ2_S q/k, Q4_K v, IQ3_S o, IQ3_S gate/up,
    /// IQ4_XS down, always-on Q5_K/Q8_0 shared expert, router bias, NORM RoPE).
    /// Sequential per layer (no overlap pipeline); same math as the grouped path.
    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        let cfg = self.cfg.clone();
        let t0 = Instant::now();
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;
        let mut gpu_ns: u64 = 0;
        let mut submit = |this: &mut Self, cmd: vk::CommandBuffer| -> Result<(), String> {
            this.vk.end_cmd(cmd);
            let tw = Instant::now();
            this.vk.submit_wait(this.vk.compute.handle, cmd, this.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            Ok(())
        };
        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        let lw0 = self.layers[0];
        if !lw0.is_moe {
            let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
            let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
            let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
            self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
        }
        submit(self, cmd)?;
        // MoE layers (layer 0 too if a model has no dense lead).
        for layer in 0..n_layers {
            let lw = self.layers[layer as usize];
            if !lw.is_moe {
                continue;
            }
            if layer > 0 {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
            }
            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            let (slots, copies) = self.resolve_and_stage(layer, &ids, &ws)?;
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
        }
        // Final norm + lm_head.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        if want_logits {
            self.append_head(cmd)?;
        }
        submit(self, cmd)?;
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

    /// ERNIE-4.5-MoE grouped/chunked prefill (sequential FFN per layer):
    /// batched attention + ffn_norm + router, host routing with bias, per-expert
    /// grouped IQ GEMMs, then shared-expert/dense FFN.
    fn prefill_grouped_chunk_ernie(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), String> {
        let cfg = self.cfg.clone();
        let m = tokens.len() as u32;
        if m == 0 {
            return Err("empty prefill chunk".into());
        }
        if m > self.chunk.max(1) {
            return Err(format!("chunk of {m} exceeds prefill capacity {}", self.chunk));
        }
        let base_pos = self.pos;
        if base_pos + m > self.max_ctx {
            return Err(format!("context limit {} reached; raise --ctx", self.max_ctx));
        }
        let t0 = Instant::now();
        let mut gpu_ns: u64 = 0;
        let cmd = self.cmd;
        let h = cfg.hidden;
        let ff = cfg.moe_ffn;
        let ne = cfg.n_experts as usize;
        let n_use = cfg.n_experts_used as usize;
        let n_layers = cfg.n_layers;
        let mut submit = |this: &mut Self, cmd: vk::CommandBuffer| -> Result<(), String> {
            this.vk.end_cmd(cmd);
            let tw = Instant::now();
            this.vk.submit_wait(this.vk.compute.handle, cmd, this.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            Ok(())
        };
        // Embed all chunk tokens.
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        for (ti, &token) in tokens.iter().enumerate() {
            if token >= cfg.vocab {
                return Err(format!("token id {token} >= vocab {}", cfg.vocab));
            }
            self.dispatch_deq_row(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + token * rb,
                ti as u32 * h,
                h,
                self.set_deq_batch,
                self.res_tab_word,
            )?;
        }
        barrier(self.vk, cmd);
        // Layer 0 attention (+ dense FFN if layer 0 is dense).
        self.append_group_pre_attn(cmd, 0, base_pos, m)?;
        let lw0 = self.layers[0];
        if !lw0.is_moe {
            let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
            let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
            let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
            self.append_ffn_gemm_batch(cmd, dg, du, dd, cfg.ffn, m)?;
        }
        submit(self, cmd)?;
        for layer in 0..n_layers {
            let lw = self.layers[layer as usize];
            if lw.is_moe {
                let router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);
                let mut groups: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
                let calib_base = layer as usize * ne;
                for ti in 0..m as usize {
                    let (ids, ws) = self.route(layer, &router[ti * ne..(ti + 1) * ne])?;
                    if let Some(c) = self.calib.as_mut() {
                        for &e in &ids {
                            c[calib_base + (e as usize).min(ne - 1)] += 1;
                        }
                    }
                    for (k, &e) in ids.iter().enumerate() {
                        groups[e as usize].push((ti as u32, ws[k]));
                    }
                }
                let mut starts = vec![0u32; ne];
                let mut idx_pos = 0usize;
                for e in 0..ne {
                    starts[e] = idx_pos as u32;
                    for &(ti, w) in &groups[e] {
                        unsafe {
                            *(self.grp_idx_ptr as *mut u32).add(idx_pos) = ti;
                            *(self.grp_w_ptr as *mut f32).add(idx_pos) = w;
                        }
                        idx_pos += 1;
                    }
                }
                let mut remaining = vec![false; ne];
                for e in 0..ne {
                    remaining[e] = !groups[e].is_empty();
                }
                let per = self.slots_per_layer as usize;
                let li = layer as usize;
                let cached: Vec<bool> = (0..ne)
                    .map(|e| {
                        let eu = e as u32;
                        (0..per).any(|s| self.layer_owner[li][s] == eu)
                    })
                    .collect();
                let mut order: Vec<usize> = (0..ne).filter(|&e| !groups[e].is_empty()).collect();
                order.sort_by_key(|&e| (!cached[e] as u8, groups[e].len(), e));
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                for e in order {
                    let count = groups[e].len() as u32;
                    remaining[e] = false;
                    let (slot, hit) = self.resolve_group_slot(layer, e as u32, &remaining);
                    if hit {
                        self.stats.hits += count as u64;
                    } else {
                        self.stats.misses += count as u64;
                    }
                    let (base, goff, uoff, doff) = self.slot_offsets(layer, slot);
                    let buf = (layer / self.layers_per_buf) as usize;
                    if !hit {
                        let copies = [
                            StageCopy {
                                arena: lw.gate.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.gate.expert_bytes,
                                dst_off: (base + self.slot_gate_off) as u64,
                                size: lw.gate.expert_bytes,
                            },
                            StageCopy {
                                arena: lw.up.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.up.expert_bytes,
                                dst_off: (base + self.slot_up_off) as u64,
                                size: lw.up.expert_bytes,
                            },
                            StageCopy {
                                arena: lw.down.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.down.expert_bytes,
                                dst_off: (base + self.slot_down_off) as u64,
                                size: lw.down.expert_bytes,
                            },
                        ];
                        self.stats.bytes_uploaded +=
                            lw.gate.expert_bytes + lw.up.expert_bytes + lw.down.expert_bytes;
                        self.barrier_compute_to_transfer(cmd);
                        self.apply_copies(cmd, &copies);
                    }
                    let big = count >= self.group16_min;
                    let big_q6 = count >= self.group16_q6_min && self.group16_q6;
                    let kgu = match lw.gate.ty {
                        GgmlType::Q4_K => {
                            if big {
                                if self.group16_n64 {
                                    &self.kernels.moe_group_gemm_q4k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q4k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q4k
                            }
                        }
                        GgmlType::Q6_K => {
                            if big_q6 {
                                if self.group_q6_n64 {
                                    &self.kernels.moe_group_gemm_q6k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q6k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q6k
                            }
                        }
                        GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
                        GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
                        t => return Err(format!("moe gate quant type {} unsupported", t.name())),
                    };
                    let kdn = match lw.down.ty {
                        GgmlType::Q4_K => {
                            if big {
                                if self.group16_n64 {
                                    &self.kernels.moe_group_gemm_q4k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q4k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q4k
                            }
                        }
                        GgmlType::Q6_K => {
                            if big_q6 {
                                if self.group_q6_n64 {
                                    &self.kernels.moe_group_gemm_q6k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q6k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q6k
                            }
                        }
                        GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
                        GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
                        GgmlType::IQ4_XS => &self.kernels.gemm_iq4xs_n64,
                        t => return Err(format!("moe down quant type {} unsupported", t.name())),
                    };
                    let n64_gu = matches!(
                        lw.gate.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S
                    ) || (matches!(lw.gate.ty, GgmlType::Q4_K) && big && self.group16_n64)
                        || (matches!(lw.gate.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64);
                    let n64_dn = matches!(
                        lw.down.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                    ) || (matches!(lw.down.ty, GgmlType::Q4_K) && big && self.group16_n64)
                        || (matches!(lw.down.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64);
                    let gx_gu = if n64_gu { ff.div_ceil(64) } else { ff.div_ceil(32) };
                    let gx_dn = if n64_dn { h.div_ceil(64) } else { h.div_ceil(32) };
                    let tile_gu = match lw.gate.ty {
                        GgmlType::Q4_K => big,
                        GgmlType::Q6_K => big_q6,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S => true,
                        _ => false,
                    };
                    let tile_dn = match lw.down.ty {
                        GgmlType::Q4_K => big,
                        GgmlType::Q6_K => big_q6,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS => true,
                        _ => false,
                    };
                    let slot_tab = self.slot_tab_word(buf);
                    let gy_gu = if tile_gu { count.div_ceil(16) } else { count.div_ceil(8) };
                    let gy_dn = if tile_dn { count.div_ceil(16) } else { count.div_ceil(8) };
                    let idx_off = starts[e];
                    self.kernels.gather_rows.dispatch(
                        self.vk,
                        cmd,
                        self.set_gather,
                        &push_u32s(&[h, count, idx_off]),
                        [h.div_ceil(256), count, 1],
                    );
                    barrier(self.vk, cmd);
                    let pgate = if matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                        let ty = if lw.gate.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
                        push_u32s(&[goff, h, ff, count, ty, slot_tab])
                    } else {
                        push_u32s(&[goff, h, ff, count])
                    };
                    let pup = if matches!(lw.up.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                        let ty = if lw.up.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
                        push_u32s(&[uoff, h, ff, count, ty, slot_tab])
                    } else {
                        push_u32s(&[uoff, h, ff, count])
                    };
                    kgu.dispatch(self.vk, cmd, self.set_ffn_gate[buf], &pgate, [gx_gu, gy_gu, 1]);
                    kgu.dispatch(self.vk, cmd, self.set_ffn_up[buf], &pup, [gx_gu, gy_gu, 1]);
                    barrier(self.vk, cmd);
                    dispatch_silu(
                        self.vk,
                        &self.kernels.silu_mul,
                        cmd,
                        self.set_silu_batch,
                        count * ff,
                    );
                    barrier(self.vk, cmd);
                    let pdn = if matches!(
                        lw.down.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                    ) {
                        let ty = match lw.down.ty {
                            GgmlType::IQ3_XXS => 2u32,
                            GgmlType::IQ3_S => 3u32,
                            _ => 4u32,
                        };
                        push_u32s(&[doff, ff, h, count, ty, slot_tab])
                    } else {
                        push_u32s(&[doff, ff, h, count])
                    };
                    kdn.dispatch(self.vk, cmd, self.set_ffn_down[buf], &pdn, [gx_dn, gy_dn, 1]);
                    barrier(self.vk, cmd);
                    self.kernels.moe_group_accum.dispatch(
                        self.vk,
                        cmd,
                        self.set_accum,
                        &push_u32s(&[h, count, idx_off, idx_off]),
                        [h.div_ceil(256), count, 1],
                    );
                    barrier(self.vk, cmd);
                }
                if let Some(sh) = lw.shexp {
                    self.append_ffn_gemm_batch(cmd, sh.gate, sh.up, sh.down, sh.ff, m)?;
                }
                submit(self, cmd)?;
            }
            if layer + 1 < n_layers {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_group_pre_attn(cmd, layer + 1, base_pos, m)?;
                submit(self, cmd)?;
            }
        }
        if want_logits {
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            dispatch_rmsnorm(
                self.vk,
                &self.kernels.rmsnorm,
                cmd,
                self.set_rms_last,
                h,
                1,
                h,
                (m - 1) * h,
                self.out_norm.off_f32,
                0,
                cfg.rms_eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(
                self.vk,
                &self.kernels,
                cmd,
                self.set_lm_batch,
                &self.out_w,
                self.res_tab_word,
            )?;
            barrier(self.vk, cmd);
            copy_to_host(
                self.vk,
                cmd,
                &self.logits,
                &self.logits_host,
                cfg.vocab as u64 * 4,
            );
            submit(self, cmd)?;
        }
        self.pos += m;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += m as u64;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

'''
t=t[:t.index(anchor)]+code+t[t.index(anchor):]
# hook decode_token_inner
old='''    fn decode_token_inner(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
'''
new='''    fn decode_token_inner(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if self.cfg.arch == "ernie4_5-moe" {
            return self.decode_token_ernie(token, want_logits);
        }
'''
assert old in t
t=t.replace(old,new,1)
# hook prefill
old='''        // Long prompts use the grouped/chunked prefill path (amortises expert loads
        // and uses batched GEMMs); short prompts and `--chunk 0` use token-by-token.
        // `INF_MOE_PREFILL=token` forces the token-by-token path for parity testing.
        let prefill_mode = std::env::var("INF_MOE_PREFILL").ok();'''
new='''        // Long prompts use the grouped/chunked prefill path (amortises expert loads
        // and uses batched GEMMs); short prompts and `--chunk 0` use token-by-token.
        // `INF_MOE_PREFILL=token` forces the token-by-token path for parity testing.
        if self.cfg.arch == "ernie4_5-moe" {
            let pm = std::env::var("INF_MOE_PREFILL").ok();
            let ft = pm.as_deref() == Some("token");
            let fg = pm.as_deref() == Some("group");
            let chunk = self.chunk as usize;
            if !fg && (ft || chunk == 0 || prompt.len() < MOE_GROUP_MIN) {
                let n = prompt.len();
                for (i, &tk) in prompt.iter().enumerate() {
                    self.decode_token_ernie(tk, i + 1 == n)?;
                }
            } else {
                let mut off = 0usize;
                while off < prompt.len() {
                    let end = (off + chunk).min(prompt.len());
                    let want = end == prompt.len();
                    self.prefill_grouped_chunk_ernie(&prompt[off..end], want)?;
                    off = end;
                }
            }
            return Ok(());
        }
        let prefill_mode = std::env::var("INF_MOE_PREFILL").ok();'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ernie forward inserted')
