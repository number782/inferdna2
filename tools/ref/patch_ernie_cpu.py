p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
marker='    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {'
assert marker in t
new = r'''    /// Round 25: ERNIE-4.5-MoE decode with CPU-share of missed experts.
    /// Same per-layer pipeline as the Qwen3 CPU-share path; ERNIE routing uses
    /// per-layer bias (`route`) and its MoE layers carry an always-on GPU shared
    /// expert (inside `append_ffn`). Leading dense layers (layer 0) run first.
    fn decode_token_ernie_cpu_share(
        &mut self,
        token: u32,
        want_logits: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg.clone();
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        if token >= cfg.vocab {
            return Err(format!("token id {token} >= vocab {}", cfg.vocab));
        }
        let t0 = Instant::now();
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;
        let h = cfg.hidden as usize;
        let ff = cfg.moe_ffn;
        let poll = self.poll_on;
        let mut gpu_ns: u64 = 0;
        let mut cpu_ns: u64 = 0;
        let bytes0 = self.stats.bytes_uploaded;
        macro_rules! submit_cmd {
            () => {{
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                if poll {
                    let seq = self.poll_seq;
                    self.vk.submit_poll_wait(
                        self.vk.compute.handle,
                        cmd,
                        self.fence,
                        self.poll_marker_ptr,
                        seq,
                    );
                } else {
                    self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                }
                gpu_ns += tw.elapsed().as_nanos() as u64;
            }};
        }
        let first_moe = (0..n_layers as usize)
            .find(|&l| self.layers[l].is_moe)
            .ok_or("ERNIE decode: no MoE layer")? as u32;
        // Embed + leading dense layers (with pre-attn between) + first MoE pre-attn.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        for l in 0..first_moe {
            let lw = self.layers[l as usize];
            if !lw.is_moe {
                let dg = lw.dense_gate.ok_or("ERNIE dense layer missing ffn_gate")?;
                let du = lw.dense_up.ok_or("ERNIE dense layer missing ffn_up")?;
                let dd = lw.dense_down.ok_or("ERNIE dense layer missing ffn_down")?;
                self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
            }
            self.append_pre_attn(cmd, l + 1, pos)?;
        }
        submit_cmd!();
        let mut router = self.read_router();
        let mut xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);

        for layer in first_moe..n_layers {
            let lw = self.layers[layer as usize];
            if !lw.is_moe {
                continue;
            }
            let (ids, ws) = self.route(layer, &router)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            let (slots, copies, cpu_mask) =
                self.resolve_and_stage_ex(layer, &ids, &ws, true)?;
            let mut gpu_slots: Vec<u32> = Vec::new();
            let mut gpu_ws: Vec<f32> = Vec::new();
            let mut cpu_idx: Vec<usize> = Vec::new();
            for i in 0..ids.len() {
                if cpu_mask[i] {
                    cpu_idx.push(i);
                } else {
                    gpu_slots.push(slots[i]);
                    gpu_ws.push(ws[i]);
                }
            }
            let last = layer + 1 == n_layers;
            if cpu_idx.is_empty() {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.apply_copies(cmd, &copies);
                self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
                if !last {
                    self.append_pre_attn(cmd, layer + 1, pos)?;
                } else if want_logits {
                    self.append_head(cmd)?;
                }
                submit_cmd!();
                if !last {
                    router = self.read_router();
                    xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
                }
                continue;
            }
            let ncpu = cpu_idx.len();
            let ff_us = ff as usize;
            let mut acts = vec![0f32; ncpu * ff_us];
            let mut jobs_out = vec![0f32; ncpu * h];
            let mut cpu_ws: Vec<f32> = Vec::with_capacity(ncpu);
            let nthreads = self.cpu_pool.as_ref().map(|p| p.threads()).unwrap_or(1);
            let chunks = nthreads.div_ceil(ncpu).clamp(1, 8) as u32;
            let mut gp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut up_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut dp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            for &i in &cpu_idx {
                let e = ids[i];
                cpu_ws.push(ws[i]);
                let g_off = (e as u64 * lw.gate.expert_bytes) as usize;
                let u_off = (e as u64 * lw.up.expert_bytes) as usize;
                let d_off = (e as u64 * lw.down.expert_bytes) as usize;
                gp_v.push(unsafe { self.arena_ptrs[lw.gate.arena_idx].add(g_off) } as *const u8);
                up_v.push(unsafe { self.arena_ptrs[lw.up.arena_idx].add(u_off) } as *const u8);
                dp_v.push(unsafe { self.arena_ptrs[lw.down.arena_idx].add(d_off) } as *const u8);
            }
            let mut t1: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (ff + chunks - 1) / chunks;
                    let rs = (c * per).min(ff);
                    let re = ((c + 1) * per).min(ff);
                    if rs >= re {
                        continue;
                    }
                    t1.push(crate::cpu_share::CpuTask::GateUp {
                        gate: gp_v[j],
                        up: up_v[j],
                        gate_ty: lw.gate.ty,
                        up_ty: lw.up.ty,
                        h: cfg.hidden,
                        x: xn.as_ptr(),
                        act: unsafe { acts.as_mut_ptr().add(j * ff_us) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            let mut t2: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (cfg.hidden + chunks - 1) / chunks;
                    let rs = (c * per).min(cfg.hidden);
                    let re = ((c + 1) * per).min(cfg.hidden);
                    if rs >= re {
                        continue;
                    }
                    t2.push(crate::cpu_share::CpuTask::Down {
                        down: dp_v[j],
                        down_ty: lw.down.ty,
                        ff,
                        act: unsafe { acts.as_ptr().add(j * ff_us) },
                        out: unsafe { jobs_out.as_mut_ptr().add(j * h) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            // Phase A: GPU FFN (cached/uploaded experts + shared expert) async.
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
            self.vk.end_cmd(cmd);
            self.vk.submit_timeline(
                self.vk.compute.handle,
                cmd,
                None,
                None,
                self.fence,
            );
            let tc = Instant::now();
            {
                let pool = self
                    .cpu_pool
                    .as_mut()
                    .ok_or("cpu-share pool missing during ERNIE decode")?;
                pool.run(t1);
                pool.run(t2);
            }
            cpu_ns += tc.elapsed().as_nanos() as u64;
            let tw = Instant::now();
            self.vk.wait_fence(self.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            let mut partial = vec![0f32; h];
            for (j, &w) in cpu_ws.iter().enumerate() {
                let ob = &jobs_out[j * h..(j + 1) * h];
                for r in 0..h {
                    partial[r] += w * ob[r];
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    partial.as_ptr(),
                    self.cpu_dx_host_ptr as *mut f32,
                    h,
                );
            }
            // Phase B: upload partial, x += partial, then next layer or head.
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.cpu_dx_host.buffer,
                    self.cpu_dx_dev.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: h as u64 * 4,
                    }],
                );
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    ..Default::default()
                };
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_cpu, h as u32);
            barrier(self.vk, cmd);
            if !last {
                self.append_pre_attn(cmd, layer + 1, pos)?;
            } else if want_logits {
                self.append_head(cmd)?;
            }
            submit_cmd!();
            if !last {
                router = self.read_router();
                xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
            }
        }
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        self.stats.cpu_ms += cpu_ns as f64 / 1e6;
        if std::env::var("INF_CPU_SHARE_DEBUG").is_ok() {
            eprintln!(
                "[cpu-share] pos={} total {:.1} ms (gpu-wait {:.1}, cpu {:.1}) uploaded {:.0} MB",
                pos,
                total_ms,
                gpu_ms,
                cpu_ns as f64 / 1e6,
                (self.stats.bytes_uploaded - bytes0) as f64 / 1e6
            );
        }
        Ok(())
    }

'''
t=t.replace(marker, new+marker,1)
old='''    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        let cfg = self.cfg.clone();'''
newcall='''    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if self.cpu_share > 0 {
            return self.decode_token_ernie_cpu_share(token, want_logits);
        }
        let cfg = self.cfg.clone();'''
assert old in t
t=t.replace(old,newcall,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ERNIE cpu-share inserted')
