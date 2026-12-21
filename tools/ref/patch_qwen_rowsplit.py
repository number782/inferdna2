p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
a=t.index('            // Build CPU jobs (missed experts, read directly from the host arena).')
b=t.index('            // Wait for the GPU FFN, fold CPU outputs and ship the h-float partial.', a)
new = r'''            // Build row-split CPU tasks for the missed experts (read from the
            // host arena). Splitting rows across the pool lets 1-2 experts per
            // layer use all worker threads.
            let lw = self.layers[layer as usize];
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
            for (j, &i) in cpu_idx.iter().enumerate() {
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
                        act: acts.as_ptr().add(j * ff_us),
                        out: unsafe { jobs_out.as_mut_ptr().add(j * h) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            // Phase A: GPU FFN for hits/uploaded experts (async).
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
            // CPU computes missed experts while the GPU runs phase A.
            let tc = Instant::now();
            {
                let pool = self
                    .cpu_pool
                    .as_mut()
                    .ok_or("cpu-share pool missing during decode")?;
                pool.run(t1);
                pool.run(t2);
            }
            cpu_ns += tc.elapsed().as_nanos() as u64;
'''
t=t[:a]+new+t[b:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('qwen cpu path row-split updated')
