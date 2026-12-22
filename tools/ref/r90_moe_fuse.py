p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
a=s.index("        if !gc.is_empty() {\n            let mb = vk::MemoryBarrier {")
b=s.index("        for k in 0..ids.len() {\n            let d = &outs_b[k];")
new='''        let t_copy = t_moe.elapsed().as_secs_f64() * 1000.0;

        // ---- One submit for the whole MoE layer: merged expert-cache DMA
        //      copies -> 18 gate/up GEMVs -> GPU SiLU*mul -> 9 down GEMVs.
        //      Only the 9 down outputs (72 KiB) return to the host for the
        //      weighted sum + shared-expert gate.
        let mut out = vec![0f32; hidden];
        self.put_x(0, x)?;
        let [sg, su, sd] = self.shared_mats[l];
        let mut jobs_a: Vec<(WKind, MatRef, usize, usize)> =
            Vec::with_capacity(2 * ids.len() + 2);
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            jobs_a.push((
                WKind::Cache,
                MatRef {
                    off: base as u32,
                    ty: e.gate_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                0,
                2 * k,
            ));
            jobs_a.push((
                WKind::Cache,
                MatRef {
                    off: (base + e.ag) as u32,
                    ty: e.up_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                0,
                2 * k + 1,
            ));
        }
        jobs_a.push((WKind::Shared, sg, 0, 16));
        jobs_a.push((WKind::Shared, su, 0, 17));
        let mut jobs_b: Vec<(WKind, MatRef, usize, usize)> =
            Vec::with_capacity(ids.len() + 1);
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride + e.ag + e.au;
            jobs_b.push((
                WKind::Cache,
                MatRef {
                    off: base as u32,
                    ty: e.down_ty,
                    in_dim: ff as u32,
                    out_dim: hidden as u32,
                },
                k,
                k,
            ));
        }
        jobs_b.push((WKind::Shared, sd, 8, 8));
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
        for &(kind, mat, xs, os) in &jobs_a {
            let wb = self.wbuf(kind);
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv(&self.vk, &self.kernels, self.cmd, set, &mat, wb.tab_word)?;
            }
        }
        barrier(&self.vk, self.cmd);
        for set in &self.silu_sets {
            self.kernels.silu_mul.dispatch(
                &self.vk,
                self.cmd,
                *set,
                &push_u32s(&[ff as u32]),
                [(ff as u32).div_ceil(64), 1, 1],
            );
        }
        barrier(&self.vk, self.cmd);
        for &(kind, mat, xs, os) in &jobs_b {
            let wb = self.wbuf(kind);
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv(&self.vk, &self.kernels, self.cmd, set, &mat, wb.tab_word)?;
            }
        }
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + (jobs_a.len() + jobs_b.len() + 9) as u64);
        let mut outs_b: Vec<Vec<f32>> = Vec::with_capacity(ids.len() + 1);
        unsafe {
            let p = self.vk.map_raw(&self.o_buf) as *const f32;
            for k in 0..=ids.len() {
                let mut v = vec![0f32; hidden];
                std::ptr::copy_nonoverlapping(p.add(k * O_SLOT), v.as_mut_ptr(), hidden);
                outs_b.push(v);
            }
            self.vk.unmap(&self.o_buf);
        }
'''
s=s[:a]+new+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('moe fused body replaced')
