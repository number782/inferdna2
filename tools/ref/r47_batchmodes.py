p=r'crates\inferdna2-engine\src\qwen35.rs'
t=open(p,encoding='utf-8').read()
old_sig='''    pub fn forward_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<(), String> {'''
new_sig='''    fn forward_batch_impl(
        &mut self,
        tokens: &[u32],
        logits_mode: u8,
    ) -> Result<Vec<Vec<f32>>, String> {'''
assert old_sig in t
t=t.replace(old_sig,new_sig,1)
# replace tail block
old_tail='''        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        self.pos += m_u;
        Ok(())
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {'''
new_tail='''        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        self.pos += m_u;
        if logits_mode == 2 {
            let vocab = self.cfg.vocab as usize;
            let mut out = Vec::with_capacity(m);
            unsafe {
                let p = self.vk.map_raw(&self.batch.blogits_host);
                for i in 0..m {
                    let mut v = vec![0f32; vocab];
                    std::ptr::copy_nonoverlapping(
                        p.add(i * vocab * 4),
                        v.as_mut_ptr() as *mut u8,
                        vocab * 4,
                    );
                    out.push(v);
                }
                self.vk.unmap(&self.batch.blogits_host);
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }

    /// Forward a batch and return target logits for every token in the batch
    /// (used by speculative verification).
    pub fn forward_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        self.forward_batch_impl(tokens, 2)
    }

    pub fn forward_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<(), String> {
        self.forward_batch_impl(tokens, if want_last_logits { 1 } else { 0 })
            .map(|_| ())
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {'''
assert old_tail in t
t=t.replace(old_tail,new_tail,1)
# replace want_last_logits head block
start=t.index('        if want_last_logits {\n            dispatch_rmsnorm(')
end=t.index('        self.vk.end_cmd(cmd);', start)
old_block=t[start:end]
new_block='''        if logits_mode == 1 {
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_last,
                h, 1, h, ((m - 1) as u32) * h, self.out_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_lm, &out_w, 0)?;
            barrier(self.vk, cmd);
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            unsafe {
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb], &[], &[],
                );
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.logits.buffer,
                    self.logits_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: self.cfg.vocab as u64 * 4,
                    }],
                );
            }
        } else if logits_mode == 2 {
            // Batched head: RMSNorm all tokens, one GEMM over the vocab rows.
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_b,
                h, m_u, h, 0, self.out_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_lm_b, &out_w, m_u, 0)?;
            barrier(self.vk, cmd);
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            unsafe {
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb], &[], &[],
                );
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.batch.blogits.buffer,
                    self.batch.blogits_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (m * self.cfg.vocab as usize * 4) as u64,
                    }],
                );
            }
        }
'''
t=t[:start]+new_block+t[end:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('forward_batch modes patched')
