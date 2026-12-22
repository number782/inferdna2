p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
s=s.replace("    mhc_res: Buffer,\n    mhc_xn: Buffer,","    mhc_res: Buffer,\n    res_host: Buffer,\n    mhc_xn: Buffer,",1)
old='''        let mhc_res = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_xn = alloc_f32(&vk, mhc_dim as u64, false)?;'''
new='''        let mhc_res = alloc_f32(&vk, mhc_dim as u64, false)?;
        let res_host = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_xn = alloc_f32(&vk, mhc_dim as u64, false)?;'''
assert old in s; s=s.replace(old,new,1)
old='''            mhc_res,
            mhc_xn,'''
new='''            mhc_res,
            res_host,
            mhc_xn,'''
assert old in s; s=s.replace(old,new,1)
old='''    /// Initialise the host-visible GPU residual for a token.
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
'''
new='''    /// Initialise the device-local GPU residual for a token (host staging ->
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

    /// Download the final device-local residual for the host-side head mixer.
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
'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('residual device-local patched')
