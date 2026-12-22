p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let mut logits = None;
        if let Some(ffn_mats) = ffn_mats {
            let roff = *self
                .router_off
                .get(l)
                .ok_or_else(|| format!("gdn_mix_pipe: layer {l} out of range"))?;
            barrier(&self.vk, self.cmd);
            self.dispatch_combine(self.cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, self.cmd);
            self.mhc_stage(self.cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, self.cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                self.cmd,
                self.mhc_router_dev_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            logits = Some(self.read_host(&self.router_out, self.router_n));
        }
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + if logits.is_some() { 7 } else { 4 });
        Ok(logits)'''
new='''        if let Some(ffn_mats) = ffn_mats {
            let roff = *self
                .router_off
                .get(l)
                .ok_or_else(|| format!("gdn_mix_pipe: layer {l} out of range"))?;
            barrier(&self.vk, self.cmd);
            self.dispatch_combine(self.cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, self.cmd);
            self.mhc_stage(self.cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, self.cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                self.cmd,
                self.mhc_router_dev_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
        }
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        if ffn_mats.is_some() {
            self.calls.set(self.calls.get() + 7);
            Ok(Some(self.read_host(&self.router_out, self.router_n)))
        } else {
            self.calls.set(self.calls.get() + 4);
            Ok(None)
        }'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
