p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
# gdn_mix_pipe signature + append ffn
old='''    pub fn gdn_mix_pipe(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        eps: f32,
    ) -> Result<(), String> {'''
new='''    /// When `ffn_mats` is `Some`, the same submit continues with
    /// combine(GDN block) -> FFN mHC read -> router GEMV and returns the router
    /// logits; otherwise it ends after the GDN block. GDN layers have no host
    /// work between attention and FFN, so the default path is one submit for
    /// both instead of two.
    pub fn gdn_mix_pipe(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        eps: f32,
        ffn_mats: Option<(MatRef, MatRef)>,
    ) -> Result<Option<Vec<f32>>, String> {'''
assert old in s; s=s.replace(old,new,1)

old='''        dispatch_gemv(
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

    /// Fused attention mHC read + QSA input projections in ONE submit:'''
new='''        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            gs.out,
            &gm[2],
            self.dense.tab_word,
        )?;
        let mut logits = None;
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
        Ok(logits)
    }

    /// Fused attention mHC read + QSA input projections in ONE submit:'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)

p2=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
t=open(p2,encoding='utf-8').read()
# declare gpu_router_logits before loop
old='''        let mut pending_moe = false;

        for l in 0..self.layers.len() {'''
new='''        let mut pending_moe = false;
        let mut gpu_router_logits: Option<Vec<f32>> = None;

        for l in 0..self.layers.len() {'''
assert old in t; t=t.replace(old,new,1)
# GDN arm
old='''                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        gpu.gdn_mix_pipe(l, mhc_mats, comb, eps)?;
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (Vec::new(), Vec::new())
                    }'''
new='''                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        gpu_router_logits =
                            gpu.gdn_mix_pipe(l, mhc_mats, comb, eps, Some(gpu.mhc_mats(l, false)))?;
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (Vec::new(), Vec::new())
                    }'''
assert old in t; t=t.replace(old,new,1)
# ffn GPU arm
old='''                let logits = match &self.layers[l].mixer {
                    MixerW::Qsa(_) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        gpu.mhc_ffn_pipe(l, Some((mats[5], &block)), false)?
                    }
                    MixerW::Gdn(_) => gpu.mhc_ffn_pipe(l, None, true)?,
                };'''
new='''                let logits = match &self.layers[l].mixer {
                    MixerW::Qsa(_) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        gpu.mhc_ffn_pipe(l, Some((mats[5], &block)), false)?
                    }
                    // GDN layer: ffn mHC + router already ran in the fused
                    // attn+ffn submit (gdn_mix_pipe).
                    MixerW::Gdn(_) => gpu_router_logits.take().unwrap_or_default(),
                };'''
assert old in t; t=t.replace(old,new,1)
open(p2,'w',encoding='utf-8',newline='').write(t)
print('gdn+ffn fused patched')
