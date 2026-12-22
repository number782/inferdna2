p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()

# 1 imports + helper
s=s.replace("use inferdna2_gguf::{GgmlType, GgufSet};","use inferdna2_gguf::{GgmlType, GgufSet, dequantize_row};",1)
anchor="fn upload_f32_device(vk: &Vulkan, data: &[f32]) -> Result<Buffer, String> {"
helper='''fn load_tensor_f32(g: &GgufSet, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    let b = g.tensor_bytes(name).ok_or_else(|| format!("cannot read {name}"))?;
    let mut out = vec![0f32; t.n_elements as usize];
    dequantize_row(t.ty, b, &mut out).map_err(|e| format!("{name}: {e}"))?;
    Ok(out)
}

'''
assert anchor in s
s=s.replace(anchor,helper+anchor,1)

# 2 fields: remove mhc_normw/mhc_norm_set, add norm/combine fields
old='''    mhc_res: Buffer,
    mhc_normw: Buffer,
    mhc_xn: Buffer,'''
new='''    mhc_res: Buffer,
    mhc_xn: Buffer,'''
assert old in s; s=s.replace(old,new,1)
old='''    mhc_tab: u32,
    mhc_norm_set: vk::DescriptorSet,
    mhc_lo_set: vk::DescriptorSet,'''
new='''    mhc_tab: u32,
    /// Per-(layer,mix) mHC norm sets: [attn, ffn]; bind the persistent
    /// host-visible residual `mhc_res`, the layer's norm gamma in `hc_norm_gpu`,
    /// and `mhc_xn`.
    mhc_norm_sets: Vec<[vk::DescriptorSet; 2]>,
    hc_norm_gpu: Buffer,
    comb_blk: Buffer,
    mhc_combine_set: vk::DescriptorSet,
    mhc_lo_set: vk::DescriptorSet,'''
assert old in s; s=s.replace(old,new,1)

# 3 mhc block allocation/sets
old='''        let mhc_dim = hc * hidden;
        let mhc_res = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_normw = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_xn = alloc_f32(&vk, mhc_dim as u64, false)?;'''
new='''        let mhc_dim = hc * hidden;
        // Persistent host-visible residual: GPU PLE/combine/mHC read/write it
        // directly; host only initialises it per token and reads it for the
        // head mixer (no per-layer residual uploads).
        let mhc_res = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_xn = alloc_f32(&vk, mhc_dim as u64, false)?;'''
assert old in s; s=s.replace(old,new,1)

old='''        let mhc_norm_set = mk_set(
            &vk,
            &kernels.mhc_norm,
            &[(&mhc_res, 0), (&mhc_normw, 0), (&mhc_xn, 0)],
        );
        let mhc_lo_set = mk_set('''
new='''        // HC norm gammas for all layers packed in one device buffer; one
        // mhc_norm set per (layer, attn/ffn) so no per-read norm upload.
        let mut norm_bytes: Vec<u8> = Vec::new();
        let mut norm_off: Vec<[u64; 2]> = vec![[0; 2]; n_layer];
        for l in 0..n_layer {
            for (k, nm) in [
                "hc_attn_norm.weight",
                "hc_ffn_norm.weight",
            ]
            .iter()
            .enumerate()
            {
                let vals = load_tensor_f32(&g, &format!("blk.{l}.{nm}"))?;
                if vals.len() != mhc_dim {
                    return Err(format!(
                        "blk.{l}.{nm}: len {} != mhc_dim {mhc_dim}",
                        vals.len()
                    ));
                }
                while norm_bytes.len() % 256 != 0 {
                    norm_bytes.push(0);
                }
                norm_off[l][k] = norm_bytes.len() as u64;
                for v in &vals {
                    norm_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let hc_norm_gpu = alloc_bytes(&vk, norm_bytes.len().max(256) as u64)?;
        upload_bytes(&vk, &hc_norm_gpu, &norm_bytes)?;
        drop(norm_bytes);
        let mut mhc_norm_sets: Vec<[vk::DescriptorSet; 2]> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let a = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][0]), (&mhc_xn, 0)],
            );
            let f = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][1]), (&mhc_xn, 0)],
            );
            mhc_norm_sets.push([a, f]);
        }
        let comb_blk = alloc_f32(&vk, hidden as u64, true)?;
        let mhc_combine_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&comb_blk, 0), (&mhc_inj, 0)],
        );
        let mhc_lo_set = mk_set('''
assert old in s; s=s.replace(old,new,1)

# 4 struct init: remove mhc_normw/mhc_norm_set lines; add new
old='''            mhc_res,
            mhc_normw,
            mhc_xn,'''
new='''            mhc_res,
            mhc_xn,'''
assert old in s; s=s.replace(old,new,1)
old='''            mhc_tab,
            mhc_norm_set,
            mhc_lo_set,'''
new='''            mhc_tab,
            mhc_norm_sets,
            hc_norm_gpu,
            comb_blk,
            mhc_combine_set,
            mhc_lo_set,'''
assert old in s; s=s.replace(old,new,1)

# 5 PLE: remove hid field + use mhc_res in sets + ple_pipe signature
old='''    emb: Buffer,
    hid: Buffer,
    key_out: Buffer,'''
new='''    emb: Buffer,
    key_out: Buffer,'''
assert old in s; s=s.replace(old,new,1)
s=s.replace('''        let emb_b = alloc_f32(&self.vk, emb_dim as u64, true)?;
        let hid_b = alloc_f32(&self.vk, hc_dim as u64, true)?;
''','''        let emb_b = alloc_f32(&self.vk, emb_dim as u64, true)?;
''',1)
old='''        let set_norm_q = mk_set(
            &self.vk,
            &self.kernels.mhc_norm,
            &[(&hid_b, 0), (&gq_b, 0), (&qn_b, 0)],
        );'''
new='''        let set_norm_q = mk_set(
            &self.vk,
            &self.kernels.mhc_norm,
            &[(&self.mhc_res, 0), (&gq_b, 0), (&qn_b, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
old='''                (&val_out, 0),
                (&gate_b, 0),
                (&hid_b, 0),
            ],
        );'''
new='''                (&val_out, 0),
                (&gate_b, 0),
                (&self.mhc_res, 0),
            ],
        );'''
assert old in s; s=s.replace(old,new,1)
old='''            emb: emb_b,
            hid: hid_b,
            key_out,'''
new='''            emb: emb_b,
            key_out,'''
assert old in s; s=s.replace(old,new,1)
old='''    pub fn ple_pipe(&self, x: &mut [f32], emb: &[f32]) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;
        let hc_dim = p.hc * p.hidden;
        if x.len() != hc_dim || emb.len() != p.emb_dim {
            return Err(format!(
                "ple_pipe: x {} vs {hc_dim} / emb {} vs {}",
                x.len(),
                emb.len(),
                p.emb_dim
            ));
        }
        unsafe {
            let q = self.vk.map_raw(&p.emb) as *mut f32;
            std::ptr::copy_nonoverlapping(emb.as_ptr(), q, p.emb_dim);
            self.vk.unmap(&p.emb);
            let q = self.vk.map_raw(&p.hid) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), q, hc_dim);
            self.vk.unmap(&p.hid);
        }'''
new='''    pub fn ple_pipe(&self, emb: &[f32]) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;
        let hc_dim = p.hc * p.hidden;
        if emb.len() != p.emb_dim {
            return Err(format!(
                "ple_pipe: emb {} vs {}",
                emb.len(),
                p.emb_dim
            ));
        }
        // Residual lives in `mhc_res` (device-visible via mhc_res sets); PLE
        // reads/writes it there directly.
        unsafe {
            let q = self.vk.map_raw(&p.emb) as *mut f32;
            std::ptr::copy_nonoverlapping(emb.as_ptr(), q, p.emb_dim);
            self.vk.unmap(&p.emb);
        }'''
assert old in s; s=s.replace(old,new,1)
old='''        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        unsafe {
            let q = self.vk.map_raw(&p.hid) as *const f32;
            std::ptr::copy_nonoverlapping(q, x.as_mut_ptr(), hc_dim);
            self.vk.unmap(&p.hid);
        }
        Ok(())
    }
'''
new='''        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }
'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('gpu part1 patched')
