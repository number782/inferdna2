p=r'crates/inferdna2-kernels/src/lib.rs'
s=open(p,encoding='utf-8').read()
old='''    /// BF16 GEMV: W(bf16 bytes), X(f32), O; wave32 per row; push 12
    pub gemv_bf16: Kernel,'''
new='''    /// BF16 GEMV: W(bf16 bytes), X(f32), O; wave32 per row; push 12
    pub gemv_bf16: Kernel,
    /// F16 GEMV: W(f16 bytes, pair loads), X(f32), O; wave32 per row; push 12
    pub gemv_f16: Kernel,'''
assert old in s; s=s.replace(old,new,1)
old='''            gemv_bf16: vk.create_kernel(shaders::GEMV_BF16, Some(32), 3, 12)?,'''
new='''            gemv_bf16: vk.create_kernel(shaders::GEMV_BF16, Some(32), 3, 12)?,
            gemv_f16: vk.create_kernel(shaders::GEMV_F16, Some(32), 3, 12)?,'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)

p=r'crates/inferdna2-engine/src/lib.rs'
s=open(p,encoding='utf-8').read()
old='''        GgmlType::Q8_0 => &kernels.gemv_q8k0,
        GgmlType::BF16 => &kernels.gemv_bf16,
        t => {'''
new='''        GgmlType::Q8_0 => &kernels.gemv_q8k0,
        GgmlType::BF16 => &kernels.gemv_bf16,
        GgmlType::F16 => &kernels.gemv_f16,
        t => {'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)

p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
# gemv_kernel F16
s=s.replace('''    GgmlType::Q8_0 => Ok(&k.gemv_q8k0),
    GgmlType::BF16 => Ok(&k.gemv_bf16),''','''    GgmlType::Q8_0 => Ok(&k.gemv_q8k0),
    GgmlType::BF16 => Ok(&k.gemv_bf16),
    GgmlType::F16 => Ok(&k.gemv_f16),''',1)
# field
s=s.replace('''    mhc_gate: Buffer,
    mhc_mix: Buffer,''','''    mhc_gate: Buffer,
    /// F16 copies of the layer mHC down/up matrices (Q8_0 in the GGUF), built
    /// at open: the Q8_0 kernel is conversion-bound for these small-in_dim
    /// projections, while F16 GEMV runs at memory speed.
    mhc_f16_buf: Buffer,
    mhc_mix: Buffer,''',1)
# build f16 mats right after mhc_mats definition
old='''        let gdn_mats: Vec<Option<[MatRef; 3]>> = gdn_i
            .iter()
            .map(|o| o.map(|a| [mkm(a[0]), mkm(a[1]), mkm(a[2])]))
            .collect();'''
new='''        // F16 copies of the layer mHC down/up matrices (F16 GEMV is much
        // faster than the Q8_0 kernel for these shapes).
        let mut mhc_f16_bytes: Vec<u8> = Vec::new();
        let mut mhc_f16_mats: Vec<[MatRef; 4]> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let mut row = [MatRef {
                off: 0,
                ty: GgmlType::F16,
                in_dim: 0,
                out_dim: 0,
            }; 4];
            for k in 0..4 {
                let old = mhc_mats[l][k];
                let vals = load_tensor_f32(&g, &format!("blk.{l}.{}", [
                    "hc_attn_down_inject.weight",
                    "hc_attn_up.weight",
                    "hc_ffn_down_inject.weight",
                    "hc_ffn_up.weight",
                ][k]))?;
                if vals.len() != (old.in_dim as usize) * (old.out_dim as usize) {
                    return Err(format!(
                        "blk.{l} mhc[{k}]: {} values != {}x{}",
                        vals.len(), old.in_dim, old.out_dim
                    ));
                }
                while mhc_f16_bytes.len() % 256 != 0 {
                    mhc_f16_bytes.push(0);
                }
                let off = mhc_f16_bytes.len() as u64;
                for v in &vals {
                    mhc_f16_bytes.extend_from_slice(&inferdna2_gguf::f32_to_f16(*v).to_le_bytes());
                }
                row[k] = MatRef {
                    off: off as u32,
                    ty: GgmlType::F16,
                    in_dim: old.in_dim,
                    out_dim: old.out_dim,
                };
            }
            mhc_f16_mats.push(row);
        }
        let mhc_f16_buf = alloc_bytes(&vk, mhc_f16_bytes.len().max(256) as u64)?;
        upload_bytes(&vk, &mhc_f16_buf, &mhc_f16_bytes)?;
        drop(mhc_f16_bytes);
        let gdn_mats: Vec<Option<[MatRef; 3]>> = gdn_i
            .iter()
            .map(|o| o.map(|a| [mkm(a[0]), mkm(a[1]), mkm(a[2])]))
            .collect();'''
assert old in s; s=s.replace(old,new,1)
# mhc_down_set/up_set use F16 buffer + kernel
old='''        let mhc_down_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let mhc_up_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );'''
new='''        let mhc_down_set = mk_set(
            &vk,
            &kernels.gemv_f16,
            &[(&mhc_f16_buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let mhc_up_set = mk_set(
            &vk,
            &kernels.gemv_f16,
            &[(&mhc_f16_buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
# struct init
s=s.replace('''            mhc: mhc_mats,
            head_down,''','''            mhc: mhc_f16_mats,
            mhc_f16_buf,
            head_down,''',1)
# mhc_stage type check allow F16
old='''        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not Q8_0",
                    mat.ty.name()
                ));
            }
        }'''
new='''        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::F16 && mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not F16/Q8_0",
                    mat.ty.name()
                ));
            }
        }'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('f16 mhc patched')
