p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
# remove field
old='''    mhc_gate: Buffer,
    /// F16 copies of the layer mHC down/up matrices (Q8_0 in the GGUF), built
    /// at open: the Q8_0 kernel is conversion-bound for these small-in_dim
    /// projections, while F16 GEMV runs at memory speed.
    mhc_f16_buf: Buffer,
    mhc_mix: Buffer,'''
new='''    mhc_gate: Buffer,
    mhc_mix: Buffer,'''
assert old in s; s=s.replace(old,new,1)
# remove f16 build block
a=s.index("        // F16 copies of the layer mHC down/up matrices (F16 GEMV is much")
b=s.index("        let gdn_mats: Vec<Option<[MatRef; 3]>> = gdn_i")
s=s[:a]+s[b:]
# sets back
old='''        let mhc_down_set = mk_set(
            &vk,
            &kernels.gemv_f16,
            &[(&mhc_f16_buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let mhc_up_set = mk_set(
            &vk,
            &kernels.gemv_f16,
            &[(&mhc_f16_buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );'''
new='''        let mhc_down_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let mhc_up_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
s=s.replace('''            mhc: mhc_f16_mats,
            mhc_f16_buf,
            head_down,''','''            mhc: mhc_mats,
            head_down,''',1)
old='''        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::F16 && mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not F16/Q8_0",
                    mat.ty.name()
                ));
            }
        }'''
new='''        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not Q8_0",
                    mat.ty.name()
                ));
            }
        }'''
assert old in s; s=s.replace(old,new,1)
s=s.replace('''    GgmlType::Q8_0 => Ok(&k.gemv_q8k0),
    GgmlType::BF16 => Ok(&k.gemv_bf16),
    GgmlType::F16 => Ok(&k.gemv_f16),''','''    GgmlType::Q8_0 => Ok(&k.gemv_q8k0),
    GgmlType::BF16 => Ok(&k.gemv_bf16),''',1)
open(p,'w',encoding='utf-8',newline='').write(s)

p=r'crates/inferdna2-engine/src/lib.rs'
s=open(p,encoding='utf-8').read()
s=s.replace('''        GgmlType::BF16 => &kernels.gemv_bf16,
        GgmlType::F16 => &kernels.gemv_f16,
        t => {''','''        GgmlType::BF16 => &kernels.gemv_bf16,
        t => {''',1)
open(p,'w',encoding='utf-8',newline='').write(s)

p=r'crates/inferdna2-kernels/src/lib.rs'
s=open(p,encoding='utf-8').read()
s=s.replace('''    /// F16 GEMV: W(f16 bytes, pair loads), X(f32), O; wave32 per row; push 12
    pub gemv_f16: Kernel,
''','',1)
s=s.replace('''            gemv_bf16: vk.create_kernel(shaders::GEMV_BF16, Some(32), 3, 12)?,
            gemv_f16: vk.create_kernel(shaders::GEMV_F16, Some(32), 3, 12)?,''','''            gemv_bf16: vk.create_kernel(shaders::GEMV_BF16, Some(32), 3, 12)?,''',1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('f16 reverted')
