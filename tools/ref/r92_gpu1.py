p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()

# --- fields
old='''    hc_norm_gpu: Buffer,
    comb_blk: Buffer,
    mhc_combine_set: vk::DescriptorSet,
    /// QSA wo fusion: attn (host) -> wo GEMV (dense @ wo_in -> wo_out dev)'''
new='''    hc_norm_gpu: Buffer,
    /// Device-local attention blocks / MoE output and their combine sources:
    /// GDN `ssm_out` writes `gdn_blk_dev`; QSA `wo` writes `wo_out`; MoE
    /// reduction writes `moe_out_dev`. No per-layer block D2H/U.
    gdn_blk_dev: Buffer,
    moe_out_dev: Buffer,
    mhc_combine_moe_set: vk::DescriptorSet,
    mhc_combine_gdn_set: vk::DescriptorSet,
    /// QSA wo fusion: attn (host) -> wo GEMV (dense @ wo_in -> wo_out dev)'''
assert old in s; s=s.replace(old,new,1)
old='''    router_out: Buffer,
    mhc_router_set: vk::DescriptorSet,
    router_n: usize,'''
new='''    router_out: Buffer,
    mhc_router_set: vk::DescriptorSet,
    mhc_router_dev_set: vk::DescriptorSet,
    router_n: usize,
    /// Shared-expert gate vectors for all layers (f32, device) and the MoE
    /// reduce dispatch set: O(down slots), X(mixed dev), GV, OUT(moe_out_dev).
    shexp_gate_gpu: Buffer,
    moe_reduce_set: vk::DescriptorSet,
    moe_silu_set: vk::DescriptorSet,
    /// Gate/up GEMV sets reading X from `mhc_mix_dev` (ffn mixed, device),
    /// keyed (WKind, kernel id, O slot).
    moe_gate_sets: std::cell::RefCell<std::collections::HashMap<(u8, u8, u16), vk::DescriptorSet>>,'''
assert old in s; s=s.replace(old,new,1)

# --- mhc block: comb_blk/mhc_combine_set -> device block buffers + sets
old='''        let comb_blk = alloc_f32(&vk, hidden as u64, true)?;
        let mhc_combine_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&comb_blk, 0), (&mhc_inj, 0)],
        );'''
new='''        let gdn_blk_dev = alloc_f32(&vk, hidden as u64, false)?;
        let moe_out_dev = alloc_f32(&vk, hidden as u64, false)?;
        let mhc_combine_moe_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&moe_out_dev, 0), (&mhc_inj, 0)],
        );
        let mhc_combine_gdn_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&gdn_blk_dev, 0), (&mhc_inj, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
old='''        let mhc_combine_wo_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&wo_out, 0), (&mhc_inj, 0)],
        );
        let mhc_lo_set = mk_set('''
new='''        let mhc_combine_wo_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&wo_out, 0), (&mhc_inj, 0)],
        );
        let moe_silu_set = mk_set(
            &vk,
            &kernels.silu_mul_multi,
            &[(&o_buf, 0), (&x_buf, 0)],
        );
        let mhc_lo_set = mk_set('''
assert old in s; s=s.replace(old,new,1)

# --- router dev set + shexp gates + reduce set
old='''        let mhc_router_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix, 0), (&router_out, 0)],
        );

        // ---- GDN GPU pipeline setup (per-layer f32 aux + device state).'''
new='''        let mhc_router_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix, 0), (&router_out, 0)],
        );
        let mhc_router_dev_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix_dev, 0), (&router_out, 0)],
        );
        // Shared-expert gate vectors (f32, device) for the GPU MoE reduction.
        let mut sgbytes: Vec<u8> = Vec::with_capacity(n_layer * hidden * 4);
        for l in 0..n_layer {
            let gv = load_tensor_f32(&g, &format!("blk.{l}.ffn_gate_inp_shexp.weight"))?;
            if gv.len() != hidden {
                return Err(format!(
                    "blk.{l}.ffn_gate_inp_shexp.weight: len {} != hidden {hidden}",
                    gv.len()
                ));
            }
            for v in &gv {
                sgbytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let shexp_gate_gpu = alloc_bytes(&vk, sgbytes.len().max(256) as u64)?;
        upload_bytes(&vk, &shexp_gate_gpu, &sgbytes)?;
        drop(sgbytes);
        let moe_reduce_set = mk_set(
            &vk,
            &kernels.moe_reduce_mix,
            &[
                (&o_buf, 0),
                (&mhc_mix_dev, 0),
                (&shexp_gate_gpu, 0),
                (&moe_out_dev, 0),
            ],
        );

        // ---- GDN GPU pipeline setup (per-layer f32 aux + device state).'''
assert old in s; s=s.replace(old,new,1)

# --- GDN out set binds gdn_blk_dev
old='''            let out = mk_set(&vk, ko, &[(&dense_wb.buf, 0), (&gdn_gn, 0), (&gdn_out, 0)]);'''
new='''            let out = mk_set(&vk, ko, &[(&dense_wb.buf, 0), (&gdn_gn, 0), (&gdn_blk_dev, 0)]);'''
assert old in s; s=s.replace(old,new,1)

# --- struct init
old='''            hc_norm_gpu,
            comb_blk,
            mhc_combine_set,
            wo_in,'''
new='''            hc_norm_gpu,
            gdn_blk_dev,
            moe_out_dev,
            mhc_combine_moe_set,
            mhc_combine_gdn_set,
            wo_in,'''
assert old in s; s=s.replace(old,new,1)
old='''            router_out,
            mhc_router_set,
            router_n: n_experts,'''
new='''            router_out,
            mhc_router_set,
            mhc_router_dev_set,
            router_n: n_experts,
            shexp_gate_gpu,
            moe_reduce_set,
            moe_silu_set,
            moe_gate_sets: std::cell::RefCell::new(std::collections::HashMap::new()),'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('gpu plumbing fields/open patched')

