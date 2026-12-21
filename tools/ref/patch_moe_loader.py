p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
start=t.index('        let mut layers = Vec::with_capacity(cfg.n_layers as usize);')
end=t.index('        let tok_embd = mat_in(&g, &res_offs, "token_embd.weight")?;')
new='''        let supported_dense = |t: GgmlType| {
            matches!(
                t,
                GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q8_0
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                    | GgmlType::IQ4_XS
            )
        };
        let dummy_loc = ExpertLoc {
            ty: GgmlType::Q4_K,
            in_dim: 0,
            out_dim: 0,
            expert_bytes: 0,
            arena_idx: 0,
        };
        let mut layers = Vec::with_capacity(cfg.n_layers as usize);
        let mut router_bias: Vec<Vec<f32>> = Vec::with_capacity(cfg.n_layers as usize);
        for layer in 0..cfg.n_layers {
            let p = format!("blk.{layer}.");
            let is_moe = cfg.is_moe_layer(layer);
            let q_norm = if cfg.has_qk_norm {
                Some(norm_in(&g, &res_offs, &format!("{p}attn_q_norm.weight"))?)
            } else {
                None
            };
            let k_norm = if cfg.has_qk_norm {
                Some(norm_in(&g, &res_offs, &format!("{p}attn_k_norm.weight"))?)
            } else {
                None
            };
            let mut lw = MoeLayer {
                attn_norm: norm_in(&g, &res_offs, &format!("{p}attn_norm.weight"))?,
                q: mat_in(&g, &res_offs, &format!("{p}attn_q.weight"))?,
                k: mat_in(&g, &res_offs, &format!("{p}attn_k.weight"))?,
                v: mat_in(&g, &res_offs, &format!("{p}attn_v.weight"))?,
                o: mat_in(&g, &res_offs, &format!("{p}attn_output.weight"))?,
                q_norm,
                k_norm,
                ffn_norm: norm_in(&g, &res_offs, &format!("{p}ffn_norm.weight"))?,
                is_moe,
                router: RouterRef {
                    w_off_f32: 0,
                    in_dim: h,
                    out_dim: 0,
                },
                gate: dummy_loc,
                up: dummy_loc,
                down: dummy_loc,
                dense_gate: None,
                dense_up: None,
                dense_down: None,
                shexp: None,
            };
            for (nm, m) in [("attn_q", lw.q), ("attn_k", lw.k), ("attn_v", lw.v), ("attn_output", lw.o)] {
                if !supported_dense(m.ty) {
                    return Err(format!(
                        "layer {layer} {nm}: quant type {} unsupported (Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS)",
                        m.ty.name()
                    ));
                }
            }
            if lw.q.in_dim != h
                || lw.q.out_dim != qd
                || lw.k.in_dim != h
                || lw.k.out_dim != kvd
                || lw.v.in_dim != h
                || lw.v.out_dim != kvd
                || lw.o.in_dim != qd
                || lw.o.out_dim != h
            {
                return Err(format!("layer {layer}: attention matrix dims mismatch"));
            }
            let mut bias: Vec<f32> = Vec::new();
            if is_moe {
                let router_t = g
                    .tensor(&format!("{p}ffn_gate_inp.weight"))
                    .ok_or_else(|| format!("missing {p}ffn_gate_inp.weight"))?;
                if router_t.ty != GgmlType::F32 || router_t.dims.len() != 2 {
                    return Err(format!(
                        "{p}ffn_gate_inp.weight: expected F32 2-D, got {:?} {}",
                        router_t.dims,
                        router_t.ty.name()
                    ));
                }
                let router_off = *res_offs
                    .get(&format!("{p}ffn_gate_inp.weight"))
                    .ok_or("router not resident")?;
                lw.router = RouterRef {
                    w_off_f32: router_off / 4,
                    in_dim: router_t.dims[0] as u32,
                    out_dim: router_t.dims[1] as u32,
                };
                lw.gate = expert_loc(&g, &format!("{p}ffn_gate_exps.weight"), cfg.n_experts)?;
                lw.up = expert_loc(&g, &format!("{p}ffn_up_exps.weight"), cfg.n_experts)?;
                lw.down = expert_loc(&g, &format!("{p}ffn_down_exps.weight"), cfg.n_experts)?;
                if lw.gate.ty != lw.up.ty {
                    return Err(format!(
                        "layer {layer}: gate ({}) and up ({}) expert quant types differ; not supported",
                        lw.gate.ty.name(),
                        lw.up.ty.name()
                    ));
                }
                for (nm, loc) in [("gate", lw.gate), ("up", lw.up)] {
                    if !matches!(
                        loc.ty,
                        GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::IQ3_XXS | GgmlType::IQ3_S
                    ) {
                        return Err(format!(
                            "layer {layer} {nm}_exps: quant type {} unsupported by MoE kernels (Q4_K/Q6_K/IQ3_XXS/IQ3_S)",
                            loc.ty.name()
                        ));
                    }
                }
                if !matches!(
                    lw.down.ty,
                    GgmlType::Q4_K
                        | GgmlType::Q6_K
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
                ) {
                    return Err(format!(
                        "layer {layer} down_exps: quant type {} unsupported by MoE kernels (Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS)",
                        lw.down.ty.name()
                    ));
                }
                let gu_iq = matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S);
                let dn_iq = matches!(
                    lw.down.ty,
                    GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                );
                if gu_iq != dn_iq {
                    return Err(format!(
                        "layer {layer}: IQ experts must be gate/up IQ3_XXS/IQ3_S with down IQ3_XXS/IQ3_S/IQ4_XS (got {}/{}/{})",
                        lw.gate.ty.name(),
                        lw.up.ty.name(),
                        lw.down.ty.name()
                    ));
                }
                if lw.gate.in_dim != h || lw.up.in_dim != h || lw.gate.out_dim != ff || lw.up.out_dim != ff {
                    return Err(format!("layer {layer}: expert gate/up dims mismatch"));
                }
                if lw.down.in_dim != ff || lw.down.out_dim != h {
                    return Err(format!("layer {layer}: expert down dims mismatch"));
                }
                if cfg.n_ff_shexp > 0 {
                    let sf = cfg.n_ff_shexp;
                    let sg = mat_in(&g, &res_offs, &format!("{p}ffn_gate_shexp.weight"))?;
                    let su = mat_in(&g, &res_offs, &format!("{p}ffn_up_shexp.weight"))?;
                    let sd = mat_in(&g, &res_offs, &format!("{p}ffn_down_shexp.weight"))?;
                    for (nm, m) in [("gate_shexp", sg), ("up_shexp", su), ("down_shexp", sd)] {
                        if !supported_dense(m.ty) {
                            return Err(format!(
                                "layer {layer} {nm}: quant type {} unsupported",
                                m.ty.name()
                            ));
                        }
                    }
                    if sg.in_dim != h || su.in_dim != h || sg.out_dim != sf || su.out_dim != sf
                        || sd.in_dim != sf || sd.out_dim != h
                    {
                        return Err(format!("layer {layer}: shared expert dims mismatch"));
                    }
                    lw.shexp = Some(SharedExpert {
                        gate: sg,
                        up: su,
                        down: sd,
                        ff: sf,
                    });
                }
                if let Some(bt) = g.tensor(&format!("{p}exp_probs_b.bias")) {
                    if bt.ty != GgmlType::F32
                        || bt.dims.iter().product::<u64>() != cfg.n_experts as u64
                    {
                        return Err(format!(
                            "{p}exp_probs_b.bias: expected F32 with {} elements, got {:?} {}",
                            cfg.n_experts,
                            bt.dims,
                            bt.ty.name()
                        ));
                    }
                    let bytes = g
                        .tensor_bytes(&format!("{p}exp_probs_b.bias"))
                        .ok_or_else(|| format!("{p}exp_probs_b.bias: no data"))?;
                    if bytes.len() < cfg.n_experts as usize * 4 {
                        return Err(format!("{p}exp_probs_b.bias: short data"));
                    }
                    bias = (0..cfg.n_experts as usize)
                        .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                        .collect();
                }
            } else {
                let dg = mat_in(&g, &res_offs, &format!("{p}ffn_gate.weight"))?;
                let du = mat_in(&g, &res_offs, &format!("{p}ffn_up.weight"))?;
                let dd = mat_in(&g, &res_offs, &format!("{p}ffn_down.weight"))?;
                for (nm, m) in [("ffn_gate", dg), ("ffn_up", du), ("ffn_down", dd)] {
                    if !supported_dense(m.ty) {
                        return Err(format!(
                            "layer {layer} {nm}: quant type {} unsupported",
                            m.ty.name()
                        ));
                    }
                }
                if dg.in_dim != h || du.in_dim != h || dg.out_dim != cfg.ffn || du.out_dim != cfg.ffn
                    || dd.in_dim != cfg.ffn || dd.out_dim != h
                {
                    return Err(format!("layer {layer}: dense FFN dims mismatch"));
                }
                lw.dense_gate = Some(dg);
                lw.dense_up = Some(du);
                lw.dense_down = Some(dd);
            }
            layers.push(lw);
            router_bias.push(bias);
        }
'''
t=t[:start]+new+t[end:]
t=t.replace('''        let tok_embd = mat_in(&g, &res_offs, "token_embd.weight")?;
        let out_w = mat_in(&g, &res_offs, "output.weight")?;''','''        let tok_embd = mat_in(&g, &res_offs, "token_embd.weight")?;
        let out_w = if g.tensor("output.weight").is_some() {
            mat_in(&g, &res_offs, "output.weight")?
        } else {
            tok_embd
        };''')
# remove the old supported_dense closure block that follows (now duplicate)
old_sd='''        let supported_dense = |t: GgmlType| {
            matches!(
                t,
                GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q8_0
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
            )
        };
        if !supported_dense(tok_embd.ty) {'''
if old_sd in t:
    t=t.replace(old_sd,'''        if !supported_dense(tok_embd.ty) {''',1)
else:
    print('WARN old supported_dense block not matched')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('layer-loader-replaced')
