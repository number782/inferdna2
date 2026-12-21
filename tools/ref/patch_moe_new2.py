p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('''        let partial = alloc_f32(
            vk,
            MAX_SPLITS as u64 * cfg.n_heads as u64 * (hd as u64 + 2),
            false,
        )?;
''','''        let partial = alloc_f32(
            vk,
            MAX_SPLITS as u64 * cfg.n_heads as u64 * (hd as u64 + 2),
            false,
        )?;
        // Round 23: decode dense-layer / shared-expert FFN scratch (gate at 0,
        // up at max_ff; down output goes to moe_part).
        let max_ff = cfg.ffn.max(cfg.n_ff_shexp).max(1);
        let ffn_scratch = alloc_f32(vk, 2 * max_ff as u64, false)?;
''')
t=t.replace('''        let m_cap = chunk.max(1) as u64;
        let ne = cfg.n_experts as u64;
        let x_batch = alloc_f32(vk, m_cap * h as u64, false)?;''','''        let m_cap = chunk.max(1) as u64;
        let ne = cfg.n_experts as u64;
        let ffn_g_batch = alloc_f32(vk, m_cap * max_ff as u64, false)?;
        let ffn_u_batch = alloc_f32(vk, m_cap * max_ff as u64, false)?;
        let x_batch = alloc_f32(vk, m_cap * h as u64, false)?;''')
t=t.replace('''        let set_silu_batch =
            mk_set(vk, &kernels.silu_mul, &[(&g_batch, 0), (&u_batch, 0), (&g_batch, 0)]);
''','''        let set_silu_batch =
            mk_set(vk, &kernels.silu_mul, &[(&g_batch, 0), (&u_batch, 0), (&g_batch, 0)]);
        // Round 23: ERNIE-4.5 NORM RoPE sets + dense/shared-expert FFN sets.
        let set_rope_q = mk_set(vk, &kernels.rope_norm, &[(&q_buf, 0)]);
        let set_rope_k = mk_set(vk, &kernels.rope_norm, &[(&k_buf, 0)]);
        let set_rope_qb = mk_set(vk, &kernels.rope_norm, &[(&q_batch, 0)]);
        let set_rope_kb = mk_set(vk, &kernels.rope_norm, &[(&k_batch, 0)]);
        let up_off = max_ff as u64 * 4;
        let set_ffn_gate =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&ffn_scratch, 0)]);
        let set_ffn_up =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&ffn_scratch, up_off)]);
        let set_ffn_down =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&ffn_scratch, 0), (&moe_part, 0)]);
        let set_ffn_silu = mk_set(
            vk,
            &kernels.silu_mul,
            &[(&ffn_scratch, 0), (&ffn_scratch, up_off), (&ffn_scratch, 0)],
        );
        let set_add_part = mk_set(vk, &kernels.add, &[(&x, 0), (&moe_part, 0)]);
        let set_ffn_gate_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&ffn_g_batch, 0)]);
        let set_ffn_up_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&ffn_u_batch, 0)]);
        let set_ffn_down_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&ffn_g_batch, 0), (&proj_batch, 0)]);
        let set_ffn_silu_b = mk_set(
            vk,
            &kernels.silu_mul,
            &[(&ffn_g_batch, 0), (&ffn_u_batch, 0), (&ffn_g_batch, 0)],
        );
''')
t=t.replace('''        let attn_gqa = std::env::var("INF_MOE_ATTN_GQA")
            .map(|v| v != "0")
            .unwrap_or(true);''','''        let attn_gqa = std::env::var("INF_MOE_ATTN_GQA")
            .map(|v| v != "0")
            .unwrap_or(true)
            && cfg.n_heads / cfg.n_kv_heads == 8;''')
t=t.replace('''            set_ffn_gate,
            set_ffn_up,
            set_ffn_down,
            layers,
            tok_embd,
            out_norm,
            out_w,
            res_tab_word,
''','''            set_ffn_gate,
            set_ffn_up,
            set_ffn_down,
            set_rope_q,
            set_rope_k,
            set_rope_qb,
            set_rope_kb,
            set_ffn_silu,
            set_add_part,
            set_ffn_gate_b,
            set_ffn_up_b,
            set_ffn_down_b,
            set_ffn_silu_b,
            layers,
            router_bias,
            tok_embd,
            out_norm,
            out_w,
            res_tab_word,
            max_ff,
            ffn_scratch,
            ffn_g_batch,
            ffn_u_batch,
''')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('patch new2 done')
