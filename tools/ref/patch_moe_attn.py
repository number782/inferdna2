p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
# --- append_pre_attn rope block ---
old='''        // Fused per-head q/k RMSNorm + RoPE (one dispatch; previously 4 kernels).
        self.kernels.qk_norm_rope.dispatch(
            self.vk,
            cmd,
            self.set_qk_norm_rope,
            &push_u32s(&[
                pos,
                theta.to_bits(),
                eps.to_bits(),
                lw.q_norm.off_f32,
                lw.k_norm.off_f32,
                cfg.n_heads,
                cfg.n_kv_heads,
                hd,
                self.yarn.factor.to_bits(),
                self.yarn.low.to_bits(),
                self.yarn.high.to_bits(),
                self.yarn.attn_factor.to_bits(),
            ]),
            [cfg.n_heads + cfg.n_kv_heads, 1, 1],
        );
        barrier(self.vk, cmd);
'''
new='''        if cfg.rope_norm_style {
            // ERNIE-4.5: NORM-style (interleaved pair) RoPE, no q/k norms.
            for (set, nh) in [(self.set_rope_q, cfg.n_heads), (self.set_rope_k, cfg.n_kv_heads)] {
                self.kernels.rope_norm.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[
                        nh,
                        hd,
                        pos,
                        theta.to_bits(),
                        1u32,
                        self.yarn.factor.to_bits(),
                        self.yarn.low.to_bits(),
                        self.yarn.high.to_bits(),
                        self.yarn.attn_factor.to_bits(),
                    ]),
                    [nh, 1, 1],
                );
            }
        } else {
            // Fused per-head q/k RMSNorm + RoPE (one dispatch; previously 4 kernels).
            self.kernels.qk_norm_rope.dispatch(
                self.vk,
                cmd,
                self.set_qk_norm_rope,
                &push_u32s(&[
                    pos,
                    theta.to_bits(),
                    eps.to_bits(),
                    lw.q_norm.map(|n| n.off_f32).unwrap_or(0),
                    lw.k_norm.map(|n| n.off_f32).unwrap_or(0),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.yarn.factor.to_bits(),
                    self.yarn.low.to_bits(),
                    self.yarn.high.to_bits(),
                    self.yarn.attn_factor.to_bits(),
                ]),
                [cfg.n_heads + cfg.n_kv_heads, 1, 1],
            );
        }
        barrier(self.vk, cmd);
'''
assert old in t, 'pre_attn rope block not found'
t=t.replace(old,new,1)
# --- append_pre_attn router wrap ---
old='''        self.kernels.gemv_f32.dispatch(
            self.vk,
            cmd,
            self.set_router,
            &push_u32s(&[lw.router.w_off_f32, lw.router.in_dim, lw.router.out_dim]),
            [lw.router.out_dim, 1, 1],
        );
        barrier(self.vk, cmd);
        if self.poll_on {'''
new='''        if lw.is_moe {
        self.kernels.gemv_f32.dispatch(
            self.vk,
            cmd,
            self.set_router,
            &push_u32s(&[lw.router.w_off_f32, lw.router.in_dim, lw.router.out_dim]),
            [lw.router.out_dim, 1, 1],
        );
        barrier(self.vk, cmd);
        if self.poll_on {'''
assert old in t, 'pre_attn router start not found'
t=t.replace(old,new,1)
old='''            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits,
                &self.router_host,
                cfg.n_experts as u64 * 4,
            );
        }
        self.prof_split(cmd, 5, prof_attn);
        Ok(())
    }

    fn append_ffn('''
new='''            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits,
                &self.router_host,
                cfg.n_experts as u64 * 4,
            );
        }
        }
        self.prof_split(cmd, 5, prof_attn);
        Ok(())
    }

    fn append_ffn('''
assert old in t, 'pre_attn router end not found'
t=t.replace(old,new,1)
# --- append_group_pre_attn rope block ---
start=t.index('        self.kernels.qk_norm_rope.dispatch(\n            self.vk,\n            cmd,\n            self.set_qk_norm_rope_batch,')
end=t.index('        barrier(self.vk, cmd);\n        let kvs = match self.kv {',start)
new='''        if cfg.rope_norm_style {
            for (set, nh) in [(self.set_rope_qb, cfg.n_heads), (self.set_rope_kb, cfg.n_kv_heads)] {
                self.kernels.rope_norm.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[
                        nh,
                        hd,
                        base_pos,
                        theta.to_bits(),
                        m,
                        self.yarn.factor.to_bits(),
                        self.yarn.low.to_bits(),
                        self.yarn.high.to_bits(),
                        self.yarn.attn_factor.to_bits(),
                    ]),
                    [m * nh, 1, 1],
                );
            }
        } else {
            self.kernels.qk_norm_rope.dispatch(
                self.vk,
                cmd,
                self.set_qk_norm_rope_batch,
                &push_u32s(&[
                    base_pos,
                    theta.to_bits(),
                    eps.to_bits(),
                    lw.q_norm.map(|n| n.off_f32).unwrap_or(0),
                    lw.k_norm.map(|n| n.off_f32).unwrap_or(0),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.yarn.factor.to_bits(),
                    self.yarn.low.to_bits(),
                    self.yarn.high.to_bits(),
                    self.yarn.attn_factor.to_bits(),
                ]),
                [cfg.n_heads + cfg.n_kv_heads, m, 1],
            );
        }
'''
t=t[:start]+new+t[end:]
# --- append_group_pre_attn router wrap ---
old='''        self.kernels.gemm_f32.dispatch(
            self.vk,
            cmd,
            self.set_router_batch,
            &push_u32s(&[
                lw.router.w_off_f32,
                lw.router.in_dim,
                lw.router.out_dim,
                m,
            ]),
            [lw.router.out_dim.div_ceil(16), m.div_ceil(16), 1],
        );
        barrier(self.vk, cmd);
        copy_to_host(
            self.vk,
            cmd,
            &self.router_logits_batch,
            &self.router_host_batch,
            m as u64 * cfg.n_experts as u64 * 4,
        );
        self.prof_split(cmd, 4, prof_attn);'''
new='''        if lw.is_moe {
            self.kernels.gemm_f32.dispatch(
                self.vk,
                cmd,
                self.set_router_batch,
                &push_u32s(&[
                    lw.router.w_off_f32,
                    lw.router.in_dim,
                    lw.router.out_dim,
                    m,
                ]),
                [lw.router.out_dim.div_ceil(16), m.div_ceil(16), 1],
            );
            barrier(self.vk, cmd);
            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits_batch,
                &self.router_host_batch,
                m as u64 * cfg.n_experts as u64 * 4,
            );
        }
        self.prof_split(cmd, 4, prof_attn);'''
assert old in t, 'group_pre_attn router block not found'
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('rope/router patches done')
