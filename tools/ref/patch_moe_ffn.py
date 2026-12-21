p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
# 1) add topk_softmax_bias after topk_softmax
anchor='''fn topk_softmax(logits: &[f32], k: usize) -> Result<(Vec<u32>, Vec<f32>), String> {'''
idx=t.index(anchor)
end=t.index('\n}\n', idx)+3
bias_fn='''

/// ERNIE-4.5 MoE routing: softmax over all experts, add `exp_probs_b.bias` to
/// the probabilities for top-k *selection* only, then normalize the unbiased
/// top-k probabilities (norm_topk_prob=true; llama.cpp router_bias_on_logits
/// false path in build_moe_ffn).
fn topk_softmax_bias(
    logits: &[f32],
    bias: &[f32],
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>), String> {
    if k == 0 || k > logits.len() || bias.len() != logits.len() {
        return Err(format!(
            "topk_softmax_bias: bad k={k} / bias len {} for {} logits",
            bias.len(),
            logits.len()
        ));
    }
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v > max {
            max = v;
        }
    }
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return Err("topk_softmax_bias: bad softmax sum".into());
    }
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
    let mut sel: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as u32, p + bias[i]))
        .collect();
    sel.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let top = &sel[..k];
    let mut ws: Vec<f32> = top.iter().map(|&(i, _)| probs[i as usize]).collect();
    let wsum: f32 = ws.iter().sum();
    if !(wsum > 0.0) || !wsum.is_finite() {
        return Err("topk_softmax_bias: zero top-k probability mass".into());
    }
    for w in &mut ws {
        *w /= wsum;
    }
    Ok((top.iter().map(|&(i, _)| i).collect(), ws))
}
'''
t=t[:end]+bias_fn+t[end:]
# 2) route method after read_router
old='''    fn read_router(&self) -> Vec<f32> {'''
idx=t.index(old)
# find end of read_router fn: next "\n    }\n" after idx
end=t.index('\n    }\n', idx)+len('\n    }\n')
route_fn='''
    /// Top-k routing for one layer/token; applies the per-layer selection bias
    /// when present (ERNIE-4.5 `exp_probs_b.bias`).
    fn route(&self, layer: u32, logits: &[f32]) -> Result<(Vec<u32>, Vec<f32>), String> {
        let k = self.cfg.n_experts_used as usize;
        let bias = &self.router_bias[layer as usize];
        if bias.is_empty() {
            topk_softmax(logits, k)
        } else {
            topk_softmax_bias(logits, bias, k)
        }
    }
'''
t=t[:end]+route_fn+t[end:]
# 3) append_ffn gu/dn matches and pushes
t=t.replace('''            GgmlType::IQ3_XXS => &self.kernels.moe_gate_up_iq,
            t => return Err(format!("moe gate type {} unsupported", t.name())),''','''            GgmlType::IQ3_XXS | GgmlType::IQ3_S => &self.kernels.moe_gate_up_iq,
            t => return Err(format!("moe gate type {} unsupported", t.name())),''')
t=t.replace('''            GgmlType::IQ3_XXS | GgmlType::IQ3_S => &self.kernels.moe_down_iq,
            t => return Err(format!("moe down type {} unsupported", t.name())),''','''            GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS => &self.kernels.moe_down_iq,
            t => return Err(format!("moe down type {} unsupported", t.name())),''')
t=t.replace('''        let mut pgu: Vec<u32> = Vec::with_capacity(18);
        pgu.extend_from_slice(&goff);
        pgu.extend_from_slice(&uoff);
        pgu.push(h);
        pgu.push(ff);
        if lw.gate.ty == GgmlType::IQ3_XXS {
            pgu.push(slot_tab);
        }''','''        let mut pgu: Vec<u32> = Vec::with_capacity(20);
        pgu.extend_from_slice(&goff);
        pgu.extend_from_slice(&uoff);
        pgu.push(h);
        pgu.push(ff);
        if matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
            pgu.push(slot_tab);
            pgu.push(if lw.gate.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 });
        }''')
t=t.replace('''        let mut pdn: Vec<u32> = Vec::with_capacity(18);
        pdn.extend_from_slice(&doff);
        pdn.extend_from_slice(&scales);
        pdn.push(ff);
        pdn.push(h);
        if matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
            pdn.push(slot_tab);
            pdn.push(if lw.down.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 });
        }''','''        let mut pdn: Vec<u32> = Vec::with_capacity(20);
        pdn.extend_from_slice(&doff);
        pdn.extend_from_slice(&scales);
        pdn.push(ff);
        pdn.push(h);
        if matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS) {
            pdn.push(slot_tab);
            pdn.push(match lw.down.ty {
                GgmlType::IQ3_XXS => 2u32,
                GgmlType::IQ3_S => 3u32,
                _ => 4u32,
            });
        }''')
# 4) append shexp in append_ffn after moe_reduce_residual barrier
old='''        self.kernels.moe_reduce_residual.dispatch(
            self.vk,
            cmd,
            self.set_moe_reduce,
            &push_u32s(&[n_use as u32, h]),
            [h.div_ceil(64), 1, 1],
        );
        barrier(self.vk, cmd);
        Ok(())
    }

    fn append_head('''
new='''        self.kernels.moe_reduce_residual.dispatch(
            self.vk,
            cmd,
            self.set_moe_reduce,
            &push_u32s(&[n_use as u32, h]),
            [h.div_ceil(64), 1, 1],
        );
        barrier(self.vk, cmd);
        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if let Some(sh) = lw.shexp {
            self.append_ffn_gemv(cmd, sh.gate, sh.up, sh.down, sh.ff)?;
        }
        Ok(())
    }

    /// Decode-path dense FFN (dense layer or shared expert): xn -> gate/up ->
    /// silu -> down -> x += out (uses ffn_scratch + moe_part).
    fn append_ffn_gemv(
        &self,
        cmd: vk::CommandBuffer,
        gate: MatRef,
        up: MatRef,
        down: MatRef,
        ff: u32,
    ) -> Result<(), String> {
        let h = self.cfg.hidden;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_ffn_gate, &gate, self.res_tab_word)?;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_ffn_up, &up, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_ffn_silu, ff);
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_ffn_down, &down, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_part, h);
        barrier(self.vk, cmd);
        Ok(())
    }

    /// Grouped-prefill dense/shared-expert FFN: xn_batch -> gate/up batches ->
    /// silu -> down (into proj_batch) -> x_batch += proj_batch.
    fn append_ffn_gemm_batch(
        &self,
        cmd: vk::CommandBuffer,
        gate: MatRef,
        up: MatRef,
        down: MatRef,
        ff: u32,
        m: u32,
    ) -> Result<(), String> {
        let h = self.cfg.hidden;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_ffn_gate_b, &gate, m, self.res_tab_word)?;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_ffn_up_b, &up, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_ffn_silu_b, m * ff);
        barrier(self.vk, cmd);
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_ffn_down_b, &down, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, m * h);
        barrier(self.vk, cmd);
        Ok(())
    }

    fn append_head('''
assert old in t, 'append_ffn tail not found'
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('routing/ffn patches done')
