p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        // Gate/up for the 8 routed experts + shared expert (X = mhc_mix_dev).
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            for (off, ty, os) in [
                (base, e.gate_ty, 2 * k),
                (base + e.ag, e.up_ty, 2 * k + 1),
            ] {
                let mat = MatRef {
                    off: off as u32,
                    ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                };
                self.moe_gate_dispatch(WKind::Cache, &mat, os)?;
            }
        }
        self.moe_gate_dispatch(WKind::Shared, &sg, 16)?;
        self.moe_gate_dispatch(WKind::Shared, &su, 17)?;'''
new='''        // Gate/up for the 8 routed experts: gate and up are the same quant
        // type and contiguous in the cache slot (gate_b == ag), so one
        // [2*ff, hidden] GEMV per expert writes [gate|up] into O slot k.
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            if e.gate_ty != e.up_ty || e.ag != e.gate_b {
                return Err(format!(
                    "moe layer {l}: expert gate/up not contiguous/same type ({} vs {}, {} vs {})",
                    e.gate_ty.name(),
                    e.up_ty.name(),
                    e.gate_b,
                    e.ag
                ));
            }
            let mat = MatRef {
                off: base as u32,
                ty: e.gate_ty,
                in_dim: hidden as u32,
                out_dim: (2 * ff) as u32,
            };
            self.moe_gate_dispatch(WKind::Cache, &mat, k)?;
        }
        // Shared expert gate/up stay separate (O slots 16/17).
        self.moe_gate_dispatch(WKind::Shared, &sg, 16)?;
        self.moe_gate_dispatch(WKind::Shared, &su, 17)?;'''
assert old in s; s=s.replace(old,new,1)
s=s.replace('''        self.calls.set(self.calls.get() + 29);
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {''','''        self.calls.set(self.calls.get() + 21);
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {''',1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('gate+up combined patched')
