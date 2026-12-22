p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let scratch_cap = align_up(max_stride * 8, ALIGN);'''
new='''        if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
            for l in 0..n_layer {
                eprintln!(
                    "[qwen4-exp] l={} gate={} up={} down={} gate_b={} ag={}",
                    l,
                    exp[l].gate_ty.name(),
                    exp[l].up_ty.name(),
                    exp[l].down_ty.name(),
                    exp[l].gate_b,
                    exp[l].ag
                );
            }
        }
        let scratch_cap = align_up(max_stride * 8, ALIGN);'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
