p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let head_down = mkm(hdi);
        let head_up = mkm(hui);'''
new='''        let head_down = mkm(hdi);
        let head_up = mkm(hui);
        if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
            for l in 0..n_layer {
                if let Some(q) = qsa_mats[l] {
                    eprintln!(
                        "[qwen4-qsa] l={l} idx_q={} idx_k={} wq={} wk={} wv={} wo={}",
                        q[0].ty.name(),
                        q[1].ty.name(),
                        q[2].ty.name(),
                        q[3].ty.name(),
                        q[4].ty.name(),
                        q[5].ty.name()
                    );
                }
            }
        }'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
