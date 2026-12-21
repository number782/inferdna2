p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
assert '        let mut ffn_down = vec![0f32; m * h];\n        let mut scores = vec![0f32; max_ctx];' in s
s=s.replace('        let mut ffn_down = vec![0f32; m * h];\n        let mut scores = vec![0f32; max_ctx];','        let mut ffn_down = vec![0f32; m * h];',1)
assert s.count('let trace = std::env::var_os("INF_MUSE_TRACE").is_some();')==1
s=s.replace('            let trace = std::env::var_os("INF_MUSE_TRACE").is_some();\n','',1)
anchor='        let prof = std::env::var_os("INF_MUSE_PROF").is_some();\n        let t_all = Instant::now();'
assert anchor in s
s=s.replace(anchor,'        let prof = std::env::var_os("INF_MUSE_PROF").is_some();\n        let trace = std::env::var_os("INF_MUSE_TRACE").is_some();\n        let t_all = Instant::now();',1)
s=s.replace('/// Batched prompt chunk: `1..=32` tokens through all 52 layers, one pass','/// Batched prompt chunk: `1..=128` tokens through all 52 layers, one pass',1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('cleaned')
