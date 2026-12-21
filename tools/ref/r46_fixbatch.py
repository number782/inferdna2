p=r'crates\inferdna2-engine\src\qwen35.rs'
t=open(p,encoding='utf-8').read()
old='''        let f = |n: usize| alloc_f32(vk, (m * n) as u64, false);
        let bx = f(hidden);
        let bxn = f(hidden);
        let bproj = f(hidden);
        let bdown = f(hidden);
        let bqg = f(n_head * hd * 2);
        let bkraw = f(n_kv * hd);
        let bvraw = f(n_kv * hd);
        let bqn = f(n_head * hd);
        let bgate = f(n_head * hd);
        let battn = f(n_head * hd);
        let bqkv = f(conv_ch);
        let bz = f(value_dim);
        let balpha = f(p.ssm_rank);
        let bbeta = f(p.ssm_rank);
        let bconv = f(conv_ch);
        let bdelta = f(value_dim);
        let bgn = f(value_dim);
        let bffn_gate = f(ffn);
        let bffn_up = f(ffn);
        let bgu = f(ffn);'''
new='''        let f = |n: usize| -> Result<Buffer, String> { alloc_f32(vk, (m * n) as u64, false) };
        let bx = f(hidden)?;
        let bxn = f(hidden)?;
        let bproj = f(hidden)?;
        let bdown = f(hidden)?;
        let bqg = f(n_head * hd * 2)?;
        let bkraw = f(n_kv * hd)?;
        let bvraw = f(n_kv * hd)?;
        let bqn = f(n_head * hd)?;
        let bgate = f(n_head * hd)?;
        let battn = f(n_head * hd)?;
        let bqkv = f(conv_ch)?;
        let bz = f(value_dim)?;
        let balpha = f(p.ssm_rank)?;
        let bbeta = f(p.ssm_rank)?;
        let bconv = f(conv_ch)?;
        let bdelta = f(value_dim)?;
        let bgn = f(value_dim)?;
        let bffn_gate = f(ffn)?;
        let bffn_up = f(ffn)?;
        let bgu = f(ffn)?;'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('fixed')
