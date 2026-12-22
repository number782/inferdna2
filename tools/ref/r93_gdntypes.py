p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''            let out = mk_set(&vk, ko, &[(&dense_wb.buf, 0), (&gdn_gn, 0), (&gdn_blk_dev, 0)]);'''
new='''            if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
                eprintln!("[qwen4-gdn] l={l} qkv={} out={}", qkv_t.name(), out_t.name());
            }
            let out = mk_set(&vk, ko, &[(&dense_wb.buf, 0), (&gdn_gn, 0), (&gdn_blk_dev, 0)]);'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
