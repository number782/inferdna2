p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
old='''        let sl = &row[p + 4..p + 8];
        let qs = &row[p + 8..p + 136];
        for sub in 0..8usize {
            let slb = sl[sub >> 1] as u32;
            let ls = ((slb >> (4 * (sub & 1))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);'''
new='''        let slw = u32::from_le_bytes([row[p + 4], row[p + 5], row[p + 6], row[p + 7]]);
        let qs = &row[p + 8..p + 136];
        for sub in 0..8usize {
            // Match the GPU decode down kernel (moe_down_accum_iq.comp): it reads
            // scales_l as one word and shifts by 4*(sub&1) (not the gemv_iq
            // per-byte sub>>1 indexing). ERNIE greedy parity with the existing GPU
            // path requires the same mapping.
            let ls = ((slw >> (4 * (sub & 1))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('iq4xs scale formula toggled to down-kernel variant')
