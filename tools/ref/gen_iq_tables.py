import re
s=open(r'tools\ref\ggml-common.h',encoding='utf8').read()
def get(name):
    m=re.search(r'GGML_TABLE_BEGIN\([^,]+,\s*'+name+r',\s*(\d+)\)(.*?)GGML_TABLE_END',s,re.S)
    n=int(m.group(1))
    vals=re.findall(r'0x[0-9a-fA-F]+|\b\d+\b',m.group(2))
    assert len(vals)==n,(name,n,len(vals))
    return [int(v,0) for v in vals]
ks=get('ksigns_iq2xs'); g3x=get('iq3xxs_grid'); g3s=get('iq3s_grid'); g2s=get('iq2s_grid')
out=[]
out.append('//! IQ2_S / IQ3_S / IQ3_XXS lookup tables, generated verbatim from llama.cpp\n')
out.append('//! `ggml/src/ggml-common.h` (master; same data as build b13413).\n')
out.append('//! ksigns_iq2xs[128] (u8), iq3xxs_grid[256] (u32), iq3s_grid[512] (u32),\n')
out.append('//! iq2s_grid[1024] (u64, 8 bytes per entry, little-endian).\n\n')
def arr(name,ty,vals):
    o=['pub const %s: [%s; %d] = [\n'%(name,ty,len(vals))]
    per = 12 if ty=='u8' else (8 if ty=='u32' else 4)
    for i in range(0,len(vals),per):
        o.append('    '+', '.join('0x%x'%v for v in vals[i:i+per])+',\n')
    o.append('];\n\n')
    return o
out+=arr('KSIGNS_IQ2XS','u8',ks)
out+=arr('IQ3XXS_GRID','u32',g3x)
out+=arr('IQ3S_GRID','u32',g3s)
out+=arr('IQ2S_GRID','u64',g2s)
out.append('''/// Table words appended to the weights buffer (after the GGUF tensor data):
/// words 0..31 = ksigns_iq2xs bytes, 32..287 = iq3xxs_grid, 288..799 = iq3s_grid,
/// 800..2847 = iq2s_grid as little-endian u64 pairs (low word, high word).
pub const TABLE_WORDS: usize = 2848;

pub fn table_words() -> Vec<u32> {
    let mut v = Vec::with_capacity(TABLE_WORDS);
    for ch in KSIGNS_IQ2XS.chunks_exact(4) {
        v.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    v.extend_from_slice(&IQ3XXS_GRID);
    v.extend_from_slice(&IQ3S_GRID);
    for &g in IQ2S_GRID.iter() {
        v.push(g as u32);
        v.push((g >> 32) as u32);
    }
    debug_assert_eq!(v.len(), TABLE_WORDS);
    v
}
''')
open(r'crates\inf-gguf\src\iq_tables.rs','w',encoding='utf8',newline='\n').write(''.join(out))
print('wrote iq_tables.rs', sum(len(x) for x in out), 'bytes')
