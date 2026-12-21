import re
ext=open(r'tools\ref\r51_iq_tables_utf8.rs',encoding='utf-8').read()
m=re.search(r'pub const KSIGNS_IQ2XS_GGML: \[u8; 128\] = \[(.*?)\];', ext, re.S)
gg=[int(x,0) for x in m.group(1).split(',')]
cur=open(r'crates\inf-gguf\src\iq_tables.rs',encoding='utf-8').read()
m2=re.search(r'pub const KSIGNS_IQ2XS: \[u8; 128\] = \[(.*?)\];', cur, re.S)
ours=[int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+', m2.group(1))]
print('ksigns sizes', len(gg), len(ours), 'equal:', gg==ours, 'ndiff', sum(1 for a,b in zip(gg,ours) if a!=b))
lines=[l for l in ext.splitlines() if not l.startswith('//') and not l.startswith('pub const KSIGNS_IQ2XS_GGML') and not l.startswith('pub const KMASK_IQ2XS')]
print('append lines:', len(lines), [l[:40] for l in lines])
pre = '' if 'KMASK_IQ2XS' in cur else 'pub const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];\n'
with open(r'crates\inf-gguf\src\iq_tables.rs','a',encoding='utf-8',newline='\n') as f:
    f.write('\n// ---- IQ2_XXS / IQ2_XS / IQ1_S(M) grids, extracted from ggml-common.h ----\n')
    f.write(pre+'\n'.join(lines)+'\n')
print('appended')
