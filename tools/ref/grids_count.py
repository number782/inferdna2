import re
s=open(r'tools\ref\ggml-common.h',encoding='utf8').read()
for name in ['ksigns_iq2xs','iq3xxs_grid','iq3s_grid','iq2s_grid']:
    m=re.search(r'GGML_TABLE_BEGIN\([^,]+,\s*'+name+r',\s*(\d+)\)(.*?)GGML_TABLE_END',s,re.S)
    vals=re.findall(r'0x[0-9a-fA-F]+|\b\d+\b',m.group(2))
    print(name, 'decl', m.group(1), 'vals', len(vals))
