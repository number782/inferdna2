import re,collections
rows=[]
for line in open(r'tools/ref/r42_q4_tensors.txt',encoding='utf-16',errors='replace'):
    m=re.match(r'^\s*\[\s*(\d+)\]\s+(\S+)\s+\[([^\]]*)\]\s+(\S+)\s+(\d+) B',line)
    if m: rows.append((m.group(2),m.group(3),m.group(4)))
layers=collections.defaultdict(dict)
for n,d,t in rows:
    m=re.match(r'blk\.(\d+)\.(.+)',n)
    if m: layers[int(m.group(1))][m.group(2)]=(d,t)
for l in range(41):
    L=layers[l]
    if not L: continue
    if l<4 or l in (10,11,40):
        ks=[k for k in L if k in ('attn_qkv_gate.weight','attn_q.weight','attn_k.weight','attn_v.weight','attn_output.weight','indexer.q_proj.weight','ssm_out.weight','ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight')]
        print(l, [(k,L[k][1]) for k in sorted(ks)])
print('--- gate/up formats by layer ---')
for role in ('ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight','attn_qkv_gate.weight','attn_q.weight','attn_output.weight','ssm_out.weight'):
    fm={}
    for l in range(40):
        if role in layers[l]: fm.setdefault(layers[l][role][1],[]).append(l)
    print(role,{k:(min(v),max(v),len(v)) for k,v in fm.items()})
# full list for experts per layer
print('gate',[(l,layers[l]['ffn_gate_exps.weight'][1]) for l in range(40)])
print('down',[(l,layers[l]['ffn_down_exps.weight'][1]) for l in range(40)])
