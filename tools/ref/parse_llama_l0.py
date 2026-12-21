import re
lines=open(r'tools\ref\llama_debug_l0.log',encoding='utf-8',errors='replace').read().splitlines()
names=('norm-0','attn_norm-0','linear_attn_qkv_mixed-0','conv_output_raw-0','conv_output_silu-0','q_conv-0','q_conv_predelta-0','k_conv_predelta-0','v_conv_predelta-0','alpha-0','a_softplus-0','gate-0','beta_sigmoid-0','attn_output-0','final_output-0','linear_attn_out-0','attn_residual-0','attn_post_norm-0','ffn_gate-0','ffn_up-0','ffn_swiglu-0','ffn_out-0','l_out-0')
occ={}
for i,l in enumerate(lines):
    m=re.search(r'common_debug_cb_eval:\s+(\S+) = ',l)
    if m and m.group(1) in names:
        # find next 'sum =' line and collect numeric rows between
        j=i+1; rows=[]
        while j<len(lines) and 'sum =' not in lines[j]:
            if re.search(r'\d+\.[0-9]',lines[j]): rows.append(lines[j].strip())
            j+=1
        occ.setdefault(m.group(1),[]).append((l.strip()[-40:],rows[:2],lines[j].strip() if j<len(lines) else ''))
for n in names:
    if n in occ:
        arr=occ[n]
        print(n, 'count', len(arr))
        for e in arr[-2:]:
            print('   ',e[0],'|', (e[1][0] if e[1] else '')[:110], '|', e[2][:40])
