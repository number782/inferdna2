import re
lines=open(r'tools\ref\llama_debug_l0.log',encoding='utf-8',errors='replace').read().splitlines()
for i,l in enumerate(lines):
    if 'norm-0 = (f32)' in l:
        rows=[]; j=i+1
        while j<len(lines) and 'sum =' not in lines[j]:
            if re.search(r'\d+\.[0-9]',lines[j]): rows.append(lines[j].strip())
            j+=1
        print(i, l.strip()[:120])
        print('   ', rows[0][:120] if rows else '', '|', lines[j].strip()[:30] if j<len(lines) else '')
