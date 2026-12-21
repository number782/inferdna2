p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
old='''| `--cpu-share 4` (default min2/max1) | **4009.6 ms** | **16.0** | **62.7** | **18991** | 62.4 | **1.46x**; CPU 2045 experts, 1473.7 ms CPU wall overlapped; gpu-wait 28.1 ms |'''
new='''| `--cpu-share 4` (default min2/max1) | **4009.6-4053.6 ms** | **15.8-16.0** | **62.7-63.3** | **18991** | 62.4 | **1.45-1.46x**; CPU 2045 experts, 1454-1478 ms CPU wall overlapped; gpu-wait 28.1-28.6 ms |'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('m6 numbers updated')
