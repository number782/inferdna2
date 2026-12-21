p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('for r in 0..ff { acc += q4k_dot_avx2(&w4[r*(h/256*144)..(r+1)*(h/256*144)], &x); }','for r in 0..ff { acc += unsafe { q4k_dot_avx2(&w4[r*(h/256*144)..(r+1)*(h/256*144)], &x) }; }')
t=t.replace('for r in 0..h { acc += q6k_dot_avx2(&w6[r*(ff/256*210)..(r+1)*(ff/256*210)], &y); }','for r in 0..h { acc += unsafe { q6k_dot_avx2(&w6[r*(ff/256*210)..(r+1)*(ff/256*210)], &y) }; }')
open(p,'w',encoding='utf-8',newline='\n').write(t)
