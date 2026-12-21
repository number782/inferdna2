p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 43:** boundary-snapshot retention'
new='''**Round 44:** CLI help refresh (all architectures, split GGUF, draft rejection
sampling + adaptive k, qwen35moe cache env, bench spec stats, environment
knobs) + final validation matrix: qwen35 dense 8-gen exact (33.4 t/s);
qwen35moe 16-gen exact (11.9 t/s) and p2 ids exact (17.5 t/s this run); 30B IQ
greedy baseline vs draft-spec ids identical (25.6 vs 8.2 t/s; drafted 8,
accepted 3); bench `--spec prompt` reported drafted 6 / accepted 4 (66.7%);
`cargo test --workspace` passes.
**Round 43:** boundary-snapshot retention'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
