p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–43 done (','rounds 1–44 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 44 refreshed CLI help (all supported architectures, split GGUF, draft rejection sampling + adaptive k, qwen35moe cache env, bench spec stats, environment knobs) and ran a final validation matrix: qwen35 dense 8-gen ids exact (gen 33.4 tok/s); qwen35moe 16-gen ids exact (gen 11.9 tok/s) and p2 8-gen IDs exact (17.5 tok/s this run, 17.5–18.8 across runs); 30B IQ baseline vs draft-spec greedy ids identical (25.6 vs 8.2 tok/s; drafted 8 accepted 3); bench `--spec prompt` reports drafted 6 / accepted 4 (66.7%); `cargo test --workspace` passes. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
