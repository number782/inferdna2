p='README.md'; t=open(p,encoding='utf-8').read()
old='round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe\'s real chat template; round 38 added dual prefill/end snapshots so identical prompts skip prefill and extended prompts reuse the end state). Still open: MTP head/draft (`blk.40`), qwen35moe\ntransfer overlap + grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp` +\nsplit shards (hyper-connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc;\nscoped only) and Muse-Glimmer; other IQ recipes (Q3_K/IQ3_M);'
new='round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe\'s real chat template; round 38 added dual prefill/end snapshots so identical prompts skip prefill and extended prompts reuse the end state; round 41 added the split-GGUF loader (`GgufSet`) so the 2-shard qwen4exp model loads as one 912-tensor logical model). Still open: MTP head/draft (`blk.40`), qwen35moe\ntransfer overlap + grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp`\ninference (hyper-connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc; split\nshards now load, engine still pending) and Muse-Glimmer; other IQ recipes (Q3_K/IQ3_M);'
if old in t:
    t=t.replace(old,new,1); open(p,'w',encoding='utf-8',newline='\n').write(t); print('readme gap updated')
else:
    print('readme gap pattern not found')
