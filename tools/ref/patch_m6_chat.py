p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
old='''  history; `compute_logits` uses the tied token_embd.'''
new='''  history; `compute_logits` uses the tied token_embd.
- Tokenizer: Qwen3.5's chat template uses Python-style `startswith/endswith`
  in its multi-step-tool guard; added rewrite rules for
  `content.startswith('<tool_response>')` / `endswith` and a qwen35 fallback
  to the built-in ChatML formatter if later `split/rstrip/lstrip` calls fail.
  `inferdna2 tok Qwen3.5 --chat hi` renders 13 tokens
  `[248045,846,198,5834,248046,198,248045,74455,198,248068,271,248069,271]`;
  chat-mode `inferdna2 run --prompt hi --max-new 1 --ctx 64` -> `"Hello"`
  (13-token prompt, 31.6 s).'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('m6 chat note added')
