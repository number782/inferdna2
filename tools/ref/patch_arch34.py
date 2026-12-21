p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 33:** qwen35moe per-layer LRU expert cache'
new='''**Round 34:** qwen35moe one-submit-per-layer pipeline: submit0 = embedding +
layer-0 attention + router-0; each layer submit = miss copies + FFN(l) +
shared expert + attention(l+1) + router(l+1) (head on the last layer); 41
submits/token vs 81; only IQ tables initialized in the cache buffer (no 3 GiB
zero-fill; whole 16-gen run 5.43 s). 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok,
1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), gen 463.9 ms (17.2 tok/s,
1.89x); ids exact.
**Round 33:** qwen35moe per-layer LRU expert cache'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
