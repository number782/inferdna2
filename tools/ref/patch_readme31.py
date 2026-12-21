p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–30 done (','rounds 1–31 done (',1)
old='round 30 wired the qwen35 CPU backend into `inferdna2-engine` (`run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token; exact llama ids; `--spec` rejected; Vulkan hybrid engine still pending) - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33/§2.34).**'
# actual text may say "the qwen35 CPU backend" or "that CPU backend"; inspect via generic replace of round30 clause
if old not in t:
    old='round 30 wired the qwen35 CPU backend into `inferdna2-engine` (`run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token; exact llama ids; `--spec` rejected; Vulkan hybrid engine still pending) - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33/§2.34).**'
    print('has old?', old in t)
# find sentence end
import re
m=re.search(r'round 30 wired[^\n]*?§2\.29/§2\.30/§2\.31/§2\.32/§2\.33/§2\.34\)\.\*\*', t)
if m:
    new=m.group(0).replace('Vulkan hybrid engine still pending','Vulkan hybrid engine landed in round 31 (token-by-token, ~30 ms/token on Qwen3.5-4B)').replace('§2.33/§2.34).**','§2.33/§2.34/§2.35).**')
    new=new.replace('round 30 wired','round 30 wired')
    t=t.replace(m.group(0), new+' Round 31 added the qwen35 Vulkan hybrid engine (`Qwen35Engine`: Gated DeltaNet + full-attention, token-by-token, default; CPU fallback `INF_QWEN35_CPU=1`; MTP and qwen35moe still pending).',1)
else:
    print('status sentence not matched')
old='''round 30 wired that CPU backend into `inferdna2 run/chat/bench/serve` as a
fallback (~2.4 s/token, f32 state, `--spec` rejected) — the **Vulkan hybrid
engine**, qwen35moe (IQ2_S MoE + shared expert), and MTP head are still
pending), `qwen4exp` +'''
new='''round 30 wired that CPU backend into `inferdna2 run/chat/bench/serve` as a
fallback (~2.4 s/token); round 31 added the **Vulkan hybrid engine**
(`Qwen35Engine`: Gated DeltaNet + full attention, token-by-token, ~30 ms/token
on Qwen3.5-4B, default; CPU fallback `INF_QWEN35_CPU=1`). Still open:
qwen35moe (IQ2_S MoE + shared expert), MTP head, grouped prefill / faster
qwen35 attention, `qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
