p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–29 done (','rounds 1–30 done (',1)
old='round 29 renamed the project and CLI binary to **`inferdna2`** - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33).**'
new='round 29 renamed the project and CLI binary to **`inferdna2`**; round 30 wired the qwen35 CPU backend into `inferdna2-engine` (`run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token; exact llama ids; `--spec` rejected; Vulkan hybrid engine still pending) - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33/§2.34).**'
assert old in t
t=t.replace(old,new,1)
old='''support matching llama-tokenize, round 28 added a validated CPU reference for
the hybrid math (`inferdna2-qwen35-ref`, exact 8-gen match vs llama on Qwen3.5-4B) — the
Vulkan hybrid engine, IQ2_S MoE and MTP head are still pending), `qwen4exp` +'''
new='''support matching llama-tokenize, round 28 added a validated CPU reference for
the hybrid math (`inferdna2-qwen35-ref`, exact 8-gen match vs llama on Qwen3.5-4B),
round 30 wired that CPU backend into `inferdna2 run/chat/bench/serve` as a
fallback (~2.4 s/token, f32 state, `--spec` rejected) — the **Vulkan hybrid
engine**, qwen35moe (IQ2_S MoE + shared expert), and MTP head are still
pending), `qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
