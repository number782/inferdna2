import re
# ---- M6_RESULTS ----
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
note='''> **Round 29 rename:** the project and CLI binary are now **`inferdna2`**
> (`inferdna2.exe`); workspace crates are `inferdna2-*` (`inferdna2-gguf`,
> `inferdna2-model`, `inferdna2-tokenizer`, `inferdna2-vulkan`,
> `inferdna2-kernels`, `inferdna2-engine`, `inferdna2-serve`,
> `inferdna2-cli`), and the qwen35 reference tool is `inferdna2-qwen35-ref`.
> Entries before round 29 retain the former `inf` names and historical
> command/log output. Internal debug env vars keep the legacy `INF_*` prefix;
> the `inf-gguf` crate directory keeps its historical path while its package is
> `inferdna2-gguf`.
'''
lines=t.splitlines(keepends=True)
# insert after first heading line
t=lines[0]+'\n'+note+''.join(lines[1:])
assert '### 2.33 New defaults/flags' in t
t=t.replace('### 2.33 New defaults/flags','### 2.34 New defaults/flags',1)
round29='''### 2.33 Round 29: project renamed to `inferdna2`

- CLI binary renamed `inf` → **`inferdna2`** (`target/release/inferdna2.exe`);
  help/usage/error strings, log prefix `[inf]` → `[inferdna2]`, OpenAI server
  model id/backend/owner `inf` → `inferdna2`, MoeProfile format
  `inferdna2-moe-profile-v1`, thread names (`inferdna2-worker`/`inferdna2-http`)
  and CPU-share pool names updated. Old `target/release/inf.exe` removed.
- Workspace crates renamed to `inferdna2-*` and Rust imports
  `inf_*` → `inferdna2_*` (the `inf-gguf` directory keeps its path — Windows
  denied the directory rename — but its package is `inferdna2-gguf`); qwen35
  CPU reference tool is now `inferdna2-qwen35-ref`
  (`crates/inferdna2-cli/Cargo.toml` explicit bin).
- Internal debug/benchmark env vars keep the legacy `INF_*` prefix
  (`INF_CPU_SHARE_*`, `INF_MOE_*`, ...) so existing scripts/tools remain valid;
  documented as legacy in README.
- Smoke checks: `inferdna2 --help`, `inferdna2 tok` Qwen3.5 ids
  `[760,6511,314,9338,369]`, Q4_K_M `--cpu-share 4` 8-gen ids
  `[576,3974,13876,38835,34208,916,279,15678]` in 450.2 ms, qwen35-ref 1-gen
  ` Paris` id `11751`; docs `README`/`ARCHITECTURE`/`REQUIREMENTS`/
  `IMPLEMENTATION_PLAN` updated to the new name. No functional change to the
  kernels/models; tests pass.

'''
t=t.replace('### 2.34 New defaults/flags', round29+'### 2.34 New defaults/flags',1)
t=t.replace('rounds 1–28 done','rounds 1–29 done',1)
# update status line
m=re.search(r'Status: \*\*round 28 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 29 done — project/binary renamed to `inferdna2` (workspace crates `inferdna2-*`; legacy `INF_*` env vars kept); round 28 validated qwen35 CPU reference vs llama and fixed Q6_K dequant; round 27 fixed IQ4_XS scales_l; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§5**'+t[m.end():]
# current-round references inside 2.32
t=t.replace('**qwen35 CPU reference (`crates/inf-cli/src/bin/qwen35_ref.rs`).**','**qwen35 CPU reference (`crates/inferdna2-cli/src/bin/qwen35_ref.rs`, now built as `inferdna2-qwen35-ref`).**')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 updated')
# ---- README / docs ----
for rel in ['README.md','docs/ARCHITECTURE.md','docs/REQUIREMENTS.md','docs/IMPLEMENTATION_PLAN.md']:
    t=open(rel,encoding='utf-8').read()
    t=t.replace('qwen35_ref','inferdna2-qwen35-ref')
    t=t.replace('inferdna2-qwen35-ref.exe','inferdna2-qwen35-ref.exe')
    open(rel,'w',encoding='utf-8',newline='\n').write(t)
# README status & notes
p='README.md'; t=open(p,encoding='utf-8').read()
old='rounds 1–28 done ('
new='rounds 1–29 done ('
assert old in t
t=t.replace(old,new,1)
old='round 28 added a qwen35 hybrid CPU reference (`inferdna2-qwen35-ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inf-gguf` Q6_K dequant second-half scales bug - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32).**'
new='round 28 added a qwen35 hybrid CPU reference (`inferdna2-qwen35-ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inf-gguf` Q6_K dequant second-half scales bug; round 29 renamed the project and CLI binary to **`inferdna2`** - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33).**'
assert old in t
t=t.replace(old,new,1)
# add note near top after status paragraph? Insert after line 4 (status line) simple paragraph
lines=t.splitlines()
if '**Name:**' not in t:
    lines.insert(5, '')
    lines.insert(6, '**Name:** `inferdna2` (renamed from `inf` in round 29). CLI binary: `inferdna2.exe`. Workspace crates are `inferdna2-*`; internal debug/benchmark env vars keep the legacy `INF_*` prefix, and the `inf-gguf` crate directory keeps its historical path while its package is `inferdna2-gguf`.')
    t='\n'.join(lines)+'\n'
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README/docs updated')
