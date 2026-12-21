#!/usr/bin/env python3
"""Extract the exact formatted chat prompt (verbose gen log), split it at the media
marker, tokenize both text segments with inferdna2 tok, and report token counts and
the image-embedding position range."""
import re, subprocess, sys, os, json

REF = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(REF, '..', '..'))
ERR = os.path.join(REF, 'r75_vision_ref_gen_v.err.txt')
MODEL = r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
EXE = os.path.join(WS, 'target', 'release', 'inferdna2.exe')

txt = open(ERR, encoding='utf-8').read()
m = re.search(r'formatted_chat\.prompt: (.*?)\n\d+\.\d+\.\d+\.\d+ D mtmd_group_mergeable_bitmaps', txt, re.S)
assert m, 'formatted prompt not found'
prompt = m.group(1)
print('formatted prompt chars:', len(prompt))
# also capture the add_text lines
adds = re.findall(r'D add_text: (.*?)\n\d+\.\d+\.\d+\.\d+ D ', txt, re.S)
print('add_text segments found:', len(adds))
for i, a in enumerate(adds):
    print(f'  add_text[{i}]: {a[:60]!r} ... {a[-60:]!r} (len {len(a)})')

marker = '<__media__>'
assert prompt.count(marker) == 1
seg0, seg1 = prompt.split(marker)
print(f'\nseg0 len {len(seg0)}; seg1 len {len(seg1)}')
print('seg0 head:', repr(seg0[:80]))
print('seg0 tail:', repr(seg0[-80:]))
print('seg1 head:', repr(seg1[:80]))
print('seg1 tail:', repr(seg1[-80:]))

def tok(text):
    r = subprocess.run([EXE, 'tok', MODEL, text], capture_output=True, timeout=120)
    out = r.stdout.decode('utf-8', 'replace')
    line = [l for l in out.splitlines() if l.startswith('tokens (')][0]
    ids = json.loads(line[line.index('['):])
    pieces = json.loads([l for l in out.splitlines() if l.startswith('pieces:')][0][len('pieces: '):])
    return ids, pieces

ids0, p0 = tok(seg0)
ids1, p1 = tok(seg1)
# inferdna2 tok prepends BOS (200000). Segment 0 gets BOS in the mtmd tokenizer too
# (add_bos=true for the first message); segment 1 starts with <|image_end|> (no BOS).
assert ids0[0] == 200000 and ids1[0] == 200000
ids0 = ids0[1:]   # BOS is added by the runtime, not by the template
ids1 = ids1[1:]
# NOTE: seg0 as rendered ends right before the media marker; in llama.cpp the
# <|image_start|> token is appended to the first text chunk; <|image_end|> starts the second.
n_img = 1024
pos_bos = 0
pos_seg0 = 1
pos_img_start = 1 + len(ids0)            # BOS + seg0 tokens
start = pos_img_start + 1                # first image embedding position
print(f'\nBOS + seg0 tokens: 1 + {len(ids0)} = {1 + len(ids0)}   (last: {p0[-4:]})')
print(f'<|image_start|> at position {pos_img_start} (id 200080)')
print(f'image embeddings at positions {start}..{start + n_img - 1}  ({n_img} rows, 6656-dim)')
print(f'<|image_end|> at position {start + n_img} (id 200081)')
print(f'seg1 tokens: {len(ids1)} (first: {[ascii(x) for x in p1[:3]]}, last: {[ascii(x) for x in p1[-4:]]})')
total = 1 + len(ids0) + 1 + n_img + 1 + len(ids1)
print(f'TOTAL prompt positions = {total}')
print(f'generated 16 tokens at positions {total}..{total + 15}')

# write a compact reference file
outp = os.path.join(REF, 'r75_vision_ref_gen_prompt.txt')
with open(outp, 'w', encoding='utf-8', newline='\n') as f:
    f.write('# Exact prompt for r72_vision_test.png + "What are the main colors in this image? Reply in one short sentence."\n')
    f.write('# from tools/ref/r75_vision_ref_gen_v.err.txt (llama-mtmd-cli -v, b13565)\n\n')
    f.write('## formatted_chat.prompt (media marker <__media__>; prompt text is escaped by template)\n')
    f.write(prompt + '\n\n')
    f.write('## add_text segments / chunk structure from log\n')
    f.write('  text chunk A = BOS(200000) + seg0 tokens + <|image_start|>(200080)\n')
    f.write(f'  image chunk = {n_img} embedding rows, positions {start}..{start + n_img - 1}\n')
    f.write('  text chunk B = <|image_end|>(200081) + seg1 tokens\n\n')
    f.write(f'## counts\n')
    f.write(f'  seg0 tokens (excl BOS): {len(ids0)}\n')
    f.write(f'  BOS + seg0 + image_start : {len(ids0) + 2} positions (0..{len(ids0) + 1})\n')
    f.write(f'  image embeddings         : {n_img} positions ({start}..{start + n_img - 1})\n')
    f.write(f'  image_end + seg1         : {1 + len(ids1)} positions ({start + n_img}..{total - 1})\n')
    f.write(f'  TOTAL                    : {total}\n\n')
    f.write('## seg0 token ids (after BOS)\n' + json.dumps(ids0) + '\n')
    f.write('## seg0 pieces\n' + json.dumps(p0) + '\n\n')
    f.write('## seg1 token ids\n' + json.dumps(ids1) + '\n')
    f.write('## seg1 pieces\n' + json.dumps(p1) + '\n')
print('wrote', outp)
