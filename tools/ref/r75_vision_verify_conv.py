#!/usr/bin/env python3
"""Verify patch-embedding (conv0/conv1) kernel layout against the encode dumps.

For all three mtmd-debug patterns (gray/red/cb) the synthetic image is
translation-invariant at the 14px patch grid (14 is even), so every patch sees the
same 14x14 pattern; the dumps give, for each output channel, the corner values of
conv0 = conv(v.patch_embd.weight, img) and conv1 = conv(v.patch_embd.weight.1, img).

Tested hypothesis: W torch layout [oc, ic, kh, kw], pattern(kh,kw) = image value at
patch-local (x=kw, y=kh); image patterns:
  gray: 0.5 everywhere
  red : R=1, G=B=0
  cb  : ((x+y) % 2 == 0) ? 1 : 0  (x,y global; for a patch at (14w0,14h0) the parity
        of 14*w0+14*h0 is even so it is ((kw+kh)%2==0) for every patch)
Also checks the flipped-kh alternative to show orientation sensitivity for cb.
"""
import os, sys
import numpy as np
from gguf import GGUFReader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r75_vision_parse import parse

REF = os.path.dirname(os.path.abspath(__file__))
MMPROJ = r"S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf"

r = GGUFReader(MMPROJ, 'r')
tmap = {t.name: t for t in r.tensors}
w0 = np.asarray(tmap['v.patch_embd.weight'].data).astype(np.float64)    # [oc,ic,kh,kw]
w1 = np.asarray(tmap['v.patch_embd.weight.1'].data).astype(np.float64)
kh = np.arange(14)[:, None]
kw = np.arange(14)[None, :]
cpar = ((kh + kw) % 2 == 0).astype(np.float64)      # [14,14]
print(f'weights: w0 {w0.shape} w1 {w1.shape}')

def expected(W, pattern):
    # W [oc,ic,kh,kw]; pattern [kh,kw] broadcast over (ic,kh,kw)
    return (W * pattern[None, None, :, :]).sum(axis=(1, 2, 3))

pats = {
    'gray': np.full((14, 14), 0.5),
    'red': np.zeros((14, 14)),
    'cb': np.broadcast_to(cpar, (14, 14)).copy(),
}
# red: R channel = c0; pattern over (ic,kh,kw) = 1 for ic==0
def expected_red(W):
    return W[:, 0, :, :].sum(axis=(1, 2))

def expected_cb_flip(W):
    # alternative: kernel kh applied reversed (y -> 13-y)
    return (W * cpar[::-1, :][None, None, :, :]).sum(axis=(1, 2, 3))

for name in ['gray', 'red', 'cb']:
    p = os.path.join(REF, f'r75_vision_ref_encode_{name}_896.out.txt')
    if not os.path.exists(p):
        print(f'{name}: missing {p}')
        continue
    nodes = parse(p)
    n0 = nodes[4]; n1 = nodes[11]; nadd = nodes[14]
    assert n0['ne'] == [64, 64, 1, 1536] and n1['ne'] == [64, 64, 1, 1536]
    d0 = np.array([n0['vals'][(0, 0, 0, c)] for c in range(1536)])
    d1 = np.array([n1['vals'][(0, 0, 0, c)] for c in range(1536)])
    if name == 'red':
        e0, e1 = expected_red(w0), expected_red(w1)
        alt0 = expected_red(w0[:, :, ::-1, :]); alt1 = expected_red(w1[:, :, ::-1, :])
    else:
        e0, e1 = expected(w0, pats[name]), expected(w1, pats[name])
        alt0 = expected_cb_flip(w0) if name == 'cb' else e0
        alt1 = expected_cb_flip(w1) if name == 'cb' else e1
    print(f'\n== {name} ==')
    print(f'  conv0: max|dump - expected| = {np.abs(d0 - e0).max():.6f}   (mean|d|={np.abs(d0).mean():.4f})'
          + (f' ; flipped-kh alt: max|dump - alt| = {np.abs(d0 - alt0).max():.6f}' if name == 'cb' else ''))
    print(f'  conv1: max|dump - expected| = {np.abs(d1 - e1).max():.6f}'
          + (f' ; flipped-kh alt: max|dump - alt| = {np.abs(d1 - alt1).max():.6f}' if name == 'cb' else ''))
    print(f'  dump sums: conv0={n0["sums"][0]:.3f} conv1={n1["sums"][0]:.3f} add={nadd["sums"][0]:.3f}')
    print(f'  expected sums (4096*sum): conv0={4096*e0.sum():.3f} conv1={4096*e1.sum():.3f} add={4096*(e0+e1).sum():.3f}')
    # after_posemb corner check using pos from gray log not available for non-gray; skip.
