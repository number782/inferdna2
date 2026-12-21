#!/usr/bin/env python3
"""smart_resize test vectors: HuggingFace (set iteration order, no tie-break) vs
llama.cpp muse_glimmer_grid_size (deterministic tie-break: larger n_tokens)."""
import itertools, math

def hf_smart_resize(height, width, patch_size=14, merge_size=2, max_tokens=1024):
    patch = patch_size * merge_size
    iph, ipw = height / patch, width / patch
    ratio = ipw / iph if iph > 0 else 1.0
    if iph * ipw > max_tokens:
        iph = (max_tokens / ratio) ** 0.5
        ipw = iph * ratio
    cands = list(set(itertools.product([math.floor(iph), math.ceil(iph)], [math.floor(ipw), math.ceil(ipw)])))
    cands = [(h, w) for h, w in cands if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not cands:
        cands = [(max(1, round(iph)), max(1, round(ipw)))]
    # NOTE: python min returns the first minimum in iterable order; cands is a set -> order is
    # implementation-defined (int-tuple hashes are not randomised, so stable across runs for CPython).
    ph, pw = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    # report all candidates tied for min distance to expose ties
    d = abs(ph / pw - height / width)
    ties = [(h, w) for h, w in cands if abs(abs(h / w - height / width) - d) < 1e-12]
    return (pw * patch, ph * patch), ties, cands   # (target_w, target_h)

def llama_grid_size(img_w, img_h, patch_hw=28, max_tokens=1024):
    iph = img_h / patch_hw
    ipw = img_w / patch_hw
    ratio = ipw / iph if iph > 0 else 1.0
    if iph * ipw > max_tokens:
        iph = math.sqrt(max_tokens / ratio)
        ipw = iph * ratio
    hs = [math.floor(iph), math.ceil(iph)]
    ws = [math.floor(ipw), math.ceil(ipw)]
    target_ar = img_h / img_w
    best_h = best_w = -1
    best_d = 0.0
    ties = []
    for a in range(2):
        for b in range(2):
            nph, npw = hs[a], ws[b]
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / npw - target_ar)
            nt = nph * npw
            bnt = best_h * best_w
            if best_h < 0 or d < best_d or (d == best_d and nt > bnt):
                if best_h >= 0 and abs(d - best_d) < 1e-12 and nt != bnt:
                    pass
                best_h, best_w, best_d = nph, npw, d
    if best_h < 0:
        best_h = max(1, round(iph))
        best_w = max(1, round(ipw))
    return (best_w * patch_hw, best_h * patch_hw), (best_w, best_h), best_d

sizes = [(896, 896), (896, 448), (448, 896), (64, 64), (32, 32), (128, 128), (100, 100), (512, 512),
         (384, 384), (1024, 768), (768, 1024), (640, 480), (200, 100), (1000, 1000), (448, 448),
         (84, 84), (56, 56), (28, 28), (896, 897), (300, 200), (1500, 500), (1, 1)]
print(f"{'WxH':>11} | {'llama target':>13} {'grid':>8} {'ntok':>5} {'nout':>5} | {'HF target':>13} {'grid':>8} | tie/notes")
print('-' * 120)
for (w, h) in sizes:
    lt, lgrid, ld = llama_grid_size(w, h)
    ht, hties, hcands = hf_smart_resize(h, w)
    lgrid_s = f'{lgrid[0]}x{lgrid[1]}'
    hgrid = (ht[0] // 28, ht[1] // 28)
    hgrid_s = f'{hgrid[0]}x{hgrid[1]}'
    note = ''
    if lt != ht:
        note = f'DIFF hf grid={hgrid} cands={sorted(hcands)}'
    elif len(hgrid) == 2 and False:
        pass
    else:
        hf_tie = len(hcands) > 1 and len(hcands) >= 1
    # for square input HF set contains tied (2,2)/(3,3) etc; show candidate grids
    if len(hcands) > 1:
        note += f' cands={sorted(hcands)}'
    print(f'{w:5d}x{h:<5d} | {lt[0]:5d}x{lt[1]:<5d}   {lgrid_s:>8} {lgrid[0]*lgrid[1]:5d} {(lgrid[0]//2)*(lgrid[1]//2):5d} | {ht[0]:5d}x{ht[1]:<5d}   {hgrid_s:>8} | {note}')

print('\nPython-set iteration order for the 64x64 tie:')
import itertools, math
iph = ipw = 64 / 28
cands = list(set(itertools.product([math.floor(iph), math.ceil(iph)], [math.floor(ipw), math.ceil(ipw)])))
print(' cands order:', cands)
cands = [(h, w) for h, w in cands if h >= 1 and w >= 1 and h * w <= 1024]
print(' chosen by min():', min(cands, key=lambda g: abs(g[0] / g[1] - 64 / 64)))
