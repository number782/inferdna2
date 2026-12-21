#!/usr/bin/env python3
"""Numeric cross-checks of the r75 reference encode dumps against GGUF weights + formulas.

Checks (gray 896x896 encode log):
  1. v.position_embd base-table memory layout (dump corners vs GGUF tensor).
  2. Bilinear pos-emb resample: node_20 (UPSCALE) vs formula:
        base memory M[h*32+w]; target (h,w) in 64x64;
        src = (idx+0.5)*32/64 - 0.5; half-pixel, zero padding.
  3. after_posemb = conv0+conv1 + pos.
  4. after_sp_perm[p] == after_posemb[orig(p)] with 32x32-patch window permutation
     (2x2 windows for 64x64 patches): p=4093 -> orig = 62*64+61 = 4029.
  5. conv0/conv1 output per channel for gray = 0.5*sum(weights) (all 1536 channels,
     from the full i3-slice dump of {64,64,1,1536}).
  6. pre_ln: sum(pre_ln) == 4096 * sum(v.pre_ln.bias) (LayerNorm mean-0 property).
"""
import sys, os
import numpy as np
from gguf import GGUFReader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r75_vision_parse import parse

REF = os.path.dirname(os.path.abspath(__file__))
MMPROJ = r"S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf"

def tensor_f32(reader, name, shape=None):
    """GGUFReader tensor .data is a numpy view in torch/HF layout: e.g. a Linear weight
    is [out, in], a conv kernel is [oc, ic, kh, kw], pos_emb is [token, channel]."""
    t = reader.tensors[[x.name for x in reader.tensors].index(name)]
    d = np.asarray(t.data).astype(np.float32)
    if shape is not None:
        return d.reshape(shape)
    return d

def bilinear(base, tw, th, side=32):
    """base: [32,32,C] in memory order [h_base, w_base] -> M[h*32+w].
    target: channels-last [th, tw, C] for token (h,w),
    fast axis (base w) interpolated to tw, slow axis (base h) to th."""
    C = base.shape[2]
    # coordinates along base fast (w) axis mapping to tw outputs, and base slow (h) to th
    def axis_weights(n_out, n_in):
        src = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        f = np.floor(src).astype(int)
        w1 = src - f          # weight for f+1
        w0 = 1.0 - w1         # weight for f
        ok0 = (f >= 0) & (f < n_in)
        ok1 = (f + 1 >= 0) & (f + 1 < n_in)
        w0 = np.where(ok0, w0, 0.0)
        w1 = np.where(ok1, w1, 0.0)
        return np.clip(f, 0, n_in - 1), np.clip(f + 1, 0, n_in - 1), w0, w1
    fw0, fw1, ww0, ww1 = axis_weights(tw, side)
    fh0, fh1, wh0, wh1 = axis_weights(th, side)
    out = np.zeros((th, tw, C), dtype=np.float64)
    # base memory M[h*32+w]
    for hh in range(2):
        ih = fh0 if hh == 0 else fh1
        wh = wh0 if hh == 0 else wh1
        for ww in range(2):
            iw = fw0 if ww == 0 else fw1
            ww_ = ww0 if ww == 0 else ww1
            wgt = (wh[:, None] * ww_[None, :]).astype(np.float64)  # [th, tw]
            out += wgt[:, :, None] * base[ih[:, None], iw[None, :], :]
    return out.astype(np.float32)

def bilinear_border(base, tw, th, side=32):
    """Exact ggml_compute_forward_upscale_f32 (GGML_SCALE_MODE_BILINEAR, no antialias):
    x = (i+0.5)*side/target - 0.5; x0=floor(x), x1=x0+1; x0,x1 clamped to [0,side-1];
    dx = clamp(x - x0_clamped, 0, 1).  => border replication (NOT zero padding)."""
    C = base.shape[2]
    def axis(n_out):
        x = (np.arange(n_out) + 0.5) * side / n_out - 0.5
        x0 = np.floor(x).astype(int)
        x1 = x0 + 1
        x0c = np.clip(x0, 0, side - 1)
        x1c = np.clip(x1, 0, side - 1)
        dx = np.clip(x - x0c, 0.0, 1.0)
        return x0c, x1c, dx
    x0, x1, dx = axis(tw)
    y0, y1, dy = axis(th)
    out = np.zeros((th, tw, C), dtype=np.float64)
    for yy, wy in ((y0, 1 - dy), (y1, dy)):
        for xx, wx in ((x0, 1 - dx), (x1, dx)):
            wgt = (wy[:, None] * wx[None, :]).astype(np.float64)
            out += wgt[:, :, None] * base[yy[:, None], xx[None, :], :]
    return out.astype(np.float32)

def main():
    log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REF, 'r75_vision_ref_encode_gray_896.out.txt')
    nodes = parse(log)
    names = [n['name'] for n in nodes]
    by = {}
    for n in nodes:
        key = (n['op'], n['name'])
        by.setdefault(key, []).append(n)
    print(f'log {log}: {len(nodes)} nodes')

    # locate nodes by index from source order:
    # 0 IM2COL, 4 conv0 reshaped {64,64,1,1536}, 7 IM2COL.1, 11 conv1 reshaped,
    # 14 ADD {64,64,1536,1}, 18 base table, 20 UPSCALE {64,64,1536,1},
    # 23 after_posemb {1536,4096}, 24 after_sp_perm {1536,4096}, 27 norm_w,
    # pre_ln, after_inv_perm, encoder_out, projected
    def find(pred):
        r = [n for n in nodes if pred(n)]
        assert len(r) == 1, (len(r), [x['name'] for x in r])
        return r[0]
    n_conv0 = nodes[4]; n_conv1 = nodes[11]; n_add = nodes[14]
    n_base = nodes[18]; n_up = nodes[20]
    n_after = nodes[23]; n_sp = nodes[24]; n_preln = nodes[27]
    n_enc = find(lambda n: n['name'] == 'encoder_out')
    n_proj = find(lambda n: n['name'] == 'projected')
    assert n_conv0['op'] == 'RESHAPE' and n_conv0['ne'] == [64, 64, 1, 1536], n_conv0
    assert n_conv1['ne'] == [64, 64, 1, 1536], n_conv1
    assert n_up['op'] == 'UPSCALE' and n_up['ne'] == [64, 64, 1536, 1], n_up
    assert n_after['ne'] == [1536, 4096, 1, 1], n_after
    assert n_sp['ne'] == [1536, 4096, 1, 1], n_sp
    assert n_enc['ne'] == [6144, 1024, 1, 1], n_enc
    assert n_proj['ne'] == [6656, 1024, 1, 1], n_proj
    print(f'enc sums: encoder_out={n_enc["sums"][0]:.6f} projected={n_proj["sums"][0]:.6f} '
          f'after_posemb={n_after["sums"][0]:.6f} after_sp_perm={n_sp["sums"][0]:.6f} pre_ln={n_preln["sums"][0]:.6f}')

    r = GGUFReader(MMPROJ, 'r')
    tmap = {t.name: t for t in r.tensors}
    pos_g = tensor_f32(r, 'v.position_embd.weight', (1024, 1536))  # [token, c]
    # ggml memory offset = c + 1536*token -> token = h_base*32 + w_base
    base = pos_g.reshape(32, 32, 1536).copy()  # [h_base, w_base, c]
    print('\n== 1. base table (dump node_18) vs GGUF v.position_embd.weight ==')
    sel = [0, 1, 2, 29, 30, 31]
    maxd = 0.0
    for h in sel:
        for w in sel:
            for c in [0, 1, 2, 1533, 1534, 1535]:
                got = n_base['vals'][(c, w, h, 0)]
                exp = float(base[h, w, c])
                maxd = max(maxd, abs(got - exp))
    print(f'  max |dump - gguf| over corners = {maxd:.6f}  (dump prints 4 decimals)')
    print(f'  interpretation: memory index = h_base*32 + w_base; dump ne1=w_base, ne2=h_base')

    print('\n== 2. UPSCALE node_20 vs bilinear formula ==')
    pos_border = bilinear_border(base, 64, 64)  # [h_target, w_target, c]
    pos_zero = bilinear(base, 64, 64)
    def cmp(pos, label):
        maxd = 0.0; worst = None
        for w in [0, 1, 2, 61, 62, 63]:
            for h in [0, 1, 2, 61, 62, 63]:
                for c in [0, 1, 2, 1533, 1534, 1535]:
                    got = n_up['vals'][(w, h, c, 0)]
                    exp = float(pos[h, w, c])
                    if abs(got - exp) > maxd:
                        maxd = abs(got - exp); worst = (w, h, c, got, exp)
        print(f'  {label}: max |dump - formula| = {maxd:.6f} worst={worst}')
    cmp(pos_border, 'ggml border-clamp')
    cmp(pos_zero, 'HF zero-pad')
    pos = pos_border
    maxd = 0.0; worst = None
    print('  => node_20 ne0=target w (base fast axis), ne1=target h (base slow axis)')
    print(f'  base[0,0,1534]={base[0,0,1534]:.6f}; dump pos(0,0,1534)={n_up["vals"][(0,0,1534,0)]:.6f}; '
          f'border=base[0,0]={pos_border[0,0,1534]:.6f}; zero-pad=0.5625*base={pos_zero[0,0,1534]:.6f}')

    print('\n== 3. after_posemb = conv0+conv1 + pos ==')
    # node_14 {64,64,1536,1}: ne0=w, ne1=h, ne2=c -> token corners only
    maxd = 0.0; worst = None
    for c in [0, 1, 2, 1533, 1534, 1535]:
        for (h, w) in [(0, 0), (0, 1), (0, 2), (63, 61), (63, 62), (63, 63)]:
            tok = h * 64 + w
            conv = n_add['vals'][(w, h, c, 0)]
            got = n_after['vals'][(c, tok, 0, 0)]
            exp = conv + float(pos[h, w, c])
            if abs(got - exp) > maxd:
                maxd = abs(got - exp); worst = (c, h, w, got, conv, float(pos[h, w, c]), exp)
    print(f'  max |after_posemb - (conv_add + pos)| = {maxd:.6f} worst={worst}')

    print('\n== 4. window permutation after_sp_perm ==')
    # 64x64 patches; win=32; sp_perm: wy,wx,hh,ww. p=4093 -> wy=1,wx=1,hh=30,ww=29 -> orig=(62,61)
    def sp_perm(grid_w=64, grid_h=64, win=32):
        out = []
        for wy in range((grid_h + win - 1) // win):
            for wx in range((grid_w + win - 1) // win):
                for hh in range(win):
                    for ww in range(win):
                        gy, gx = wy * win + hh, wx * win + ww
                        if gy < grid_h and gx < grid_w:
                            out.append(gy * grid_w + gx)
        return out
    perm = sp_perm()
    print(f'  sp_perm[0:4]={perm[:4]} sp_perm[1024:1028]={perm[1024:1028]} sp_perm[-4:]={perm[-4:]}')
    # dumped permuted indices are p in {0,1,2,4093,4094,4095}.  For a 64x64 patch grid
    # with 32x32 windows (2x2), all six happen to be fixed points of sp_perm
    # (the last 3x3 raster corners are exactly the last-window corners), so the
    # dump cannot validate the window order; this check only confirms consistency.
    maxd = 0.0; worst = None
    for p in [0, 1, 2, 4093, 4094, 4095]:
        orig = perm[p]
        h, w = orig // 64, orig % 64
        for c in [0, 1, 2, 1533, 1534, 1535]:
            conv = n_add['vals'][(w, h, c, 0)] if (w in sel and h in sel) else None
            got = n_sp['vals'][(c, p, 0, 0)]
            exp = (conv if conv is not None else 0.5 * 0) + float(pos[h, w, c])
            # only compare where conv corners known, i.e. w,h in sel
            if w in sel and h in sel:
                if abs(got - exp) > maxd:
                    maxd = abs(got - exp); worst = (p, orig, h, w, c, got, exp)
    print(f'  NOTE: p=0,1,2,4093,4094,4095 all map to themselves under sp_perm; '
          f'window order NOT validated by this dump (only source code + sums).')
    print(f'  p=4093 -> orig={perm[4093]} (h={perm[4093]//64},w={perm[4093]%64}); '
          f'max |after_sp_perm[p] - (conv+pos at orig)| for sensible corners = {maxd:.6f} worst={worst}')

    print('\n== 5. conv0/conv1 gray: per-channel value vs 0.5*sum(weights) ==')
    w0 = tensor_f32(r, 'v.patch_embd.weight', (1536, 3, 14, 14))   # [oc,ic,kh,kw]
    w1 = tensor_f32(r, 'v.patch_embd.weight.1', (1536, 3, 14, 14))
    s0 = 0.5 * w0.sum(axis=(1, 2, 3))
    s1 = 0.5 * w1.sum(axis=(1, 2, 3))
    d0 = np.array([n_conv0['vals'][(0, 0, 0, c)] for c in range(1536)])
    d1 = np.array([n_conv1['vals'][(0, 0, 0, c)] for c in range(1536)])
    # dump values across spatial corners should be identical for gray
    c0 = np.array([n_conv0['vals'][(2, 2, 0, c)] for c in range(1536)])
    c1 = np.array([n_conv1['vals'][(63, 63, 0, c)] for c in range(1536)])
    print(f'  conv0: max|dump - 0.5*sumW0| = {np.abs(d0 - s0).max():.6f}; spatial variation max={np.abs(d0 - c0).max():.6f}')
    print(f'  conv1: max|dump - 0.5*sumW1| = {np.abs(d1 - s1).max():.6f}; spatial variation max={np.abs(d1 - c1).max():.6f}')
    print(f'  add:   conv0[0]+conv1[0] = {d0[0]+d1[0]:.4f}; node_14[0,0,c=0] = {n_add["vals"][(0,0,0,0)]:.4f}; '
          f'after_posemb[c=0,tok=0]={n_after["vals"][(0,0,0,0)]:.4f}')
    print(f'  sums: conv0={n_conv0["sums"][0]:.4f} (=4096*mean) conv1={n_conv1["sums"][0]:.4f}')

    print('\n== 6. pre_ln sum property ==')
    b = tensor_f32(r, 'v.pre_ln.bias', (1536,))
    print(f'  4096*sum(pre_ln.bias) = {4096*float(b.sum()):.4f}; sum(pre_ln) = {n_preln["sums"][0]:.4f}')

    print('\n== 7. key corner values for downstream comparators ==')
    def corner(n, label, rows):
        print(f'  {label} (ne={n["ne"]}) sum={n["sums"][0]:.5f}')
        for k, v in rows:
            print(f'    {k} = {v:.4f}')
    corner(n_enc, 'encoder_out', [((c, tok), n_enc['vals'][(c, tok, 0, 0)]) for c in [0, 1, 2, 6141, 6142, 6143] for tok in [0, 1, 2, 1021, 1022, 1023]])
    corner(n_proj, 'projected', [((c, tok), n_proj['vals'][(c, tok, 0, 0)]) for c in [0, 1, 2, 6653, 6654, 6655] for tok in [0, 1, 2, 1021, 1022, 1023]])

if __name__ == '__main__':
    main()
