import os, sys
import numpy as np
sys.path.insert(0, os.path.join('tools', 'ref'))
from r75_vision_parse import parse

ref = parse(os.path.join('tools', 'ref', 'r75_vision_ref_encode_gray_896.out.txt'))
byname = {}
for n in ref:
    byname.setdefault(n['name'], []).append(n)

def load(name, shape):
    a = np.fromfile(os.path.join('tools', 'ref', 'r75_vdump_gray', name + '.f32'), dtype='<f4')
    return a.reshape(shape)

def cmp(node_name, ours):
    n = byname[node_name][0]
    ne = n['ne']
    vals = n['vals']
    print(f"\n{node_name}: ref ne={ne} sum={n['sums'][0]:.4f} ours_sum_f64={ours.astype(np.float64).sum():.4f}")
    maxd = 0.0
    worst = None
    cnt = 0
    for key, v in vals.items():
        if len(key) == 4:
            c, t = key[0], key[1]
        else:
            c, t = key[0], key[1]
        if c >= ours.shape[1] or t >= ours.shape[0]:
            continue
        o = float(ours[t, c])
        d = abs(o - v)
        cnt += 1
        if d > maxd:
            maxd = d
            worst = (c, t, float(v), o)
    print(f"  corners compared={cnt} max_abs_diff={maxd:.6f} worst={worst}")
    for key in list(vals.keys())[:5]:
        c, t = key[0], key[1]
        if c < ours.shape[1] and t < ours.shape[0]:
            print(f"    ref{key}={vals[key]:.4f} ours[{t},{c}]={float(ours[t,c]):.4f}")

cmp('after_posemb', load('after_posemb', (4096, 1536)))
cmp('pre_ln', load('after_ln_pre_raster', (4096, 1536)))
cmp('encoder_out', load('pixel_shuffle', (1024, 6144)))
cmp('projected', load('projected', (1024, 6656)))
if 'after_inv_perm' in byname:
    cmp('after_inv_perm', load('encoder_out', (4096, 1536)))
if 'layer_out-49' in byname:
    cmp('layer_out-49', load('encoder_out_window', (4096, 1536)))
