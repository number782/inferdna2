# Generate device-decided MoE GEMV kernels (w_offs/n_used read from per-layer
# meta buffer instead of push constants; grid z fixed at 8; experts >= n_used
# exit immediately). Sources are the existing batch/fused kernels so the
# per-row math and reduction order stay bit-identical.
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sh = root / 'shaders'

def sub(s, old, new, n=1):
    assert old in s, f'missing anchor: {old[:70]!r}'
    return s.replace(old, new, n)

# ---- gemv_iq_gateup_dev.comp (routed IQ fused gate+up+SwiGLU) ----
s = (sh / 'gemv_iq_gateup.comp').read_text(encoding='utf-8')
s = sub(s, 'layout(set = 0, binding = 2) writeonly buffer O { float o[]; };',
        'layout(set = 0, binding = 2) writeonly buffer O { float o[]; };\nlayout(set = 0, binding = 3) readonly buffer M { uint meta[]; };')
pc0 = s.index('layout(push_constant) uniform PC {')
pc1 = s.index('};', pc0) + 2
newpc = '''layout(push_constant) uniform PC {
    uint meta_off;
    uint gate_b;    // byte offset from gate matrix to up matrix (e.ag)
    uint in_dim;
    uint out_dim;   // ff: rows per matrix (gate r, up r)
    uint ty;        // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
    uint o_base;    // X slot 0 offset (float units)
    uint o_stride;  // X slot stride (float units, X_SLOT)
};'''
s = s[:pc0] + newpc + s[pc1:]
w0 = s.index('uint woff(uint e) {')
w1 = s.index('}\n', w0) + 2
s = s[:w0] + s[w1:]
s = sub(s, '''    uint eidx = gl_WorkGroupID.z;
    if (eidx >= n_exp) return;''',
        '''    uint eidx = gl_WorkGroupID.z;
    uint n_used = meta[meta_off + 25u];
    if (eidx >= n_used) return;''')
s = sub(s, '    uint wbase = woff(eidx);', '    uint wbase = meta[meta_off + eidx];')
s = sub(s, '// Grid: x = ceil(out_dim(ff)/8) waves, y = 1, z = n_exp; 256-thread WG\n// (8 waves).',
        '// Device-decided: grid x = ceil(out_dim(ff)/8), z = 8; w_offs/n_used come\n// from the per-layer meta buffer (bindings W, X, O, M); 256-thread WG.')
(sh / 'gemv_iq_gateup_dev.comp').write_text(s, encoding='utf-8', newline='\n')
print('wrote gemv_iq_gateup_dev.comp', len(s.splitlines()))

# ---- gemv_iq_down8_dev.comp (routed IQ down, small in_dim) ----
s = (sh / 'gemv_iq_down8.comp').read_text(encoding='utf-8')
s = sub(s, 'layout(set = 0, binding = 2) writeonly buffer O { float o[]; };',
        'layout(set = 0, binding = 2) writeonly buffer O { float o[]; };\nlayout(set = 0, binding = 3) readonly buffer M { uint meta[]; };')
pc0 = s.index('layout(push_constant) uniform PC {')
pc1 = s.index('};', pc0) + 2
newpc = '''layout(push_constant) uniform PC {
    uint meta_off;
    uint in_dim;
    uint out_dim;
    uint ty;       // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
    uint x_base;   // expert 0 X offset (vec4 units into binding X)
    uint x_stride; // per-expert X stride (vec4 units)
    uint o_base;   // expert 0 O offset (float units into binding O)
    uint o_stride; // per-expert O stride (float units)
};'''
s = s[:pc0] + newpc + s[pc1:]
w0 = s.index('uint woff(uint e) {')
w1 = s.index('}\n', w0) + 2
s = s[:w0] + s[w1:]
s = sub(s, '''    uint eidx = gl_WorkGroupID.z;
    if (eidx >= n_exp) return;''',
        '''    uint eidx = gl_WorkGroupID.z;
    uint n_used = meta[meta_off + 25u];
    if (eidx >= n_used) return;''')
s = sub(s, '    uint wbase = woff(eidx);', '    uint wbase = meta[meta_off + 8u + eidx];')
s = sub(s, '// o_stride, n_exp. Grid: x = ceil(out_dim / 64) (local 256 = 8 waves x 8\n// rows), y = 1, z = n_exp.',
        '// o_stride. Device-decided: grid x = ceil(out_dim / 64), z = 8; w_offs/\n// n_used come from the per-layer meta buffer (bindings W, X, O, M).')
(sh / 'gemv_iq_down8_dev.comp').write_text(s, encoding='utf-8', newline='\n')
print('wrote gemv_iq_down8_dev.comp', len(s.splitlines()))

# ---- gemv_iq_extra_batch_dev.comp (extra-IQ gate/up and down) ----
s = (sh / 'gemv_iq_extra_batch.comp').read_text(encoding='utf-8')
s = sub(s, 'layout(set = 0, binding = 3) readonly buffer T { uint tab[]; };',
        'layout(set = 0, binding = 3) readonly buffer T { uint tab[]; };\nlayout(set = 0, binding = 4) readonly buffer M { uint meta[]; };')
pc0 = s.index('layout(push_constant) uniform PC {')
pc1 = s.index('};', pc0) + 2
newpc = '''layout(push_constant) uniform PC {
    uint meta_off;
    uint in_dim;
    uint out_dim;
    uint ty;
    uint x_base;    // expert 0 X offset (vec4 units into binding X)
    uint x_stride;  // per-expert X stride (vec4 units)
    uint o_base;    // expert 0 O offset (float units into binding O)
    uint o_stride;  // per-expert O stride (float units)
    uint off_kind;  // 0 = gate/up offsets, 1 = down offsets
};'''
s = s[:pc0] + newpc + s[pc1:]
w0 = s.index('uint woff(uint e) {')
w1 = s.index('}\n', w0) + 2
s = s[:w0] + s[w1:]
s = sub(s, '''    uint exp = gl_WorkGroupID.z;
    if (exp >= n_exp) return;''',
        '''    uint eidx = gl_WorkGroupID.z;
    uint n_used = meta[meta_off + 25u];
    if (eidx >= n_used) return;''')
s = sub(s, '    uint w_byte_off = woff(exp);', '    uint w_byte_off = meta[meta_off + (off_kind == 0u ? 0u : 8u) + eidx];')
s = sub(s, '    uint xb0 = x_base + exp * x_stride;', '    uint xb0 = x_base + eidx * x_stride;')
s = sub(s, '    uint ob = o_base + exp * o_stride;', '    uint ob = o_base + eidx * o_stride;')
s = sub(s, '// (vec4 units) and writes O at o_base + e*o_stride (float units).',
        '// (vec4 units) and writes O at o_base + e*o_stride (float units).\n// Device-decided: grid z = 8; offsets/n_used read from the per-layer meta\n// buffer (binding M), off_kind selects gate/up (0) or down (1).')
(sh / 'gemv_iq_extra_batch_dev.comp').write_text(s, encoding='utf-8', newline='\n')
print('wrote gemv_iq_extra_batch_dev.comp', len(s.splitlines()))
