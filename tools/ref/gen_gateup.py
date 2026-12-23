# Generate shaders/gemv_iq_gateup.comp from shaders/gemv_iq.comp.
# Fused routed gate+up row pair: one wave computes gate row r and up row r
# from one expert's [2*ff, hidden] fused matrix, shares the x slice, applies
# SiLU(gate)*up and writes X slot r directly (no O slot / silu kernel).
# Large in_dim only (gate/up hidden=2048); grid x covers out_dim=ff rows per
# 8-wave 256-thread WG, grid z = expert.
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = (root / 'shaders' / 'gemv_iq.comp').read_text(encoding='utf-8')

# Push-constant block.
pc0 = src.index('layout(push_constant) uniform PC {')
pc1 = src.index('};', pc0) + 2
new_pc = '''layout(push_constant) uniform PC {
    uint w0; uint w1; uint w2; uint w3; uint w4; uint w5; uint w6; uint w7;
    uint gate_b;    // byte offset from the gate matrix to the up matrix (e.ag)
    uint in_dim;
    uint out_dim;   // ff: rows per matrix (gate r, up r)
    uint ty;        // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
    uint o_base;    // X slot 0 offset (float units)
    uint o_stride;  // X slot stride (float units, X_SLOT)
    uint n_exp;
};'''
s = src[:pc0] + new_pc + src[pc1:]

# Expert weight offset selector.
anchor = '};\nshared float sdata[256];'
assert anchor in s
s = s.replace(anchor, '''};
uint woff(uint e) {
    return e == 0u ? w0 : (e == 1u ? w1 : (e == 2u ? w2 : (e == 3u ? w3 :
           (e == 4u ? w4 : (e == 5u ? w5 : (e == 6u ? w6 : w7))))));
}
shared float sdata[256];''', 1)

# Rename and parameterise the per-ib dot helper with a preloaded x slice.
old = 'float iq_block_dot(uint tty, uint base, uint ib, uint blocksz) {\n    uint b = ib >> 3u;\n    uint sub = ib & 7u;\n    uint boff = tty == 5u ? base + ib * 18u : base + b * blocksz;\n    uint xb = ib * 8u;'
new = 'float iq_block_dot_x(uint tty, uint base, uint ib, uint blocksz, vec4 xs[8]) {\n    uint b = ib >> 3u;\n    uint sub = ib & 7u;\n    uint boff = tty == 5u ? base + ib * 18u : base + b * blocksz;'
assert old in s
s = s.replace(old, new, 1)
n = s.count('vec4 x0 = xv[xb + 2u * l];')
assert n == 3, n
s = s.replace('vec4 x0 = xv[xb + 2u * l];', 'vec4 x0 = xs[2u * l];')
n = s.count('vec4 x1 = xv[xb + 2u * l + 1u];')
assert n == 3, n
s = s.replace('vec4 x1 = xv[xb + 2u * l + 1u];', 'vec4 x1 = xs[2u * l + 1u];')
n = s.count('vec4 xv4 = pass == 0u ? xv[xb + g] : xv[xb + 4u + g];')
assert n == 2, n
s = s.replace('vec4 xv4 = pass == 0u ? xv[xb + g] : xv[xb + 4u + g];',
              'vec4 xv4 = pass == 0u ? xs[g] : xs[4u + g];')

# Fused main.
m0 = s.index('void main() {')
main = r'''void main() {
    uint lane = gl_SubgroupInvocationID;
    uint sg = gl_SubgroupID;
    uint waves = gl_NumSubgroups;
    uint li = gl_LocalInvocationIndex;
    if (ty == 2u) {
        for (uint i = li; i < 256u; i += 256u) sgrid[i] = w[tab + 32u + i];
        for (uint i = li; i < 32u; i += 256u) sks[i] = w[tab + i];
        barrier();
    }
    uint eidx = gl_WorkGroupID.z;
    if (eidx >= n_exp) return;
    uint nblocks = in_dim >> 8u;
    uint nib = nblocks * 8u;
    uint blocksz = ty == 1u ? 82u : (ty == 2u ? 98u : (ty == 3u ? 110u : (ty == 4u ? 136u : 18u)));
    uint row_bytes = ty == 5u ? (in_dim >> 5u) * 18u : nblocks * blocksz;
    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint wave = wg * waves + sg;
    uint r = wave;
    if (r >= out_dim) return;
    uint wbase = woff(eidx);
    uint base_g = wbase + r * row_bytes;
    uint base_u = wbase + gate_b + r * row_bytes;
    float a0 = 0.0;
    float a1 = 0.0;
    if (ty == 2u) {
        for (uint ib = lane; ib < nib; ib += 32u) {
            vec2 d = iq3xxs_pair(base_g, base_u, ib);
            a0 += d.x;
            a1 += d.y;
        }
    } else {
        for (uint ib = lane; ib < nib; ib += 32u) {
            vec4 xs[8];
            uint xb = ib * 8u;
            for (uint i = 0u; i < 8u; i++) xs[i] = xv[xb + i];
            a0 += iq_block_dot_x(ty, base_g, ib, blocksz, xs);
            a1 += iq_block_dot_x(ty, base_u, ib, blocksz, xs);
        }
    }
    a0 = subgroupAdd(a0);
    a1 = subgroupAdd(a1);
    if (lane == 0u) {
        float s = a0 / (1.0 + exp(-a0));
        o[o_base + eidx * o_stride + r] = s * a1;
    }
}
'''
s = s[:m0] + main

# Header comment.
h0 = s.index('// Quantized GEMV')
h1 = s.index('layout(local_size_x = 256) in;')
hdr = '''// Fused routed-expert gate+up+SwiGLU for IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS /
// IQ4_NL (Qwen4 MoE): each wave computes gate row r and up row r of expert e
// from the [2*ff, hidden] fused cache matrix (up at +gate_b), shares the x
// slice, applies SiLU(gate)*up and writes X slot e row r directly.
// Grid: x = ceil(out_dim(ff)/8) waves, y = 1, z = n_exp; 256-thread WG
// (8 waves). Per-row dot math and reduction order match gemv_iq, so the
// output is bit-identical to gemv_iq_batch gate/up + silu_mul_multi.
'''
s = s[:h0] + hdr + s[h1:]
# Apply x binding comment tweak.
s = s.replace('// out[row] = dot(W row, x).', '// out = SiLU(dot(W gate row r, x)) * dot(W up row r, x).', 1)

out = root / 'shaders' / 'gemv_iq_gateup.comp'
out.write_text(s, encoding='utf-8', newline='\n')
print('wrote', out.name, len(s.splitlines()), 'lines')
