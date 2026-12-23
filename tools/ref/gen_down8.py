# Generate shaders/gemv_iq_down8.comp from shaders/gemv_iq.comp.
# Batched routed-IQ down GEMV for small in_dim (nblocks <= 2, e.g. ff=512):
# 8 output rows per wave (two 16-lane halves x 4 rows), the x slice (8 vec4)
# loaded once per ib and reused for all 4 rows of the half (4x less x traffic
# and 4x fewer waves than the 2-row/wave small path). Per-row dot order and
# the 16-lane reduction order match gemv_iq's small path -> bit-identical.
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = (root / 'shaders' / 'gemv_iq.comp').read_text(encoding='utf-8')

pc0 = src.index('layout(push_constant) uniform PC {')
pc1 = src.index('};', pc0) + 2
new_pc = '''layout(push_constant) uniform PC {
    uint w0; uint w1; uint w2; uint w3; uint w4; uint w5; uint w6; uint w7;
    uint in_dim;
    uint out_dim;
    uint ty;       // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
    uint x_base;   // expert 0 X offset (vec4 units into binding X)
    uint x_stride; // per-expert X stride (vec4 units)
    uint o_base;   // expert 0 O offset (float units into binding O)
    uint o_stride; // per-expert O stride (float units)
    uint n_exp;
};'''
s = src[:pc0] + new_pc + src[pc1:]

anchor = '};\nshared float sdata[256];'
assert anchor in s
s = s.replace(anchor, '''};
uint woff(uint e) {
    return e == 0u ? w0 : (e == 1u ? w1 : (e == 2u ? w2 : (e == 3u ? w3 :
           (e == 4u ? w4 : (e == 5u ? w5 : (e == 6u ? w6 : w7))))));
}
shared float sdata[1024];''', 1)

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

# Drop the pair helper (unused here; iq_block_dot_x covers IQ3_XXS).
p0 = s.index('// Two IQ3_XXS rows at once')
p1 = s.index('void main() {')
s = s[:p0] + s[p1:]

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
    uint rbase = wave * 8u;
    uint hlf = lane >> 4u;
    uint ib0 = lane & 15u;
    uint wbase = woff(eidx);
    uint xebase = x_base + eidx * x_stride;
    float acc0 = 0.0;
    float acc1 = 0.0;
    float acc2 = 0.0;
    float acc3 = 0.0;
    for (uint ib = ib0; ib < nib; ib += 16u) {
        vec4 xs[8];
        uint xb = xebase + ib * 8u;
        for (uint i = 0u; i < 8u; i++) xs[i] = xv[xb + i];
        for (uint j = 0u; j < 4u; j++) {
            uint r = rbase + hlf * 4u + j;
            if (r < out_dim) {
                float d = iq_block_dot_x(ty, wbase + r * row_bytes, ib, blocksz, xs);
                if (j == 0u) acc0 += d;
                else if (j == 1u) acc1 += d;
                else if (j == 2u) acc2 += d;
                else acc3 += d;
            }
        }
    }
    uint sb = sg * 128u + hlf * 64u + ib0;
    sdata[sb] = acc0;
    sdata[sb + 16u] = acc1;
    sdata[sb + 32u] = acc2;
    sdata[sb + 48u] = acc3;
    barrier();
    if (lane < 8u) {
        float s = 0.0;
        for (uint i = 0u; i < 16u; i++) s += sdata[sg * 128u + lane * 16u + i];
        uint r = rbase + lane;
        if (r < out_dim) o[o_base + eidx * o_stride + r] = s;
    }
}
'''
s = s[:m0] + main

h0 = s.index('// Quantized GEMV')
h1 = s.index('layout(local_size_x = 256) in;')
hdr = '''// Batched routed-IQ down GEMV for small in_dim (nblocks <= 2; Qwen4 MoE
// down in=ff=512): 8 rows per wave (two 16-lane halves x 4 rows); each lane's
// x slice (8 vec4 per ib) is loaded once and reused for 4 rows, 4x less x
// traffic and 4x fewer waves than the 2-row small path. Per-row dot and
// 16-lane reduction order match gemv_iq's small path -> bit-identical.
// Push 17 u32: w0..w7, in_dim, out_dim, ty, tab, x_base, x_stride, o_base,
// o_stride, n_exp. Grid: x = ceil(out_dim / 64) (local 256 = 8 waves x 8
// rows), y = 1, z = n_exp.
'''
s = s[:h0] + hdr + s[h1:]
s = s.replace('// out[row] = dot(W row, x). Lookup tables are in the W buffer at word offset', '// Lookup tables are in the W buffer at word offset', 1)

out = root / 'shaders' / 'gemv_iq_down8.comp'
out.write_text(s, encoding='utf-8', newline='\n')
print('wrote', out.name, len(s.splitlines()), 'lines')
