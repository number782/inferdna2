# One-off generator: derive batched expert GEMV shaders from the 1-expert ones.
# Keeps per-row math/lane mapping byte-identical; adds grid.z = expert with
# per-expert W base, X base/stride (vec4 units), O base/stride (float units).
import re

ROOT = r'S:\work\inf\shaders'

# ---- gemv_iq_batch.comp from gemv_iq.comp ----
s = open(ROOT + r'\gemv_iq.comp', encoding='utf-8').read()
old_push = '''layout(push_constant) uniform PC {
    uint w_byte_off;
    uint in_dim;
    uint out_dim;
    uint ty;   // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
};'''
new_push = '''layout(push_constant) uniform PC {
    uint w0; uint w1; uint w2; uint w3; uint w4; uint w5; uint w6; uint w7;
    uint in_dim;
    uint out_dim;
    uint ty;   // 1 = IQ2_S, 2 = IQ3_XXS, 3 = IQ3_S, 4 = IQ4_XS, 5 = IQ4_NL
    uint tab;
    uint x_base;    // expert 0 X offset (vec4 units into binding X)
    uint x_stride;  // per-expert X stride (vec4 units)
    uint o_base;    // expert 0 O offset (float units into binding O)
    uint o_stride;  // per-expert O stride (float units)
    uint n_exp;
};
uint woff(uint e) {
    return e == 0u ? w0 : (e == 1u ? w1 : (e == 2u ? w2 : (e == 3u ? w3 :
           (e == 4u ? w4 : (e == 5u ? w5 : (e == 6u ? w6 : w7))))));
}'''
assert old_push in s
s = s.replace(old_push, new_push, 1)
s = s.replace('float iq_block_dot(uint tty, uint base, uint ib, uint blocksz) {',
              'float iq_block_dot(uint tty, uint base, uint ib, uint blocksz, uint xb0) {', 1)
s = s.replace('vec2 iq3xxs_pair(uint base0, uint base1, uint ib) {',
              'vec2 iq3xxs_pair(uint base0, uint base1, uint ib, uint xb0) {', 1)
# All xv[] reads in the helper functions go through xb0.
assert 'xv[' in s
s = s.replace('xv[', 'xv[xb0 + ')
s = s.replace('vec4 xv[xb0 + ]', 'vec4 xv[]')
s = s.replace('iq_block_dot(ty, base, ib, blocksz)',
              'iq_block_dot(ty, base, ib, blocksz, xb0)')
s = s.replace('''            vec2 d = iq3xxs_pair(
                w_byte_off + row0 * row_bytes,
                w_byte_off + row1 * row_bytes,
                ib);''',
              '''            vec2 d = iq3xxs_pair(
                w_byte_off + row0 * row_bytes,
                w_byte_off + row1 * row_bytes,
                ib, xb0);''', 1)
s = s.replace('''void main() {
    uint lane = gl_SubgroupInvocationID;''',
              '''void main() {
    uint exp = gl_WorkGroupID.z;
    if (exp >= n_exp) return;
    uint lane = gl_SubgroupInvocationID;''', 1)
old_wave = '''    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint wave = wg * waves + sg;'''
new_wave = '''    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint wave = wg * waves + sg;
    uint w_byte_off = woff(exp);
    uint xb0 = x_base + exp * x_stride;
    uint ob = o_base + exp * o_stride;'''
assert old_wave in s
s = s.replace(old_wave, new_wave, 1)
s = s.replace('            o[row0] = a0;\n            if (row0 + 1u < out_dim) o[row0 + 1u] = a1;',
              '            o[ob + row0] = a0;\n            if (row0 + 1u < out_dim) o[ob + row0 + 1u] = a1;', 1)
s = s.replace('            o[row] = s;', '            o[ob + row] = s;', 1)
s = s.replace('    if (lane == 0u) o[row] = acc;', '    if (lane == 0u) o[ob + row] = acc;', 1)
hdr = '''#version 460
// Batched expert GEMV (IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL) for Qwen4
// MoE: same per-row math/lane mapping as gemv_iq, with grid.z = expert.
// Expert e reads W at woff(e), x at x_base + e*x_stride (vec4 units) and
// writes O at o_base + e*o_stride (float units). Bit-identical per row.
'''
# replace original header comment block (everything before layout(local_size_x))
i = s.index('layout(local_size_x')
s = hdr + s[i:]
open(ROOT + r'\gemv_iq_batch.comp', 'w', encoding='utf-8', newline='\n').write(s)
print('wrote gemv_iq_batch.comp', len(s.splitlines()), 'lines')

# ---- gemv_iq_extra_batch.comp from gemv_iq_extra.comp ----
s = open(ROOT + r'\gemv_iq_extra.comp', encoding='utf-8').read()
old_push = '''layout(push_constant) uniform PC {
    uint w_byte_off;
    uint in_dim;
    uint out_dim;
    uint ty;
};'''
new_push = '''layout(push_constant) uniform PC {
    uint w0; uint w1; uint w2; uint w3; uint w4; uint w5; uint w6; uint w7;
    uint in_dim;
    uint out_dim;
    uint ty;
    uint x_base;    // expert 0 X offset (vec4 units into binding X)
    uint x_stride;  // per-expert X stride (vec4 units)
    uint o_base;    // expert 0 O offset (float units into binding O)
    uint o_stride;  // per-expert O stride (float units)
    uint n_exp;
};
uint woff(uint e) {
    return e == 0u ? w0 : (e == 1u ? w1 : (e == 2u ? w2 : (e == 3u ? w3 :
           (e == 4u ? w4 : (e == 5u ? w5 : (e == 6u ? w6 : w7))))));
}'''
assert old_push in s
s = s.replace(old_push, new_push, 1)
s = s.replace('float extra_block_dot(uint tty, uint base, uint b, uint blocksz, uint grp) {',
              'float extra_block_dot(uint tty, uint base, uint b, uint blocksz, uint grp, uint xb0) {', 1)
# only xv[] uses are inside extra_block_dot
s = s.replace('xv[', 'xv[xb0 + ')
s = s.replace('vec4 xv[xb0 + ]', 'vec4 xv[]')
s = s.replace('extra_block_dot(ty, base, b, blocksz, grp)',
              'extra_block_dot(ty, base, b, blocksz, grp, xb0)')
old_main = '''void main() {
    uint lane = gl_SubgroupInvocationID;
    uint grp = lane & 7u;
    uint nblocks = in_dim >> 8u;
    uint blocksz = ty == 0u ? 66u : (ty == 1u ? 74u : 56u);
    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;'''
new_main = '''void main() {
    uint exp = gl_WorkGroupID.z;
    if (exp >= n_exp) return;
    uint lane = gl_SubgroupInvocationID;
    uint grp = lane & 7u;
    uint nblocks = in_dim >> 8u;
    uint blocksz = ty == 0u ? 66u : (ty == 1u ? 74u : 56u);
    uint wg = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint w_byte_off = woff(exp);
    uint xb0 = x_base + exp * x_stride;
    uint ob = o_base + exp * o_stride;'''
assert old_main in s
s = s.replace(old_main, new_main, 1)
s = s.replace('            o[row] = s;', '            o[ob + row] = s;', 1)
s = s.replace('    if (lane == 0u) o[row] = acc;', '    if (lane == 0u) o[ob + row] = acc;', 1)
hdr = '''#version 460
// Batched expert GEMV for the extra IQ types (IQ2_XXS / IQ2_XS / IQ1_M) used
// by Qwen4 MoE experts: same per-row math/lane mapping as gemv_iq_extra, with
// grid.z = expert. Expert e reads W at woff(e), x at x_base + e*x_stride
// (vec4 units) and writes O at o_base + e*o_stride (float units).
'''
i = s.index('#extension GL_KHR_shader_subgroup_basic')
s = hdr + s[i:]
open(ROOT + r'\gemv_iq_extra_batch.comp', 'w', encoding='utf-8', newline='\n').write(s)
print('wrote gemv_iq_extra_batch.comp', len(s.splitlines()), 'lines')
