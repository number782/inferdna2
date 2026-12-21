import os
S=r'shaders'
files={}
files['q35_conv.comp']='''#version 460
// Qwen3.5 Gated DeltaNet causal conv1d (kernel 4) over qkv channels + SiLU.
// Weight ssm_conv1d is f32 [k, conv_ch] (channel-major c*k + kk in the flat
// buffer); state is [layer][channel][k-1]; the current input is the last tap.
// Batched: QKV and Y are [count][conv_ch]; the state advances token by token
// within each channel's thread. Grid = conv_ch/256, local_size_x = 256.
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer W { float w[]; };
layout(set = 0, binding = 1) readonly buffer QKV { float qkv[]; };
layout(set = 0, binding = 2) buffer STATE { float state[]; };
layout(set = 0, binding = 3) writeonly buffer Y { float y[]; };
layout(push_constant) uniform PC {
    uint w_f32;
    uint state_off;
    uint conv_ch;
    uint k;
    uint count;
};
void main() {
    uint c = gl_GlobalInvocationID.x;
    if (c >= conv_ch) return;
    uint hist = state_off + c * (k - 1u);
    for (uint t = 0u; t < count; t++) {
        uint base = t * conv_ch;
        float acc = 0.0;
        for (uint kk = 0; kk < k; kk++) {
            float xv = (kk + 1u == k) ? qkv[base + c] : state[hist + kk];
            acc += w[w_f32 + c * k + kk] * xv;
        }
        for (uint kk = 0; kk + 1u < k; kk++) {
            float nxt = (kk + 2u == k) ? qkv[base + c] : state[hist + kk + 1u];
            state[hist + kk] = nxt;
        }
        y[base + c] = acc / (1.0 + exp(-acc));
    }
}
'''
files['q35_delta.comp']='''#version 460
// Qwen3.5 Gated DeltaNet per-token delta rule. One workgroup per V head
// (n_v_heads), 128 threads = head dim / state size (128). Each thread owns
// state row j and loops over the `count` tokens in the batch:
//   q,k L2-normalized per q head (128 dims, eps added to the squared sum)
//   beta = sigmoid(beta_raw); gate = softplus(alpha + dt_bias) * ssm_a
//   S[j,:] *= exp(gate); delta[j] = (v[j] - S[j,:].k) * beta; S[j,:] += delta[j] k
//   out[j] = (S[j,:].q) / sqrt(128)
// Y is [count][conv_ch]; ALPHA/BETA [count][n_v_heads]; OUT [count][value_dim].
// State layout [layer][v_head][j][i] = row-major 128x128.
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer W { float w[]; };
layout(set = 0, binding = 1) readonly buffer Y { float y[]; };
layout(set = 0, binding = 2) readonly buffer ALPHA { float alpha[]; };
layout(set = 0, binding = 3) readonly buffer BETA { float beta_raw[]; };
layout(set = 0, binding = 4) buffer STATE { float state[]; };
layout(set = 0, binding = 5) writeonly buffer OUT { float outv[]; };
layout(push_constant) uniform PC {
    uint state_off;
    uint dt_f32;
    uint a_f32;
    float eps;
    uint n_k_heads;
    uint n_v_heads;
    uint hd;
    uint count;
};
shared float sq[128];
shared float sk[128];
float softplus(float x) {
    return x > 20.0 ? x : log(1.0 + exp(x));
}
void main() {
    uint hv = gl_WorkGroupID.x;
    if (hv >= n_v_heads) return;
    uint j = gl_LocalInvocationID.x;
    uint hd = 128u;
    uint hk = hv % n_k_heads;
    uint qbase = hk * hd;
    uint kbase = n_k_heads * hd + hk * hd;
    uint vbase = 2u * n_k_heads * hd + hv * hd;
    uint y_stride = (2u * n_k_heads + n_v_heads) * hd;
    uint out_stride = n_v_heads * hd;
    uint sbase = state_off + hv * hd * hd;
    uint row = sbase + j * hd;
    for (uint t = 0u; t < count; t++) {
        uint yt = t * y_stride;
        float qj = y[yt + qbase + j];
        float kj = y[yt + kbase + j];
        sq[j] = qj * qj;
        sk[j] = kj * kj;
        barrier();
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (j < s) {
                sq[j] += sq[j + s];
                sk[j] += sk[j + s];
            }
            barrier();
        }
        float rq = inversesqrt(sq[0] + eps);
        float rk = inversesqrt(sk[0] + eps);
        float gate = softplus(alpha[t * n_v_heads + hv] + w[dt_f32 + hv]) * w[a_f32 + hv];
        float decay = exp(gate);
        float beta = 1.0 / (1.0 + exp(-beta_raw[t * n_v_heads + hv]));
        float vj = y[yt + vbase + j];
        float dot = 0.0;
        for (uint i = 0; i < hd; i++) {
            float r = state[row + i] * decay;
            state[row + i] = r;
            dot += r * (y[yt + kbase + i] * rk);
        }
        float delta = (vj - dot) * beta;
        float od = 0.0;
        for (uint i = 0; i < hd; i++) {
            float r = state[row + i] + delta * (y[yt + kbase + i] * rk);
            state[row + i] = r;
            od += r * (y[yt + qbase + i] * rq);
        }
        outv[t * out_stride + hv * hd + j] = od * inversesqrt(float(hd));
    }
}
'''
files['q35_gnorm.comp']='''#version 460
// Qwen3.5 Gated DeltaNet gated RMSNorm: per V head (128 dims),
//   out = rmsnorm(delta, eps) * ssm_norm * silu(z)
// Batched: IN and Z are [count][value_dim]; OUT [count][value_dim].
// One workgroup per V head, 128 threads; loops over the batch tokens.
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer IN { float inv[]; };
layout(set = 0, binding = 1) readonly buffer Z { float z[]; };
layout(set = 0, binding = 2) readonly buffer W { float w[]; };
layout(set = 0, binding = 3) writeonly buffer OUT { float outv[]; };
layout(push_constant) uniform PC {
    uint norm_f32;
    float eps;
    uint n_v_heads;
    uint hd;
    uint count;
};
shared float ss[128];
void main() {
    uint hv = gl_WorkGroupID.x;
    if (hv >= n_v_heads) return;
    uint j = gl_LocalInvocationID.x;
    uint hd = 128u;
    uint stride = n_v_heads * hd;
    uint base = hv * hd;
    for (uint t = 0u; t < count; t++) {
        uint tb = t * stride + base;
        float v = inv[tb + j];
        ss[j] = v * v;
        barrier();
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (j < s) ss[j] += ss[j + s];
            barrier();
        }
        float r = inversesqrt(ss[0] / float(hd) + eps);
        float zv = z[tb + j];
        float sil = zv / (1.0 + exp(-zv));
        outv[tb + j] = v * r * w[norm_f32 + j] * sil;
    }
}
'''
files['q35_qprep.comp']='''#version 460
// Qwen3.5 full-attention Q prep: for each head, RMSNorm the 256-dim Q part of
// the joint Q+gate projection (per-head layout q[256] then gate[256]), apply
// partial NEOX RoPE on the first 64 dims (pairs (j, j+32), theta^-2j/64), and
// store sigmoid(gate). Batched over `count` tokens: QG is [count][n_head*512],
// QN/GATE are [count][n_head*256]; token t uses position base_pos + t.
// Grid = n_heads, local_size_x = 32.
layout(local_size_x = 32) in;
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(set = 0, binding = 0) readonly buffer W { float w[]; };
layout(set = 0, binding = 1) readonly buffer QG { float qg[]; };
layout(set = 0, binding = 2) writeonly buffer QN { float qn[]; };
layout(set = 0, binding = 3) writeonly buffer GATE { float gate[]; };
layout(push_constant) uniform PC {
    uint qnorm_f32;
    float base_pos;
    float theta;
    float eps;
    uint n_heads;
    uint count;
};
void main() {
    uint h = gl_WorkGroupID.x;
    if (h >= n_heads) return;
    uint lane = gl_LocalInvocationID.x;
    for (uint t = 0u; t < count; t++) {
        uint qgbase = t * n_heads * 512u + h * 512u;
        uint obase = t * n_heads * 256u + h * 256u;
        float pos = base_pos + float(t);
        float v[8];
        float s = 0.0;
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            v[k] = qg[qgbase + idx];
            s += v[k] * v[k];
        }
        s = subgroupAdd(s);
        float r = inversesqrt(s / 256.0 + eps);
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            v[k] = v[k] * r * w[qnorm_f32 + idx];
        }
        // partial NeoX RoPE on dims 0..63: v[0] is dim lane, v[1] is dim lane+32.
        float inv = pow(theta, -2.0 * float(lane) / 64.0);
        float ang = pos * inv;
        float c = cos(ang);
        float sn = sin(ang);
        float a = v[0];
        float b = v[1];
        v[0] = a * c - b * sn;
        v[1] = b * c + a * sn;
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            qn[obase + idx] = v[k];
            gate[obase + idx] = 1.0 / (1.0 + exp(-qg[qgbase + 256u + idx]));
        }
    }
}
'''
files['q35_kprep.comp']='''#version 460
// Qwen3.5 full-attention K prep: per KV head RMSNorm (256) + partial NEOX RoPE
// on first 64 dims, written directly into the f32 KV cache. Batched over
// `count` tokens: KRAW is [count][n_kv*256]; token t is stored at
// kbase + t * n_kv * 256 + h * 256 and uses position base_pos + t.
// Grid = n_kv, local_size_x = 32.
layout(local_size_x = 32) in;
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(set = 0, binding = 0) readonly buffer W { float w[]; };
layout(set = 0, binding = 1) readonly buffer KRAW { float kraw[]; };
layout(set = 0, binding = 2) writeonly buffer KCACHE { float kc[]; };
layout(push_constant) uniform PC {
    uint knorm_f32;
    uint kbase;
    float base_pos;
    float theta;
    float eps;
    uint n_kv;
    uint count;
};
void main() {
    uint h = gl_WorkGroupID.x;
    if (h >= n_kv) return;
    uint lane = gl_LocalInvocationID.x;
    uint kv_stride = n_kv * 256u;
    for (uint t = 0u; t < count; t++) {
        uint krawbase = t * kv_stride + h * 256u;
        uint kcbase = kbase + t * kv_stride + h * 256u;
        float pos = base_pos + float(t);
        float v[8];
        float s = 0.0;
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            v[k] = kraw[krawbase + idx];
            s += v[k] * v[k];
        }
        s = subgroupAdd(s);
        float r = inversesqrt(s / 256.0 + eps);
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            v[k] = v[k] * r * w[knorm_f32 + idx];
        }
        float inv = pow(theta, -2.0 * float(lane) / 64.0);
        float ang = pos * inv;
        float c = cos(ang);
        float sn = sin(ang);
        float a = v[0];
        float b = v[1];
        v[0] = a * c - b * sn;
        v[1] = b * c + a * sn;
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            kc[kcbase + idx] = v[k];
        }
    }
}
'''
files['q35_vstore.comp']='''#version 460
// Copy count rows of n floats from src[t][i] to dst[dst_off + t*n + i].
// Used to store V into the qwen35 f32 KV cache (one or more batch tokens).
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer SRC { float src[]; };
layout(set = 0, binding = 1) writeonly buffer DST { float dst[]; };
layout(push_constant) uniform PC {
    uint dst_off;
    uint n;
    uint count;
};
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) {
        for (uint t = 0u; t < count; t++) {
            dst[dst_off + t * n + i] = src[t * n + i];
        }
    }
}
'''
files['q35_attn.comp']='''#version 460
// Qwen3.5 full attention decode: one workgroup per Q head (n_head), 32 lanes,
// each lane owns 8 of the 256 head dims (lane + 32*k). GQA maps q head h to kv
// head h/(n_head/n_kv). Two passes over the f32 KV cache (max, then
// exp/weighted sum). Applies the pre-sigmoided gate. Batched over `count`
// tokens: QN/GATE/OUT are [count][n_head*hd]; token t uses position base_pos+t
// and attends over 0..=base_pos+t.
layout(local_size_x = 32) in;
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(set = 0, binding = 0) readonly buffer QN { float qn[]; };
layout(set = 0, binding = 1) readonly buffer GATE { float gate[]; };
layout(set = 0, binding = 2) readonly buffer KCACHE { float kc[]; };
layout(set = 0, binding = 3) readonly buffer VCACHE { float vc[]; };
layout(set = 0, binding = 4) writeonly buffer OUT { float outv[]; };
layout(push_constant) uniform PC {
    uint n_head;
    uint n_kv;
    uint hd;
    float base_pos;
    uint kbase;
    float scale;
    uint count;
};
void main() {
    uint h = gl_WorkGroupID.x;
    if (h >= n_head) return;
    uint lane = gl_LocalInvocationID.x;
    uint kh = h / (n_head / n_kv);
    uint kv_stride = n_kv * hd;
    uint hoff = kh * hd;
    uint row_stride = n_head * hd;
    for (uint t = 0u; t < count; t++) {
        uint pos = uint(base_pos) + t;
        uint qbase = t * row_stride + h * hd;
        uint gbase = t * row_stride + h * hd;
        uint obase = t * row_stride + h * hd;
        float q[8];
        for (uint k = 0; k < 8u; k++) {
            q[k] = qn[qbase + lane + k * 32u];
        }
        uint ntok = pos + 1u;
        float mx = -1e30;
        for (uint j = 0; j < ntok; j++) {
            uint kb = kbase + j * kv_stride + hoff;
            float d = 0.0;
            for (uint k = 0; k < 8u; k++) {
                d += q[k] * kc[kb + lane + k * 32u];
            }
            d = subgroupAdd(d) * scale;
            mx = max(mx, d);
        }
        float se = 0.0;
        float acc[8];
        for (uint k = 0; k < 8u; k++) acc[k] = 0.0;
        for (uint j = 0; j < ntok; j++) {
            uint kb = kbase + j * kv_stride + hoff;
            float d = 0.0;
            for (uint k = 0; k < 8u; k++) {
                d += q[k] * kc[kb + lane + k * 32u];
            }
            d = subgroupAdd(d) * scale;
            float p = exp(d - mx);
            se += p;
            for (uint k = 0; k < 8u; k++) {
                acc[k] += p * vc[kb + lane + k * 32u];
            }
        }
        float inv = 1.0 / se;
        for (uint k = 0; k < 8u; k++) {
            uint idx = lane + k * 32u;
            outv[obase + idx] = acc[k] * inv * gate[gbase + idx];
        }
    }
}
'''
for n,c in files.items():
    open(os.path.join(S,n),'w',encoding='utf-8',newline='\n').write(c)
    print('wrote',n)
