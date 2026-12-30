//! Kernel handles for the M2 forward pass: decode GEMV, batched GEMM, RMSNorm, RoPE,
//! paged KV store (f16/q8), prefill + split-K decode attention, reduce, SiLU-mul, add.

use inferdna2_vulkan::{Kernel, Vulkan, shaders};

pub struct FwdKernels {
    /// bindings: in, weight, out; local 256; push 28
    pub rmsnorm: Kernel,
    /// binding: x; local 32; push 20 (n_heads, head_dim, base_pos, theta, n_tokens)
    pub rope: Kernel,
    /// NORM-style RoPE (interleaved pairs, ERNIE-4.5): bindings x; local 32; push 36
    pub rope_norm: Kernel,
    /// bindings: x, y; local 64; push 4
    pub add: Kernel,
    /// bindings: gate, up, out; local 64; push 4
    pub silu_mul: Kernel,
    /// bindings: weights, x, out; local 32, wave32; push 12
    pub gemv_q4k: Kernel,
    pub gemv_q6k: Kernel,
    /// Q8_0 GEMV (round 22: attn_k in MoE IQ3_XXS recipes).
    pub gemv_q8k0: Kernel,
    pub gemm_q8_0_n64: Kernel,
    /// Q5_K GEMV (IQ3_XXS recipe token embeddings / tied lm_head), wave32/row.
    pub gemv_q5k: Kernel,
    /// IQ2_S / IQ3_XXS / IQ3_S GEMV; push adds ty + table word offset.
    pub gemv_iq: Kernel,
    /// IQ3_XXS on the Muse GPU layers' SoA-repacked rows (same 98 B/block,
    /// dword-aligned qs/gas; 256-thread WG).
    pub gemv_iq3_soa: Kernel,
    /// Batched expert GEMV (grid z = expert) for Qwen4 MoE routed experts;
    /// same per-row math as `gemv_iq` / `gemv_iq_extra`.
    pub gemv_iq_batch: Kernel,
    pub gemv_iq_extra_batch: Kernel,
    /// Fused Qwen4 gate+up+SwiGLU (routed IQ experts, large in_dim): grid z =
    /// expert, wave = gate row r + up row r, writes X slot; 16 u32 push.
    pub gemv_iq_gateup: Kernel,
    /// Fused Qwen4 shared-expert gate+up+SwiGLU (Q8_0, large in_dim): one
    /// wave per row, writes X slot 8; push g_off, u_off, in_dim, out_dim.
    pub gemv_q8_gateup: Kernel,
    /// Batched routed-IQ down GEMV for small in_dim (<=512): 8 rows/wave,
    /// x slice shared across 4 rows per 16-lane half; 17 u32 push.
    pub gemv_iq_down8: Kernel,
    /// GPU-decided MoE: router top-8 + expert-cache LRU select -> per-layer
    /// meta (gate/down offsets, ids, slots, miss mask, ws).
    pub moe_select: Kernel,
    /// Device-side cache fill for missed experts (arena -> cache slots).
    pub moe_cache_copy: Kernel,
    /// Reduction reading n_used/ws from meta.
    pub moe_reduce_mix_dev: Kernel,
    /// Device-decided variants (w_offs/n_used from meta; grid z = 8).
    pub gemv_iq_gateup_dev: Kernel,
    pub gemv_iq_down8_dev: Kernel,
    pub gemv_iq_extra_batch_dev: Kernel,
    /// Device-decided Q6_K MoE variants (non-IQ packs such as UD-Q6_K_XL):
    /// fused gate+up+SwiGLU (4 bindings, 6 u32 push) and down accumulation
    /// (4 bindings, 7 u32 push), both reading per-layer meta; grid z = 8.
    pub gemv_q6k_gateup_dev: Kernel,
    pub gemv_q6k_down_dev: Kernel,
    /// QSA attention on GPU (round 107): prep (norms/RoPE/pool/history),
    /// indexer top-k pool selection, GQA attention over selected cells.
    pub qsa_prep: Kernel,
    pub qsa_select: Kernel,
    /// Tiled QSA indexer scoring + radix top-k selection (round 124): score
    /// writes ordered f32 keys (one thread per pool), topk runs 4-pass 8-bit
    /// MSD radix select over them.
    pub qsa_select_score: Kernel,
    pub qsa_select_topk: Kernel,
    pub qsa_attend: Kernel,
    /// Split-K QSA attention (round 122): partials per (head, split) + merge;
    /// q8_0 history, replaces qsa_attend when n_sel is large enough.
    pub qsa_attend_split: Kernel,
    pub qsa_attend_merge: Kernel,
    /// Row-oriented multi-head split-K QSA attention (round 126 prototype):
    /// one WG per (KV head, split) with 8 wave32 subgroups (one per query
    /// head); K/V q8 rows for the KV head staged in shared per 32-cell chunk
    /// and shared by all 8 heads; partials + merge.
    pub qsa_attend_rows: Kernel,
    pub qsa_attend_rows_merge: Kernel,
    /// f16 packed-half2 K/V history variants (round 108; selectable with
    /// `INF_QWEN4_QSA_KV=f16`; q8_0 is the default from round 109).
    pub qsa_prep_f16: Kernel,
    pub qsa_attend_f16: Kernel,
    /// Long-context GQA-shared QSA attention (round 110): one WG per KV head,
    /// 8 query heads sharing K/V, q8_0 history, online softmax.
    pub qsa_attend_gqa: Kernel,
    /// 4 output rows per wave32 (shared x vec4 loads, 4x fewer waves);
    /// bitwise identical per row to gemv_q4k.
    pub gemv_q4k_r4: Kernel,
    /// Q5_K GEMV, 4 rows/wave with flattened (row, block) slots.
    pub gemv_q5k_r4: Kernel,
    /// Q6_K GEMV, 2 rows/wave with flattened (row, block) slots.
    pub gemv_q6k_r2: Kernel,
    /// Round 136 int8-dot GEMVs (Qwen35 dense decode): 16 rows per 128-thread
    /// workgroup (4 waves x 4 rows), x quantized per 32 values (per 16 for
    /// Q6_K) into LDS once per WG, weights decoded on the fly to packed int8
    /// words and dotted with dotPacked4x8AccSatEXT. Bindings W/X/O, push 12
    /// (w_byte_off, in_dim, out_dim) -- same layout as the f32 GEMV kernels.
    pub gemv_i8_q5k: Kernel,
    pub gemv_i8_q4k: Kernel,
    pub gemv_i8_q6k: Kernel,
    pub gemv_i8_q8k0: Kernel,
    /// Round 137 fused FFN gate+up+SiLU int8 GEMV (Q5_K/Q6_K/Q4_K): bindings
    /// W/X/O(=gu), push 24 (gate_off, up_off, in_dim, out_dim, out_dim, 0);
    /// 16 gate rows + the same 16 up rows per 128-thread WG, shared X chunks,
    /// epilogue writes `silu(gate)*up` directly.
    pub gemv_i8_ffn_q5k: Kernel,
    pub gemv_i8_ffn_q6k: Kernel,
    pub gemv_i8_ffn_q4k: Kernel,
    /// Round 137 dual-row int8 GEMV (both matrices Q6_K): bindings W/X/OA/OB,
    /// push 24 (a_off, b_off, in_dim, out_a, out_b, row_b_off); 16 A rows and
    /// 16 B rows per WG share the X quant/LDS chunks (head 2-row and GDN qkv+z).
    pub gemv_i8_dual_q6q6: Kernel,
    /// bindings: weights, out; local 32; push 12 (w_byte_off, out_off, n)
    pub deq_q4k: Kernel,
    pub deq_q6k: Kernel,
    /// Round 138: Q6_K row dequant with token id from a dynamic buffer
    /// (cached decode command buffer): W, O, DYN; push 16.
    pub deq_q6k_dyn: Kernel,
    /// Q5_K row dequant (embedding lookup): push 16 (w_byte_off, out_off, n, tab)
    pub deq_q5k: Kernel,
    /// IQ2_S / IQ3_XXS / IQ3_S row dequant: push 20 (..., ty, tab)
    pub deq_iq: Kernel,
    /// bindings: weights, X, out; local 256; push 16 (w_byte_off, in_dim, out_dim, m)
    pub gemm_q4k: Kernel,
    pub gemm_q5k: Kernel,
    /// Q5_K 16x64 tile with word loads (round 23): push 16
    pub gemm_q5k_n64: Kernel,
    pub gemm_q6k: Kernel,
    /// Q8_0 16x32 tile (round 22): push 16
    pub gemm_q8k0: Kernel,
    /// Q8_0 16x64 tile with word loads (round 23): push 16
    pub gemm_q8k0_n64: Kernel,
    /// IQ2_S / IQ3_XXS / IQ3_S 16x32 tile: push 24 (..., ty, tab), local 128
    pub gemm_iq: Kernel,
    /// IQ2_S / IQ3_XXS / IQ3_S 16x64 tile with word loads (round 23): push 24
    pub gemm_iq_n64: Kernel,
    /// Type-specialized 16x64 IQ tiles (generated from gemm_iq_n64.comp).
    pub gemm_iq2s_n64: Kernel,
    pub gemm_iq3x_n64: Kernel,
    pub gemm_iq3s_n64: Kernel,
    /// IQ4_XS 16x64 tile (round 23): push 24
    pub gemm_iq4xs_n64: Kernel,
    /// IQ4_NL 16x64 tile (round 23): push 24
    pub gemm_iq4nl_n64: Kernel,
    /// 16 tokens x 64 outputs (4 tokens x 2 rows/thread): halves W/dequant per FMA.
    pub gemm_q4k_n64: Kernel,
    /// Round 136 int8-dot GEMMs (Qwen35 dense prefill): 16 tokens x 128 rows
    /// per 128-thread WG, X quantized per 32 values to int8 in LDS, weights
    /// decoded on the fly to packed int8 words (dotPacked4x8AccSatEXT);
    /// bindings weights/X/out, push 16 (w_byte_off, in_dim, out_dim, m).
    pub gemm_i8_q5k: Kernel,
    pub gemm_i8_q6k: Kernel,
    pub gemm_i8_q4k: Kernel,
    pub gemm_i8_q8k0: Kernel,
    /// Round 138 R=2 int8-dot GEMMs (Qwen35 dense prefill): 16 tokens x 256
    /// rows per 128-thread WG; thread = 2 rows (r, r+128), 32 f32 accumulators;
    /// each xq4/xsx/xsum LDS load is shared by both rows. Per-row arithmetic is
    /// identical to the R=1 kernels (bitwise same output). Bindings
    /// weights/X/out, push 16 (w_byte_off, in_dim, out_dim, m).
    pub gemm_i8_r2_q5k: Kernel,
    pub gemm_i8_r2_q6k: Kernel,
    pub gemm_i8_r2_q4k: Kernel,
    pub gemm_i8_r2_q8k0: Kernel,
    /// Round 138 small-m int8-dot GEMMs (Qwen35 dense prefill m_tokens < 16):
    /// R=1 16x128 tile with each token's dot/fma block guarded by the uniform
    /// condition (tokbase + t < m_tokens), skipping inactive token lanes.
    /// Per-row arithmetic identical to the R=1 kernels (bitwise same output).
    /// Bindings weights/X/out, push 16 (w_byte_off, in_dim, out_dim, m).
    pub gemm_i8_sm_q5k: Kernel,
    pub gemm_i8_sm_q6k: Kernel,
    pub gemm_i8_sm_q4k: Kernel,
    pub gemm_i8_sm_q8k0: Kernel,
    /// Round 138 pp5 token-split small-m int8 GEMMs (m_tokens < 16): one
    /// thread = (1 row, 1 token); 128-thread WG = R=128/m rows x m tokens
    /// (row_local = tid/m, tg = tid % m; lanes of one row are adjacent and
    /// broadcast the weight load). Per (row, token) decode/dot/fma order is
    /// identical to R1/SM -> bitwise same output. Bindings weights/X/out,
    /// push 16 (w_byte_off, in_dim, out_dim, m). Grid gy = ceil(out/(128/m)).
    pub gemm_i8_sm_t_q5k: Kernel,
    pub gemm_i8_sm_t_q6k: Kernel,
    pub gemm_i8_sm_t_q4k: Kernel,
    pub gemm_i8_sm_t_q8k0: Kernel,
    /// Round 138 pp5 rows-per-WG small-m int8 GEMMs (m_tokens < 16): the SM
    /// kernel with local_size_x = ROWS (64/32/16), row = gy*ROWS + tid, and
    /// the X-quant stage looping over active tokens only. Bitwise identical
    /// to R1/SM. Bindings weights/X/out, push 16; grid gy = ceil(out/ROWS).
    pub gemm_i8_sm_r64_q5k: Kernel,
    pub gemm_i8_sm_r64_q6k: Kernel,
    pub gemm_i8_sm_r64_q4k: Kernel,
    pub gemm_i8_sm_r64_q8k0: Kernel,
    pub gemm_i8_sm_r32_q5k: Kernel,
    pub gemm_i8_sm_r32_q6k: Kernel,
    pub gemm_i8_sm_r32_q4k: Kernel,
    pub gemm_i8_sm_r32_q8k0: Kernel,
    pub gemm_i8_sm_r16_q5k: Kernel,
    pub gemm_i8_sm_r16_q6k: Kernel,
    pub gemm_i8_sm_r16_q4k: Kernel,
    pub gemm_i8_sm_r16_q8k0: Kernel,
    /// Round 138 pp5 token-split small-m int8 GEMMs with 16B-aligned uvec4
    /// weight loads for the two quant types whose SM/T kernels use scalar u32
    /// loads. Q8_0: per 34-B pair of blocks, 5 aligned uvec4s cover the 17
    /// words (words selected by compile-time component). Q6_K: 15 aligned
    /// uvec4 loads + shift extraction of the 53-word stream; rows are mapped
    /// by residue class (row = gx + 4*slot, gx in 0..3) so the 2-byte row
    /// alignment (d = start & 15) is wave-uniform and the 8-way extraction
    /// branch does not diverge. Per (row, token) arithmetic is identical to
    /// R1/SM -> bitwise same output. Bindings weights/X/out, push 16.
    /// Grid: Q8_0 gx=1, gy=ceil(out/(128/m)); Q6_K gx=4,
    /// gy=ceil(ceil(out/4)/(128/m)).
    pub gemm_i8_sm_v_q6k: Kernel,
    pub gemm_i8_sm_v_q8k0: Kernel,
    /// bindings: src, kv, block_table; local 32; push 24
    pub kv_store_f16: Kernel,
    pub kv_store_q8: Kernel,
    pub kv_store_q4: Kernel,
    /// bindings: q, k, v, block_table, out; local 32, wave32; push 32
    pub attn_prefill_f16: Kernel,
    pub attn_prefill_q8: Kernel,
    pub attn_prefill_q4: Kernel,
    /// GQA-shared q8 prefill attention: 4 q-heads per WG, head_dim=128, K/V
    /// loaded once per kv head per pos; grid.x = n_kv_heads * ceil(ratio/4).
    pub attn_prefill_gqa_q8: Kernel,
    /// bindings: q, k, v, block_table, partial, out; local 32, wave32; push 32
    pub attn_decode_f16: Kernel,
    pub attn_decode_q8: Kernel,
    pub attn_decode_q4: Kernel,
    /// bindings: partial, out; local 32; push 16
    pub attn_reduce: Kernel,
    /// bindings: W(f32), x, out; local 32, wave32; push 12 (router / F32 matrices)
    pub gemv_f32: Kernel,
    /// bindings: W(Q4_K), x, out(readwrite); local 32, wave32; push 12; out += W.x
    pub gemv_add_q4k: Kernel,
    /// 4 output rows per wave32 residual-add GEMV (o projection).
    pub gemv_add_q4k_r4: Kernel,
    /// bindings: W(f32 norms), Q, K; local 32, wave32; push 32; fused per-head RMSNorm+RoPE
    pub qk_norm_rope: Kernel,
    /// bindings: K src, V src, K cache, V cache, block table; local 32; push 24
    pub kv_store_both_f16: Kernel,
    pub kv_store_both_q8: Kernel,
    pub kv_store_both_q4: Kernel,
    /// bindings: part, x; local 64; push 8 (k, n)
    pub moe_reduce_residual: Kernel,
    /// bindings: W(slots), x, h; local 32, wave32; push 72 (goff[8], uoff[8], in_dim, out_dim); grid (out, k)
    pub moe_gate_up_q4k: Kernel,
    pub moe_gate_up_q6k: Kernel,
    /// IQ3_XXS MoE decode gate+up+SiLU (push 76: goff[8],uoff[8],in,out,tab)
    pub moe_gate_up_iq: Kernel,
    /// bindings: W(slots), h, part; local 32, wave32; push 72 (woff[8], scale[8], in_dim, out_dim); grid (out, k)
    pub moe_down_q4k: Kernel,
    pub moe_down_q6k: Kernel,
    /// IQ3_XXS MoE decode down (push 76: woff[8],scale[8],in,out,tab)
    pub moe_down_iq: Kernel,
    /// 2 output rows per wave32 WG for K=768 (3 blocks): 24/32 lanes active
    /// vs 12/32 in the one-row kernel, half the WGs.
    pub moe_down_q6k_2r: Kernel,
    /// binding: out; local 64; push 4
    pub zero_f32: Kernel,
    /// bindings: W(f32), X, out; local 256; push 16 (w_off_f32, in_dim, out_dim, m)
    pub gemm_f32: Kernel,
    /// bindings: W(slots), X(group rows), out; local 256; push 16; 4x64 tile
    pub moe_group_gemm_q4k: Kernel,
    pub moe_group_gemm_q6k: Kernel,
    /// 16-token x 32-output tile (128 threads, 4 tokens/thread, 16 KB X LDS):
    /// used for groups with count >= threshold to halve W dequant work per FMA.
    pub moe_group_gemm_q4k_16t: Kernel,
    pub moe_group_gemm_q6k_16t: Kernel,
    /// 16 tokens x 64 outputs Q4_K grouped tile (4 tokens x 2 rows/thread):
    /// 0.5 X-LDS/FMA (vs 1.0 in 16x32), same W/dequant per FMA as 16t.
    pub moe_group_gemm_q4k_n64: Kernel,
    /// 16 tokens x 64 outputs Q6_K grouped tile (4 tokens x 2 rows/thread,
    /// 32 accumulators; X-LDS/FMA 0.5 vs 1.0).
    pub moe_group_gemm_q6k_n64: Kernel,
    /// bindings: X, IDX, out; local 256; push 12 (row_len, count, idx_off)
    pub gather_rows: Kernel,
    /// bindings: G, IDX, W(f32), X(readwrite); local 256; push 16 (row_len, count, idx_off, w_off)
    pub moe_group_accum: Kernel,
    /// Grouped IQ2_S gate+up+SiLU: W(expert_buf), X(bxn), TM(tile meta),
    /// PT(pair token), O(pair acts); local 32, wave32; push 16
    pub moe_group_gate_up_iq: Kernel,
    /// Grouped IQ3_XXS/IQ4_XS down: W(expert_buf), A(pair acts), TM,
    /// PW(pair weights), O(pair down); local 32, wave32; push 20
    pub moe_group_down_iq: Kernel,
    /// Grouped MoE reduce: D(pair down), TP(token->pair), X(readwrite);
    /// local 64; push 8
    pub moe_group_reduce: Kernel,
    /// qwen35 full-attention Q prep: W, QG, QN, GATE; local 32, wave32; push 24
    pub q35_qprep: Kernel,
    /// qwen35 full-attention K prep + cache store: W, KRAW, KCACHE; local 32, wave32; push 28
    pub q35_kprep: Kernel,
    /// qwen35 V cache copy: VRAW, VCACHE; local 64; push 12
    pub q35_vstore: Kernel,
    /// qwen35 full attention decode: QN, GATE, KCACHE, VCACHE, OUT; local 32, wave32; push 28
    pub q35_attn: Kernel,
    /// Round 138 dynamic-pos attention for the cached decode command buffer:
    /// QN, GATE, KCACHE, VCACHE, OUT, DYN(pos); local 32; push 28
    /// (n_head, n_kv, hd, slot_base, kv_n, scale, count).
    pub q35_attn_dyn: Kernel,
    /// qwen35 Gated DeltaNet conv1d: W, QKV, STATE, Y; local 256; push 20
    pub q35_conv: Kernel,
    /// q35_conv + per-token state checkpoint: W, QKV, STATE, Y, CKPT; push 28
    pub q35_conv_ck: Kernel,
    /// qwen35 Gated DeltaNet delta rule: W, Y, ALPHA, BETA, STATE, OUT; local 128; push 32
    pub q35_delta: Kernel,
    /// q35_delta + per-token state checkpoint: W, Y, ALPHA, BETA, STATE, OUT, CKPT; push 40
    pub q35_delta_ck: Kernel,
    /// restore transposed q35 delta checkpoint into state: CKPT, STATE; local 128; push 16
    pub q35_delta_restore: Kernel,
    /// qwen35 Gated DeltaNet gated RMSNorm: IN, Z, W, OUT; local 128; push 20
    pub q35_gnorm: Kernel,
    /// Round 138 Qwen35-only token-parallel variants (grid y = token index)
    /// and register-resident delta. The base q35_* kernels above keep their
    /// original serial-count contracts for Qwen35MoE / Qwen4 GDN consumers.
    /// q35_qprep_tp: W, QG, QN, GATE; local 32; push 24; grid [n_head, count]
    pub q35_qprep_tp: Kernel,
    /// q35_kprep_tp: W, KRAW, KCACHE; local 32; push 28; grid [n_kv, count]
    pub q35_kprep_tp: Kernel,
    /// q35_vstore_tp: SRC, DST; flat copy; local 256; push 12; grid [ceil(n*count/256)]
    pub q35_vstore_tp: Kernel,
    /// q35_attn_tp: QN, GATE, KCACHE, VCACHE, OUT; local 32; push 28; grid [n_head, count]
    pub q35_attn_tp: Kernel,
    /// q35_conv_tp: two-phase token-parallel conv; W, QKV, STATE, Y; local 256; push 24
    pub q35_conv_tp: Kernel,
    /// q35_delta_reg: register-resident state delta; W, Y, ALPHA, BETA, STATE, OUT; push 32
    pub q35_delta_reg: Kernel,
    /// q35_gnorm_tp: IN, Z, W, OUT; local 128; push 20; grid [n_v_heads, count]
    pub q35_gnorm_tp: Kernel,
    /// Round 138 greedy argmax over full logits: bindings L4(vec4 logits),
    /// L1(float logits, same buffer), OUT(token id, max bits); local 256; push 8
    pub q35_argmax: Kernel,
    /// Round 138 small f32 alpha/beta projection: W, X, O; local 256 (8 warps x
    /// 4 output rows), wave32; grid [m]; push 16 (w_off_f32, in_dim, out_dim, m)
    pub q35_abgemm: Kernel,
    /// Round 138 bitwise-exact small f32 alpha/beta projection (one thread per
    /// (token, out row), sequential k like gemm_f32): W, X, O; local 256; push 16
    pub q35_abgemm_seq: Kernel,
    /// Round 138 dense-batch 4-elem-per-thread silu_mul (bitwise): G, U, O; local 256; push 4
    pub q35_silu_mul4: Kernel,
    /// r136 serial-token delta (bitwise fallback; INF_Q35_OLDK=delta), push 32
    pub q35_delta_r136: Kernel,
    /// r136 serial-token conv (bitwise fallback; INF_Q35_OLDK=conv), push 20
    pub q35_conv_r136: Kernel,
    /// Round 136 fused residual add + RMSNorm: X += P (in place), O = rmsnorm(X)*W.
    /// Bindings x, p, weights, out; push 16 (n, w_off, eps, pad); 1 WG of 256.
    pub q35_rmsnorm_add: Kernel,
    /// Round 137 fused GDN delta + gated RMSNorm (single-token decode):
    /// bindings W (weights: dt/a/norm), Y, ALPHA, BETA, STATE, Z, OUT; local 32
    /// (one wave per V head); push 32 (state_off, dt_f32, a_f32, eps, n_k_heads,
    /// n_v_heads, norm_f32, pad).
    pub q35_delta_gnorm_fast: Kernel,
    /// Round 138 exact fused GDN delta + gated RMSNorm (single-token decode):
    /// q35_delta.comp followed by q35_gnorm.comp verbatim (128 threads/V head);
    /// same 7 bindings and push layout as q35_delta_gnorm_fast.
    pub q35_delta_gnorm: Kernel,
    /// Round 137 fused GDN alpha/beta F32 GEMV + conv1d + SiLU (decode):
    /// bindings W, X(xn), OA(alpha), OB(beta), QKV, STATE(conv), Y(conv_y);
    /// local 256; push 40 (w_off_a, w_off_b, in_dim, out_dim, conv_w_f32,
    /// conv_state_off, conv_ch, k, 0, 0).
    pub q35_ab_conv: Kernel,
    /// Round 137 fused full-attention qprep + kprep + vstore (decode):
    /// bindings W, QG, QN, GATE, KRAW, KCACHE, VRAW, VCACHE; local 32; push 40
    /// (qnorm_f32, knorm_f32, base_pos, theta, eps, n_heads, n_kv, kbase, kv_n, 0).
    pub q35_qkv_prep: Kernel,
    /// Round 138 dynamic-pos qkv prep for the cached decode command buffer:
    /// q35_qkv_prep bindings + DYN(pos) as binding 8; push 40
    /// (qnorm_f32, knorm_f32, theta, eps, n_heads, n_kv, slot_base, kv_n, 0, 0).
    pub q35_qkv_prep_dyn: Kernel,
    /// qwen35moe shared-expert gated residual add: W(f32), XN, FFN, X; local 256; push 8
    pub q35_shexp_add: Kernel,
    /// BF16 GEMV: W(bf16 bytes), X(f32), O; wave32 per row; push 12
    pub gemv_bf16: Kernel,
    /// BF16 row dequant: W(bf16 bytes), O(f32); local 64; push 12
    pub deq_bf16: Kernel,
    /// GEMV for IQ2_XXS/IQ2_XS/IQ1_M with packed extra tables: W,X,O,T; wave32/row; push 16
    pub gemv_iq_extra: Kernel,
    /// qwen4exp mHC read norm: X(float), W(float gamma), O; push 12 (hidden,hc,eps)
    pub mhc_norm: Kernel,
    /// qwen4exp mHC fused lo/inject split: P, LO, INJ; push 12 (rank,hc,inv_hc)
    pub mhc_lo: Kernel,
    /// qwen4exp mHC gated mean: XN, GATE, OUT; push 8 (hidden,hc)
    pub mhc_mixed: Kernel,
    /// qwen4exp mHC combine: RES(in-out), BLK, INJ; push 8 (hidden,hc)
    pub mhc_combine: Kernel,
    /// qwen4exp PLE gate: K,Q,G; local 256 WG/stream; push 12 (hidden,hc,inv_sqrt)
    pub ple_gate: Kernel,
    /// qwen4exp PLE gated value grouped norm: VALUE,GATE,GAMMA,OUT; push 12
    pub ple_norm_gated: Kernel,
    /// qwen4exp PLE conv+SiLU+history+residual add: 6 bindings; push 20
    pub ple_conv_add: Kernel,
    /// qwen4exp QSA lightning-indexer scores: Q,K,MASK,O; wave32/key; push 16
    pub qsa_score: Kernel,
    /// qwen4exp MoE 9-way SiLU*mul: O(gate/up slots 0..17), X(out slots 0..8);
    /// grid [ff/64, 9, 1]; push 4 (ff)
    pub silu_mul_multi: Kernel,
    /// qwen4exp MoE reduce+shared gate: D(down slots), X(mixed), GV(gate),
    /// OUT; local 256; push 44 (hidden, n_used, goff, ws[8])
    pub moe_reduce_mix: Kernel,
    /// qwen4exp GDN gated RMSNorm with sigmoid(z) gate: IN,Z,W,OUT; push 20
    pub q4_gnorm: Kernel,
    /// q35_delta + q4_gnorm fused for Qwen4: W, Y, ALPHA, BETA, STATE, OUT
    /// (gn), Z (gdn_qkvz at conv_ch); push 36 B.
    pub q4_delta_gnorm: Kernel,
    /// fused MoE gate+up+SiLU for Q3_K experts (one token): W(stage uint[]), X(vec4), H; local 32; push 72
    pub moe_gate_up_q3k: Kernel,
    /// fused MoE down+router scale for Q3_K experts (one token): W(stage uint[]), H, P; local 32; push 72
    pub moe_down_q3k: Kernel,
    /// Muse-Glimmer Q/K/V prep for GPU attention: Q,K,V,QW,KW,KC,VC,RP,KO,VO;
    /// wave32; push 32
    pub muse_qkprep: Kernel,
    /// Muse-Glimmer causal GQA/SWA attention over VRAM KV: Q,GATE,KC,VC,O;
    /// wave32; push 28
    pub muse_attn: Kernel,
}

impl FwdKernels {
    pub fn new(vk: &Vulkan) -> Result<Self, String> {
        Ok(Self {
            rmsnorm: vk.create_kernel(shaders::RMSNORM, None, 3, 28)?,
            rope: vk.create_kernel(shaders::ROPE, None, 1, 36)?,
            rope_norm: vk.create_kernel(shaders::ROPE_NORM, None, 1, 36)?,
            add: vk.create_kernel(shaders::ADD_INPLACE, None, 2, 4)?,
            silu_mul: vk.create_kernel(shaders::SILU_MUL, None, 3, 4)?,
            silu_mul_multi: vk.create_kernel(shaders::SILU_MUL_MULTI, None, 2, 4)?,
            moe_reduce_mix: vk.create_kernel(shaders::MOE_REDUCE_MIX, None, 4, 44)?,
            gemv_q4k: vk.create_kernel(shaders::GEMV_Q4_K, Some(32), 3, 12)?,
            gemv_q5k_r4: vk.create_kernel(shaders::GEMV_Q5K_R4, Some(32), 3, 12)?,
            gemv_q6k_r2: vk.create_kernel(shaders::GEMV_Q6K_R2, Some(32), 3, 12)?,
            gemv_q6k: vk.create_kernel(shaders::GEMV_Q6_K, Some(32), 3, 12)?,
            gemv_q8k0: vk.create_kernel(shaders::GEMV_Q8_0, Some(32), 3, 12)?,
            gemm_q8_0_n64: vk.create_kernel(shaders::GEMM_Q8_0_N64, None, 3, 16)?,
            gemv_q5k: vk.create_kernel(shaders::GEMV_Q5K, Some(32), 3, 12)?,
        gemv_iq: vk.create_kernel(shaders::GEMV_IQ, Some(32), 3, 20)?,
        gemv_iq3_soa: vk.create_kernel(shaders::GEMV_IQ3_SOA, Some(32), 3, 16)?,
        gemv_iq_batch: vk.create_kernel(shaders::GEMV_IQ_BATCH, Some(32), 3, 68)?,
        gemv_iq_extra_batch: vk.create_kernel(shaders::GEMV_IQ_EXTRA_BATCH, Some(32), 4, 64)?,
        gemv_iq_gateup: vk.create_kernel(shaders::GEMV_IQ_GATEUP, Some(32), 3, 64)?,
        gemv_q8_gateup: vk.create_kernel(shaders::GEMV_Q8_GATEUP, Some(32), 3, 16)?,
        gemv_iq_down8: vk.create_kernel(shaders::GEMV_IQ_DOWN8, Some(32), 3, 68)?,
        moe_select: vk.create_kernel(shaders::MOE_SELECT, None, 4, 40)?,
        moe_cache_copy: vk.create_kernel(shaders::MOE_CACHE_COPY, None, 5, 20)?,
        moe_reduce_mix_dev: vk.create_kernel(shaders::MOE_REDUCE_MIX_DEV, None, 5, 12)?,
        gemv_iq_gateup_dev: vk.create_kernel(shaders::GEMV_IQ_GATEUP_DEV, Some(32), 4, 32)?,
        gemv_iq_down8_dev: vk.create_kernel(shaders::GEMV_IQ_DOWN8_DEV, Some(32), 4, 36)?,
        gemv_iq_extra_batch_dev: vk.create_kernel(shaders::GEMV_IQ_EXTRA_BATCH_DEV, Some(32), 5, 36)?,
        gemv_q6k_gateup_dev: vk.create_kernel(shaders::GEMV_Q6K_GATEUP_DEV, Some(32), 4, 24)?,
        gemv_q6k_down_dev: vk.create_kernel(shaders::GEMV_Q6K_DOWN_DEV, Some(32), 4, 28)?,
        qsa_prep: vk.create_kernel(shaders::QSA_PREP, None, 7, 36)?,
    qsa_select: vk.create_kernel(shaders::QSA_SELECT, None, 3, 20)?,
    qsa_select_score: vk.create_kernel(shaders::QSA_SELECT_SCORE, None, 3, 16)?,
    qsa_select_topk: vk.create_kernel(shaders::QSA_SELECT_TOPK, None, 2, 16)?,
    qsa_attend: vk.create_kernel(shaders::QSA_ATTEND, None, 5, 16)?,
    qsa_attend_split: vk.create_kernel(shaders::QSA_ATTEND_SPLIT, None, 5, 20)?,
    qsa_attend_merge: vk.create_kernel(shaders::QSA_ATTEND_MERGE, None, 3, 16)?,
    qsa_attend_rows: vk.create_kernel(shaders::QSA_ATTEND_ROWS, Some(32), 5, 20)?,
    qsa_attend_rows_merge: vk.create_kernel(shaders::QSA_ATTEND_ROWS_MERGE, None, 3, 16)?,
        qsa_prep_f16: vk.create_kernel(shaders::QSA_PREP_F16, None, 7, 36)?,
        qsa_attend_f16: vk.create_kernel(shaders::QSA_ATTEND_F16, None, 5, 16)?,
        // Force wave32 subgroups: local 256 => 8 subgroups, one per query head.
        qsa_attend_gqa: vk.create_kernel(shaders::QSA_ATTEND_GQA, Some(32), 5, 16)?,
            gemv_q4k_r4: vk.create_kernel(shaders::GEMV_Q4_K_R4, Some(32), 3, 12)?,
            gemv_i8_q5k: vk.create_kernel(shaders::GEMV_I8_Q5K, Some(32), 3, 12)?,
            gemv_i8_q4k: vk.create_kernel(shaders::GEMV_I8_Q4K, Some(32), 3, 12)?,
            gemv_i8_q6k: vk.create_kernel(shaders::GEMV_I8_Q6K, Some(32), 3, 12)?,
            gemv_i8_q8k0: vk.create_kernel(shaders::GEMV_I8_Q8_0, Some(32), 3, 12)?,
            gemv_i8_ffn_q5k: vk.create_kernel(shaders::GEMV_I8_FFN_Q5K, Some(32), 3, 24)?,
            gemv_i8_ffn_q6k: vk.create_kernel(shaders::GEMV_I8_FFN_Q6K, Some(32), 3, 24)?,
            gemv_i8_ffn_q4k: vk.create_kernel(shaders::GEMV_I8_FFN_Q4K, Some(32), 3, 24)?,
            gemv_i8_dual_q6q6: vk.create_kernel(shaders::GEMV_I8_DUAL_Q6Q6, Some(32), 4, 24)?,
            deq_q4k: vk.create_kernel(shaders::DEQUANT_ROW_Q4K, None, 2, 12)?,
            deq_q6k: vk.create_kernel(shaders::DEQUANT_ROW_Q6K, None, 2, 12)?,
            deq_q6k_dyn: vk.create_kernel(shaders::DEQUANT_ROW_Q6K_DYN, None, 3, 16)?,
            deq_q5k: vk.create_kernel(shaders::DEQUANT_ROW_Q5K, None, 2, 16)?,
            deq_iq: vk.create_kernel(shaders::DEQUANT_ROW_IQ, None, 2, 20)?,
            gemm_q4k: vk.create_kernel(shaders::GEMM_Q4_K, None, 3, 16)?,
            gemm_q5k: vk.create_kernel(shaders::GEMM_Q5K, None, 3, 16)?,
            gemm_q5k_n64: vk.create_kernel(shaders::GEMM_Q5K_N64, None, 3, 16)?,
            gemm_q6k: vk.create_kernel(shaders::GEMM_Q6_K, None, 3, 16)?,
            gemm_q8k0: vk.create_kernel(shaders::GEMM_Q8_0, None, 3, 16)?,
            gemm_q8k0_n64: vk.create_kernel(shaders::GEMM_Q8_0_N64, None, 3, 16)?,
            gemm_iq: vk.create_kernel(shaders::GEMM_IQ, None, 3, 24)?,
            gemm_iq_n64: vk.create_kernel(shaders::GEMM_IQ_N64, None, 3, 24)?,
            gemm_iq2s_n64: vk.create_kernel(shaders::GEMM_IQ2S_N64, None, 3, 24)?,
            gemm_iq3x_n64: vk.create_kernel(shaders::GEMM_IQ3X_N64, None, 3, 24)?,
            gemm_iq3s_n64: vk.create_kernel(shaders::GEMM_IQ3S_N64, None, 3, 24)?,
            gemm_iq4xs_n64: vk.create_kernel(shaders::GEMM_IQ4XS_N64, None, 3, 24)?,
            gemm_iq4nl_n64: vk.create_kernel(shaders::GEMM_IQ4NL_N64, None, 3, 24)?,
            gemm_q4k_n64: vk.create_kernel(shaders::GEMM_Q4_K_N64, None, 3, 16)?,
            gemm_i8_q5k: vk.create_kernel(shaders::GEMM_I8_Q5K, None, 3, 16)?,
            gemm_i8_q6k: vk.create_kernel(shaders::GEMM_I8_Q6K, None, 3, 16)?,
            gemm_i8_q4k: vk.create_kernel(shaders::GEMM_I8_Q4K, None, 3, 16)?,
            gemm_i8_q8k0: vk.create_kernel(shaders::GEMM_I8_Q8_0, None, 3, 16)?,
            gemm_i8_r2_q5k: vk.create_kernel(shaders::GEMM_I8_R2_Q5K, None, 3, 16)?,
            gemm_i8_r2_q6k: vk.create_kernel(shaders::GEMM_I8_R2_Q6K, None, 3, 16)?,
            gemm_i8_r2_q4k: vk.create_kernel(shaders::GEMM_I8_R2_Q4K, None, 3, 16)?,
            gemm_i8_r2_q8k0: vk.create_kernel(shaders::GEMM_I8_R2_Q8_0, None, 3, 16)?,
            gemm_i8_sm_q5k: vk.create_kernel(shaders::GEMM_I8_SM_Q5K, None, 3, 16)?,
            gemm_i8_sm_q6k: vk.create_kernel(shaders::GEMM_I8_SM_Q6K, None, 3, 16)?,
            gemm_i8_sm_q4k: vk.create_kernel(shaders::GEMM_I8_SM_Q4K, None, 3, 16)?,
            gemm_i8_sm_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_Q8_0, None, 3, 16)?,
            gemm_i8_sm_t_q5k: vk.create_kernel(shaders::GEMM_I8_SM_T_Q5K, None, 3, 16)?,
            gemm_i8_sm_t_q6k: vk.create_kernel(shaders::GEMM_I8_SM_T_Q6K, None, 3, 16)?,
            gemm_i8_sm_t_q4k: vk.create_kernel(shaders::GEMM_I8_SM_T_Q4K, None, 3, 16)?,
            gemm_i8_sm_t_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_T_Q8_0, None, 3, 16)?,
            gemm_i8_sm_r64_q5k: vk.create_kernel(shaders::GEMM_I8_SM_R64_Q5K, None, 3, 16)?,
            gemm_i8_sm_r64_q6k: vk.create_kernel(shaders::GEMM_I8_SM_R64_Q6K, None, 3, 16)?,
            gemm_i8_sm_r64_q4k: vk.create_kernel(shaders::GEMM_I8_SM_R64_Q4K, None, 3, 16)?,
            gemm_i8_sm_r64_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_R64_Q8_0, None, 3, 16)?,
            gemm_i8_sm_r32_q5k: vk.create_kernel(shaders::GEMM_I8_SM_R32_Q5K, None, 3, 16)?,
            gemm_i8_sm_r32_q6k: vk.create_kernel(shaders::GEMM_I8_SM_R32_Q6K, None, 3, 16)?,
            gemm_i8_sm_r32_q4k: vk.create_kernel(shaders::GEMM_I8_SM_R32_Q4K, None, 3, 16)?,
            gemm_i8_sm_r32_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_R32_Q8_0, None, 3, 16)?,
            gemm_i8_sm_r16_q5k: vk.create_kernel(shaders::GEMM_I8_SM_R16_Q5K, None, 3, 16)?,
            gemm_i8_sm_r16_q6k: vk.create_kernel(shaders::GEMM_I8_SM_R16_Q6K, None, 3, 16)?,
            gemm_i8_sm_r16_q4k: vk.create_kernel(shaders::GEMM_I8_SM_R16_Q4K, None, 3, 16)?,
            gemm_i8_sm_r16_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_R16_Q8_0, None, 3, 16)?,
            gemm_i8_sm_v_q6k: vk.create_kernel(shaders::GEMM_I8_SM_V_Q6K, None, 3, 16)?,
            gemm_i8_sm_v_q8k0: vk.create_kernel(shaders::GEMM_I8_SM_V_Q8_0, None, 3, 16)?,
            kv_store_f16: vk.create_kernel(shaders::KV_STORE_F16, None, 3, 24)?,
            kv_store_q8: vk.create_kernel(shaders::KV_STORE_Q8, None, 3, 24)?,
            kv_store_q4: vk.create_kernel(shaders::KV_STORE_Q4, None, 3, 24)?,
            attn_prefill_f16: vk.create_kernel(shaders::ATTN_PREFILL_F16, Some(32), 5, 32)?,
            attn_prefill_q8: vk.create_kernel(shaders::ATTN_PREFILL_Q8, Some(32), 5, 32)?,
            attn_prefill_q4: vk.create_kernel(shaders::ATTN_PREFILL_Q4, Some(32), 5, 32)?,
            attn_prefill_gqa_q8: vk
                .create_kernel(shaders::ATTN_PREFILL_GQA_Q8, Some(32), 5, 32)?,
            attn_decode_f16: vk.create_kernel(shaders::ATTN_DECODE_SPLIT_F16, Some(32), 6, 32)?,
            attn_decode_q8: vk.create_kernel(shaders::ATTN_DECODE_SPLIT_Q8, Some(32), 6, 32)?,
            attn_decode_q4: vk.create_kernel(shaders::ATTN_DECODE_SPLIT_Q4, Some(32), 6, 32)?,
            attn_reduce: vk.create_kernel(shaders::ATTN_REDUCE, None, 2, 16)?,
            gemv_f32: vk.create_kernel(shaders::GEMV_F32, Some(32), 3, 12)?,
            gemv_add_q4k: vk.create_kernel(shaders::GEMV_ADD_Q4K, Some(32), 3, 12)?,
            gemv_add_q4k_r4: vk.create_kernel(shaders::GEMV_ADD_Q4K_R4, Some(32), 3, 12)?,
            qk_norm_rope: vk.create_kernel(shaders::QK_NORM_ROPE, Some(32), 3, 48)?,
            kv_store_both_f16: vk.create_kernel(shaders::KV_STORE_BOTH_F16, None, 5, 24)?,
            kv_store_both_q8: vk.create_kernel(shaders::KV_STORE_BOTH_Q8, None, 5, 24)?,
            kv_store_both_q4: vk.create_kernel(shaders::KV_STORE_BOTH_Q4, None, 5, 24)?,
            moe_gate_up_q4k: vk.create_kernel(shaders::MOE_GATE_UP_SILU_Q4K, Some(32), 3, 72)?,
            moe_gate_up_q6k: vk.create_kernel(shaders::MOE_GATE_UP_SILU_Q6K, Some(32), 3, 72)?,
            moe_gate_up_iq: vk.create_kernel(shaders::MOE_GATE_UP_SILU_IQ, Some(32), 3, 80)?,
            moe_down_q4k: vk.create_kernel(shaders::MOE_DOWN_ACCUM_Q4K, Some(32), 3, 72)?,
            moe_down_q6k: vk.create_kernel(shaders::MOE_DOWN_ACCUM_Q6K, Some(32), 3, 72)?,
            moe_down_iq: vk.create_kernel(shaders::MOE_DOWN_ACCUM_IQ, Some(32), 3, 80)?,
            moe_down_q6k_2r: vk.create_kernel(shaders::MOE_DOWN_ACCUM_Q6K_2R, Some(32), 3, 72)?,
            moe_reduce_residual: vk.create_kernel(shaders::MOE_REDUCE_RESIDUAL, None, 2, 8)?,
            zero_f32: vk.create_kernel(shaders::ZERO_F32, None, 1, 4)?,
            gemm_f32: vk.create_kernel(shaders::GEMM_F32, None, 3, 16)?,
            moe_group_gemm_q4k: vk.create_kernel(shaders::MOE_GROUP_GEMM_Q4K, None, 3, 16)?,
            moe_group_gemm_q6k: vk.create_kernel(shaders::MOE_GROUP_GEMM_Q6K, None, 3, 16)?,
            moe_group_gemm_q4k_16t: vk
                .create_kernel(shaders::MOE_GROUP_GEMM_Q4K_16T, None, 3, 16)?,
            moe_group_gemm_q6k_16t: vk
                .create_kernel(shaders::MOE_GROUP_GEMM_Q6K_16T, None, 3, 16)?,
            moe_group_gemm_q4k_n64: vk
                .create_kernel(shaders::MOE_GROUP_GEMM_Q4K_N64, None, 3, 16)?,
            moe_group_gemm_q6k_n64: vk
                .create_kernel(shaders::MOE_GROUP_GEMM_Q6K_N64, None, 3, 16)?,
            gather_rows: vk.create_kernel(shaders::GATHER_ROWS, None, 3, 12)?,
            moe_group_accum: vk.create_kernel(shaders::MOE_GROUP_ACCUM, None, 4, 16)?,
            moe_group_gate_up_iq: vk.create_kernel(shaders::MOE_GROUP_GATE_UP_IQ, Some(32), 5, 16)?,
            moe_group_down_iq: vk.create_kernel(shaders::MOE_GROUP_DOWN_IQ, Some(32), 5, 20)?,
            moe_group_reduce: vk.create_kernel(shaders::MOE_GROUP_REDUCE, None, 3, 8)?,
            q35_qprep: vk.create_kernel(shaders::Q35_QPREP, Some(32), 4, 24)?,
            q35_kprep: vk.create_kernel(shaders::Q35_KPREP, Some(32), 3, 28)?,
            q35_vstore: vk.create_kernel(shaders::Q35_VSTORE, None, 2, 12)?,
            q35_attn: vk.create_kernel(shaders::Q35_ATTN, Some(32), 5, 28)?,
            q35_attn_dyn: vk.create_kernel(shaders::Q35_ATTN_DYN, Some(32), 6, 28)?,
            q35_conv: vk.create_kernel(shaders::Q35_CONV, None, 4, 20)?,
            q35_conv_ck: vk.create_kernel(shaders::Q35_CONV_CK, None, 5, 28)?,
            q35_delta: vk.create_kernel(shaders::Q35_DELTA, None, 6, 32)?,
            q35_delta_ck: vk.create_kernel(shaders::Q35_DELTA_CK, None, 7, 40)?,
            q35_delta_restore: vk.create_kernel(shaders::Q35_DELTA_RESTORE, None, 2, 16)?,
    q35_gnorm: vk.create_kernel(shaders::Q35_GNORM, None, 4, 20)?,
            q35_qprep_tp: vk.create_kernel(shaders::Q35_QPREP_TP, Some(32), 4, 24)?,
            q35_kprep_tp: vk.create_kernel(shaders::Q35_KPREP_TP, Some(32), 3, 28)?,
            q35_vstore_tp: vk.create_kernel(shaders::Q35_VSTORE_TP, None, 2, 12)?,
            q35_attn_tp: vk.create_kernel(shaders::Q35_ATTN_TP, Some(32), 5, 28)?,
            q35_conv_tp: vk.create_kernel(shaders::Q35_CONV_TP, None, 4, 24)?,
            q35_delta_reg: vk.create_kernel(shaders::Q35_DELTA_REG, None, 6, 32)?,
            q35_gnorm_tp: vk.create_kernel(shaders::Q35_GNORM_TP, None, 4, 20)?,
    q35_argmax: vk.create_kernel(shaders::Q35_ARGMAX, None, 3, 8)?,
            q35_abgemm: vk.create_kernel(shaders::Q35_ABGEMM, None, 3, 16)?,
            q35_abgemm_seq: vk.create_kernel(shaders::Q35_ABGEMM_SEQ, None, 3, 16)?,
            q35_silu_mul4: vk.create_kernel(shaders::Q35_SILU_MUL4, None, 3, 4)?,
            q35_delta_r136: vk.create_kernel(shaders::Q35_DELTA_R136, None, 6, 32)?,
            q35_conv_r136: vk.create_kernel(shaders::Q35_CONV_R136, None, 4, 20)?,
    q35_rmsnorm_add: vk.create_kernel(shaders::Q35_RMSNORM_ADD, None, 4, 16)?,
    q35_delta_gnorm_fast: vk.create_kernel(shaders::Q35_DELTA_GNORM_FAST, Some(32), 7, 32)?,
    q35_delta_gnorm: vk.create_kernel(shaders::Q35_DELTA_GNORM, None, 7, 32)?,
    q35_ab_conv: vk.create_kernel(shaders::Q35_AB_CONV, Some(32), 7, 40)?,
    q35_qkv_prep: vk.create_kernel(shaders::Q35_QKV_PREP, Some(32), 8, 40)?,
    q35_qkv_prep_dyn: vk.create_kernel(shaders::Q35_QKV_PREP_DYN, Some(32), 9, 40)?,
            q35_shexp_add: vk.create_kernel(shaders::Q35_SHEXP_ADD, None, 4, 8)?,
            gemv_bf16: vk.create_kernel(shaders::GEMV_BF16, Some(32), 3, 12)?,
            deq_bf16: vk.create_kernel(shaders::DEQUANT_ROW_BF16, None, 2, 12)?,
            gemv_iq_extra: vk.create_kernel(shaders::GEMV_IQ_EXTRA, Some(32), 4, 16)?,
            mhc_norm: vk.create_kernel(shaders::MHC_NORM, None, 3, 12)?,
            mhc_lo: vk.create_kernel(shaders::MHC_LO, None, 3, 12)?,
            mhc_mixed: vk.create_kernel(shaders::MHC_MIXED, None, 3, 8)?,
            mhc_combine: vk.create_kernel(shaders::MHC_COMBINE, None, 3, 8)?,
            ple_gate: vk.create_kernel(shaders::PLE_GATE, None, 3, 12)?,
            ple_norm_gated: vk.create_kernel(shaders::PLE_NORM_GATED, None, 4, 12)?,
            ple_conv_add: vk.create_kernel(shaders::PLE_CONV_ADD, None, 6, 20)?,
            qsa_score: vk.create_kernel(shaders::QSA_SCORE, Some(32), 4, 16)?,
            q4_gnorm: vk.create_kernel(shaders::Q4_GNORM, None, 4, 20)?,
            q4_delta_gnorm: vk.create_kernel(shaders::Q4_DELTA_GNORM, None, 7, 36)?,
            moe_gate_up_q3k: vk.create_kernel(shaders::MOE_GATE_UP_SILU_Q3K, None, 3, 72)?,
            moe_down_q3k: vk.create_kernel(shaders::MOE_DOWN_ACCUM_Q3K, None, 3, 72)?,
            muse_qkprep: vk.create_kernel(shaders::MUSE_QKPREP, Some(32), 10, 32)?,
            muse_attn: vk.create_kernel(shaders::MUSE_ATTN, Some(32), 5, 28)?,
        })
    }
}
