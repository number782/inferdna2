import re,sys
src=open(r'shaders\gemm_iq_n64.comp',encoding='utf-8').read()
pre=src[:src.index('void accum_row_pair')]
tail=src[src.index('void main()'):]
# normalize header/comment
pre=pre.replace('// Batched quantized GEMM for IQ2_S / IQ3_XXS / IQ3_S:\n// C[M,N] = X[M,K] @ W[N,K]^T, f32 in/out. Tiled 16 tokens x 64 outputs per WG',
 '// Batched quantized GEMM (SPECIALIZED, generated from gemm_iq_n64.comp):\n// C[M,N] = X[M,K] @ W[N,K]^T, f32 in/out. Tiled 16 tokens x 64 outputs per WG')
bodies={
'IQ3_XXS': r'''void accum_row_pair(uint b0, uint b1, uint ty, uint t4,
                    inout float a00, inout float a01, inout float a02, inout float a03,
                    inout float a10, inout float a11, inout float a12, inout float a13) {
    // IQ3_XXS: d(2) qs[64] scales_and_signs[32]
    float d0 = whe(b0), d1 = whe(b1);
    for (uint sub = 0u; sub < 8u; sub++) {
        uint aux0 = w32e(b0 + 66u + 4u * sub);
        uint aux1 = w32e(b1 + 66u + 4u * sub);
        float db0 = d0 * (0.5 + float(aux0 >> 28u)) * 0.5;
        float db1 = d1 * (0.5 + float(aux1 >> 28u)) * 0.5;
        uint q01_0 = w32e(b0 + 2u + 8u * sub);
        uint q23_0 = w32e(b0 + 6u + 8u * sub);
        uint q01_1 = w32e(b1 + 2u + 8u * sub);
        uint q23_1 = w32e(b1 + 6u + 8u * sub);
        for (uint l = 0u; l < 4u; l++) {
            uint s0 = ks((aux0 >> (7u * l)) & 127u);
            uint s1 = ks((aux1 >> (7u * l)) & 127u);
            uint qw0 = l < 2u ? q01_0 : q23_0;
            uint qw1 = l < 2u ? q01_1 : q23_1;
            uint sh = (l & 1u) * 16u;
            uint g1_0 = w[tab + 32u + ((qw0 >> sh) & 0xFFu)];
            uint g2_0 = w[tab + 32u + ((qw0 >> (sh + 8u)) & 0xFFu)];
            uint g1_1 = w[tab + 32u + ((qw1 >> sh) & 0xFFu)];
            uint g2_1 = w[tab + 32u + ((qw1 >> (sh + 8u)) & 0xFFu)];
            uint e = sub * 32u + l * 8u;
            acc4(e, t4, db0, db1, g1_0, g1_1, s0, s1, 0u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
            acc4(e + 4u, t4, db0, db1, g2_0, g2_1, s0, s1, 4u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
        }
    }
}
''',
'IQ3_S': r'''void accum_row_pair(uint b0, uint b1, uint ty, uint t4,
                    inout float a00, inout float a01, inout float a02, inout float a03,
                    inout float a10, inout float a11, inout float a12, inout float a13) {
    // IQ3_S: d(2) qs[64] qh[8] signs[32] scales[4]
    float d0 = whe(b0), d1 = whe(b1);
    for (uint sub = 0u; sub < 8u; sub++) {
        uint qh0 = w8(b0 + 66u + sub), qh1 = w8(b1 + 66u + sub);
        uint sc0 = w8(b0 + 106u + (sub >> 1u));
        uint sc1 = w8(b1 + 106u + (sub >> 1u));
        float db0 = ((sub & 1u) == 0u) ? d0 * (1.0 + 2.0 * float(sc0 & 0x0Fu))
                                       : d0 * (1.0 + 2.0 * float(sc0 >> 4u));
        float db1 = ((sub & 1u) == 0u) ? d1 * (1.0 + 2.0 * float(sc1 & 0x0Fu))
                                       : d1 * (1.0 + 2.0 * float(sc1 >> 4u));
        uint q01_0 = w32e(b0 + 2u + 8u * sub);
        uint q23_0 = w32e(b0 + 6u + 8u * sub);
        uint q01_1 = w32e(b1 + 2u + 8u * sub);
        uint q23_1 = w32e(b1 + 6u + 8u * sub);
        uint sw0 = w32e(b0 + 74u + 4u * sub);
        uint sw1 = w32e(b1 + 74u + 4u * sub);
        for (uint l = 0u; l < 4u; l++) {
            uint qw0 = l < 2u ? q01_0 : q23_0;
            uint qw1 = l < 2u ? q01_1 : q23_1;
            uint sh = (l & 1u) * 16u;
            uint k1_0 = (qw0 >> sh) & 0xFFu;
            uint k2_0 = (qw0 >> (sh + 8u)) & 0xFFu;
            uint k1_1 = (qw1 >> sh) & 0xFFu;
            uint k2_1 = (qw1 >> (sh + 8u)) & 0xFFu;
            uint i1_0 = k1_0 | ((qh0 << (8u - 2u * l)) & 256u);
            uint i2_0 = k2_0 | ((qh0 << (7u - 2u * l)) & 256u);
            uint i1_1 = k1_1 | ((qh1 << (8u - 2u * l)) & 256u);
            uint i2_1 = k2_1 | ((qh1 << (7u - 2u * l)) & 256u);
            uint s0 = (sw0 >> (8u * l)) & 0xFFu;
            uint s1 = (sw1 >> (8u * l)) & 0xFFu;
            uint g1_0 = w[tab + 288u + i1_0];
            uint g2_0 = w[tab + 288u + i2_0];
            uint g1_1 = w[tab + 288u + i1_1];
            uint g2_1 = w[tab + 288u + i2_1];
            uint e = sub * 32u + l * 8u;
            acc4(e, t4, db0, db1, g1_0, g1_1, s0, s1, 0u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
            acc4(e + 4u, t4, db0, db1, g2_0, g2_1, s0, s1, 4u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
        }
    }
}
''',
'IQ2_S': r'''void accum_row_pair(uint b0, uint b1, uint ty, uint t4,
                    inout float a00, inout float a01, inout float a02, inout float a03,
                    inout float a10, inout float a11, inout float a12, inout float a13) {
    // IQ2_S: d(2) qs[index32 + signs32] qh[8] scales[8]
    float d0 = whe(b0), d1 = whe(b1);
    for (uint sub = 0u; sub < 8u; sub++) {
        uint sc0 = w8(b0 + 74u + sub), sc1 = w8(b1 + 74u + sub);
        float db00 = d0 * (0.5 + float(sc0 & 0x0Fu)) * 0.25;
        float db01 = d0 * (0.5 + float(sc0 >> 4u)) * 0.25;
        float db10 = d1 * (0.5 + float(sc1 & 0x0Fu)) * 0.25;
        float db11 = d1 * (0.5 + float(sc1 >> 4u)) * 0.25;
        uint qh0 = w8(b0 + 66u + sub), qh1 = w8(b1 + 66u + sub);
        uint gw0 = w32e(b0 + 2u + 4u * sub);
        uint gw1 = w32e(b1 + 2u + 4u * sub);
        uint sw0 = w32e(b0 + 34u + 4u * sub);
        uint sw1 = w32e(b1 + 34u + 4u * sub);
        for (uint l = 0u; l < 4u; l++) {
            uint qb0 = (gw0 >> (8u * l)) & 0xFFu;
            uint qb1 = (gw1 >> (8u * l)) & 0xFFu;
            uint idx0 = qb0 | ((qh0 << (8u - 2u * l)) & 0x300u);
            uint idx1 = qb1 | ((qh1 << (8u - 2u * l)) & 0x300u);
            uint s0 = (sw0 >> (8u * l)) & 0xFFu;
            uint s1 = (sw1 >> (8u * l)) & 0xFFu;
            uint g1_0 = w[tab + 800u + 2u * idx0];
            uint g2_0 = w[tab + 801u + 2u * idx0];
            uint g1_1 = w[tab + 800u + 2u * idx1];
            uint g2_1 = w[tab + 801u + 2u * idx1];
            float db0 = l < 2u ? db00 : db01;
            float db1 = l < 2u ? db10 : db11;
            uint e = sub * 32u + l * 8u;
            acc4(e, t4, db0, db1, g1_0, g1_1, s0, s1, 0u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
            acc4(e + 4u, t4, db0, db1, g2_0, g2_1, s0, s1, 4u,
                 a00, a01, a02, a03, a10, a11, a12, a13);
        }
    }
}
'''}
names={'IQ3_XXS':'gemm_iq3x_n64','IQ3_S':'gemm_iq3s_n64','IQ2_S':'gemm_iq2s_n64'}
for ty,body in bodies.items():
    open('shaders\\%s.comp'%names[ty],'w',encoding='utf-8',newline='\n').write(pre+body+tail)
    print('wrote',names[ty]+'.comp')
