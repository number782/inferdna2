p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('use inf_gguf::GgmlType;','use inf_gguf::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};\nuse inf_gguf::GgmlType;')
t=t.replace('''    match ty {
        GgmlType::Q4_K => (in_dim as usize / 256) * 144,
        GgmlType::Q6_K => (in_dim as usize / 256) * 210,
        _ => 0,
    }''','''    match ty {
        GgmlType::Q4_K => (in_dim as usize / 256) * 144,
        GgmlType::Q6_K => (in_dim as usize / 256) * 210,
        GgmlType::IQ3_XXS => (in_dim as usize / 256) * 98,
        GgmlType::IQ3_S => (in_dim as usize / 256) * 110,
        GgmlType::IQ4_XS => (in_dim as usize / 256) * 136,
        _ => 0,
    }''')
t=t.replace('''pub fn supported(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K)
}''','''pub fn supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_K
            | GgmlType::Q6_K
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
    )
}''')
marker='''#[inline]
fn dot_row(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {'''
assert marker in t
iq = r'''#[inline]
fn sgn(mask: u32, bit: u32) -> f32 {
    if (mask >> bit) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

fn iq3xxs_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 98;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let qs = &row[p + 2..p + 66];
        let ss = &row[p + 66..p + 98];
        for sub in 0..8usize {
            let aux = u32::from_le_bytes([
                ss[4 * sub],
                ss[4 * sub + 1],
                ss[4 * sub + 2],
                ss[4 * sub + 3],
            ]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let xb = b * 256 + sub * 32;
            for l in 0..4usize {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32;
                let g1 = IQ3XXS_GRID[qs[8 * sub + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * sub + 2 * l + 1] as usize];
                for k in 0..4u32 {
                    let v = ((g1 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(signs, k) * x[xb + 8 * l + k as usize];
                }
                for k in 0..4u32 {
                    let v = ((g2 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(signs, 4 + k) * x[xb + 8 * l + 4 + k as usize];
                }
            }
        }
    }
    out
}

fn iq3s_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 110;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let qs = &row[p + 2..p + 66];
        let qh = &row[p + 66..p + 74];
        let signs_all = &row[p + 74..p + 106];
        let sc = &row[p + 106..p + 110];
        for sub in 0..8usize {
            let sb = sc[sub >> 1] as u32;
            let db = if sub & 1 == 0 {
                d * (1.0 + 2.0 * (sb & 0xF) as f32)
            } else {
                d * (1.0 + 2.0 * (sb >> 4) as f32)
            };
            let xb = b * 256 + sub * 32;
            let q = qh[sub] as u32;
            for l in 0..4u32 {
                let k1 = qs[8 * sub + 2 * l as usize] as u32;
                let k2 = qs[8 * sub + 2 * l as usize + 1] as u32;
                let i1 = (k1 | ((q << (8 - 2 * l)) & 256)) as usize;
                let i2 = (k2 | ((q << (7 - 2 * l)) & 256)) as usize;
                let sg = signs_all[4 * sub + l as usize] as u32;
                let g1 = IQ3S_GRID[i1];
                let g2 = IQ3S_GRID[i2];
                let base = xb + 8 * l as usize;
                for k in 0..4u32 {
                    let v = ((g1 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(sg, k) * x[base + k as usize];
                }
                for k in 0..4u32 {
                    let v = ((g2 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(sg, 4 + k) * x[base + 4 + k as usize];
                }
            }
        }
    }
    out
}

fn iq4xs_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 136;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let sh = ld16(row[p + 2..].as_ptr()) as u32;
        let sl = &row[p + 4..p + 8];
        let qs = &row[p + 8..p + 136];
        for sub in 0..8usize {
            let slb = sl[sub >> 1] as u32;
            let ls = ((slb >> (4 * (sub & 1))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let xb = b * 256 + sub * 32;
            let q = &qs[16 * sub..16 * sub + 16];
            for pass in 0..2usize {
                for g in 0..4usize {
                    for k in 0..4usize {
                        let byte = q[g * 4 + k];
                        let nib = if pass == 0 { byte & 0xF } else { byte >> 4 };
                        let kv = KVALUES_IQ4NL[nib as usize] as f32;
                        out += dl * kv * x[xb + pass * 16 + g * 4 + k];
                    }
                }
            }
        }
    }
    out
}

'''
t=t.replace(marker, iq+marker,1)
old='''        GgmlType::Q6_K => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return unsafe { q6k_dot_avx2(row, x) };
                }
            }
            q6k_dot_scalar(row, x)
        }'''
new='''        GgmlType::Q6_K => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return unsafe { q6k_dot_avx2(row, x) };
                }
            }
            q6k_dot_scalar(row, x)
        }
        GgmlType::IQ3_XXS => iq3xxs_dot(row, x),
        GgmlType::IQ3_S => iq3s_dot(row, x),
        GgmlType::IQ4_XS => iq4xs_dot(row, x),'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('IQ kernels added')
