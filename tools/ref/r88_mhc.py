p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
a=s.index('/// GPU mHC read (`mhc_mix` with down/up projections on Vulkan).')
b=s.index('/// GPU head mixer (`mhc_head_mix` with down/up projections on Vulkan).')
new='''/// GPU mHC read: full pipeline on Vulkan in one submit (`mhc_mix_pipe`).
fn mhc_mix_gpu(
    gpu: &Qwen4Gpu,
    mats: (MatRef, MatRef),
    w_norm: &[f32],
    x: &[f32],
    hc: usize,
    hidden: usize,
    lo_rank: usize,
    eps: f32,
) -> Result<HcMix, String> {
    let _ = (hc, hidden, lo_rank, eps);
    gpu.mhc_mix_pipe(mats, w_norm, x)
}

'''
s=s[:a]+new+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('mhc_mix_gpu replaced')
