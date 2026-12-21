p=r'tools\ref\cpu_spike_avx2.rs'
t=open(p,encoding='utf-8').read()
a=t.index('fn main() {')
new = r'''fn bench_many(name: &str, h: usize, ff: usize, threads: usize, n_exp: usize) {
    let row_bytes = h / 256 * 144;
    let gate_bytes = ff * row_bytes;
    let down_row_bytes = ff / 256 * 144;
    let expert_bytes = 2 * gate_bytes + h * down_row_bytes;
    let mut w = vec![0u8; expert_bytes * n_exp];
    let mut s: u64 = 0x12345678;
    for v in w.iter_mut() { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *v = (s >> 33) as u8; }
    let x = vec![0.01f32; h];
    let iters = 10;
    let mut outs = vec![0f32; n_exp * ff];
    let mut ohs = vec![0f32; n_exp * h];
    let w_addr = w.as_ptr() as usize;
    let x_addr = x.as_ptr() as usize;
    let o_addr = outs.as_mut_ptr() as usize;
    let oh_addr = ohs.as_mut_ptr() as usize;
    let run = || {
        std::thread::scope(|sc| {
            let per = (n_exp + threads - 1) / threads;
            for k in 0..threads {
                let e0 = k * per;
                if e0 >= n_exp { break; }
                let e1 = (e0 + per).min(n_exp);
                sc.spawn(move || unsafe {
                    let wp = w_addr as *const u8;
                    let xp = x_addr as *const f32;
                    let op = o_addr as *mut f32;
                    let ohp = oh_addr as *mut f32;
                    let xv = std::slice::from_raw_parts(xp, h);
                    for e in e0..e1 {
                        let base = e * expert_bytes;
                        let g0 = std::slice::from_raw_parts(wp.add(base), gate_bytes);
                        let g1 = std::slice::from_raw_parts(wp.add(base + gate_bytes), gate_bytes);
                        let dn = std::slice::from_raw_parts(wp.add(base + 2*gate_bytes), h * down_row_bytes);
                        let op_e = std::slice::from_raw_parts_mut(op.add(e * ff), ff);
                        let oh_e = std::slice::from_raw_parts_mut(ohp.add(e * h), h);
                        for r in 0..ff {
                            *op_e.get_unchecked_mut(r) = q4k_dot_avx2(std::slice::from_raw_parts(g0.as_ptr().add(r*row_bytes), row_bytes), xv);
                        }
                        for r in 0..ff {
                            *op_e.get_unchecked_mut(r) += q4k_dot_avx2(std::slice::from_raw_parts(g1.as_ptr().add(r*row_bytes), row_bytes), xv);
                        }
                        for r in 0..h {
                            *oh_e.get_unchecked_mut(r) = q4k_dot_avx2(std::slice::from_raw_parts(dn.as_ptr().add(r*down_row_bytes), down_row_bytes), op_e);
                        }
                    }
                });
            }
        });
    };
    run();
    let t = Instant::now();
    for _ in 0..iters { run(); }
    let total_ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let per_exp = total_ms / n_exp as f64;
    let up_ms = expert_bytes as f64 / 6.9e9 * 1000.0;
    println!("{name} batch={} experts, threads={}: CPU {:.3} ms/expert (pool amortized) vs upload {:.3} ms -> CPU/upload {:.2}x",
        n_exp, threads, per_exp, up_ms, per_exp/up_ms);
}

'''
t=t[:a]+new+t[a:]
t=t.replace('fn main() {\n    for th in [1usize, 4, 8] {', '''fn main() {
    for th in [1usize, 2, 4, 8] {
        bench_many("Qwen3-30B-Q4K", 2048, 768, th, 16);
        bench_many("ERNIE-Q4K", 2560, 1536, th, 8);
    }
    for th in [1usize, 4, 8] {''')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ok')
