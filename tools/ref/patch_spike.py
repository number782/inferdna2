p=r'tools\ref\cpu_spike_avx2.rs'
t=open(p,encoding='utf-8').read()
a=t.index('    let run = |w: &[u8]')
b=t.index('    for _ in 0..3 { run', a)
new = r'''    let run = |w: &[u8], x: &[f32], o: &mut [f32], oh: &mut [f32]| {
        let w_addr = w.as_ptr() as usize;
        let x_addr = x.as_ptr() as usize;
        let o_addr = o.as_mut_ptr() as usize;
        let oh_addr = oh.as_mut_ptr() as usize;
        unsafe {
            if threads == 1 {
                gemv_rows(&w[..gate_bytes], x, o, row_bytes, 0, ff);
                gemv_rows(&w[gate_bytes..2*gate_bytes], x, o, row_bytes, 0, ff);
                gemv_rows(&w[2*gate_bytes..], o, oh, down_row_bytes, 0, h);
            } else {
                let t = threads;
                let g_rows = |base: usize, total: usize| {
                    std::thread::scope(|sc| {
                        let per = (total + t - 1) / t;
                        for k in 0..t {
                            let lo = k * per;
                            if lo >= total { break; }
                            let hi = (lo + per).min(total);
                            sc.spawn(move || unsafe {
                                let wp = w_addr as *const u8;
                                let xp = x_addr as *const f32;
                                let op = o_addr as *mut f32;
                                for r in lo..hi {
                                    let row = std::slice::from_raw_parts(wp.add(base + r*row_bytes), row_bytes);
                                    let xv = std::slice::from_raw_parts(xp, h);
                                    *op.add(r) = q4k_dot_avx2(row, xv);
                                }
                            });
                        }
                    });
                };
                g_rows(0, ff);
                g_rows(gate_bytes, ff);
                std::thread::scope(|sc| {
                    let per = (h + t - 1) / t;
                    for k in 0..t {
                        let lo = k * per;
                        if lo >= h { break; }
                        let hi = (lo + per).min(h);
                        sc.spawn(move || unsafe {
                            let wp = w_addr as *const u8;
                            let op = o_addr as *const f32;
                            let ohp = oh_addr as *mut f32;
                            let xv = std::slice::from_raw_parts(op, ff);
                            for r in lo..hi {
                                let row = std::slice::from_raw_parts(wp.add(2*gate_bytes + r*down_row_bytes), down_row_bytes);
                                *ohp.add(r) = q4k_dot_avx2(row, xv);
                            }
                        });
                    }
                });
            }
        }
    };
'''
t=t[:a]+new+t[b:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('patched')
