p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
old='''        let t = Instant::now();
        pool.run(build());
        let dt = t.elapsed().as_secs_f64()*1000.0;
        let _ = (&mut out, acts);
        println!("pool 4 full-gate tasks (each ~0.38ms): {:.2} ms", dt);'''
new='''        let t = Instant::now();
        pool.run(build());
        let dt = t.elapsed().as_secs_f64()*1000.0;
        println!("pool 4 full-gate tasks (hot, each ~0.38ms): {:.2} ms", dt);
        // 7 distinct 2.9MB expert buffers (cold DRAM-like), gate+up then down.
        let ne = 7usize;
        let mut wbig = vec![0u8; ne * (h/256*144*ff*2 + ff/256*210*h)];
        for b in wbig.chunks_mut(144) { b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); }
        let stride = h/256*144*ff*2 + ff/256*210*h;
        let mut outs = vec![0f32; ne*h];
        let xaddr = x.as_ptr() as usize; let waddr = wbig.as_ptr() as usize;
        let mut mk = |phase: u32, acts: &mut [f32], outs: &mut [f32]| {
            let mut jobs = Vec::new();
            let a = acts.as_mut_ptr() as usize; let o = outs.as_mut_ptr() as usize;
            for j in 0..ne {
                if phase == 0 {
                    jobs.push(CpuTask::GateUp { gate: unsafe { (waddr as *const u8).add(j*stride) }, up: unsafe { (waddr as *const u8).add(j*stride + h/256*144*ff) }, gate_ty: GgmlType::Q4_K, up_ty: GgmlType::Q4_K, h: h as u32, x: xaddr as *const f32, act: unsafe { (a as *mut f32).add(j*ff) }, row_start: 0, row_end: ff as u32 });
                } else {
                    jobs.push(CpuTask::Down { down: unsafe { (waddr as *const u8).add(j*stride + h/256*144*ff*2) }, down_ty: GgmlType::Q6_K, ff: ff as u32, act: unsafe { (a as *const f32).add(j*ff) }, out: unsafe { (o as *mut f32).add(j*h) }, row_start: 0, row_end: h as u32 });
                }
            }
            jobs
        };
        let mut bigacts = vec![0f32; ne*ff];
        let mut pool2 = CpuPool::new(4).unwrap();
        let t = Instant::now();
        pool2.run(mk(0, &mut bigacts, &mut outs));
        let d1 = t.elapsed().as_secs_f64()*1000.0;
        let t = Instant::now();
        pool2.run(mk(1, &mut bigacts, &mut outs));
        let d2 = t.elapsed().as_secs_f64()*1000.0;
        println!("7 cold experts 4T: gate+up {:.2} ms, down {:.2} ms, total {:.2} ms (per-expert {:.2} ms)", d1, d2, d1+d2, (d1+d2)/7.0);'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
