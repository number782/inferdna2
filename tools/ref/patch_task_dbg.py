p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
old='''unsafe fn run_task(t: &CpuTask) {
    match t {'''
new='''unsafe fn run_task(t: &CpuTask) {
    let dbg = std::env::var("INF_CPU_TASK_DEBUG").is_ok();
    let t0 = std::time::Instant::now();
    let kind = match t { CpuTask::GateUp { .. } => "gu", CpuTask::Down { .. } => "dn" };
    match t {'''
assert old in t
t=t.replace(old,new,1)
# after match closing before fn end: find the closing of run_task: pattern after Down block
old2='''            for r in *row_start..*row_end {
                let d_row = std::slice::from_raw_parts(down.add(r as usize * rb_d), rb_d);
                *out.add(r as usize) = dot_row(*down_ty, d_row, av);
            }
        }
    }
}'''
new2='''            for r in *row_start..*row_end {
                let d_row = std::slice::from_raw_parts(down.add(r as usize * rb_d), rb_d);
                *out.add(r as usize) = dot_row(*down_ty, d_row, av);
            }
        }
    }
    if dbg {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 24 {
            eprintln!("[cpu-task] #{} kind={} thread={:?} {:.2} ms", n, kind, std::thread::current().name(), t0.elapsed().as_secs_f64()*1000.0);
        }
    }
}'''
assert old2 in t
t=t.replace(old2,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('task debug added')
