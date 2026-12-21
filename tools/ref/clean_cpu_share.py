p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
# revert worker loop
a=t.index('                    // Spin briefly before parking:')
b=t.index('                    match msg {\n                        Msg::Job(job, done) => {\n                            unsafe { run_task(&job) };\n                            let _ = done.send(());\n                        }\n                        Msg::Quit => break,\n                    }\n                })', a)
simple='''                    let msg = match rx.recv() {
                        Ok(m) => m,
                        Err(_) => break,
                    };
'''
t=t[:a]+simple+t[b:]
# remove run_task timing debug
a=t.index('unsafe fn run_task(t: &CpuTask) {')
b=t.index('    match t {', a)
t=t[:a]+'unsafe fn run_task(t: &CpuTask) {\n'+t[b:]
a=t.index('    if dbg {\n        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);')
b=t.index('\n    }\n}\n', a)+len('\n    }\n}\n')
t=t[:a]+'}\n'+t[b:]
# remove pool debug in run
old='''        let w = self.senders.len();
        let dbg = std::env::var("INF_CPU_TASK_DEBUG").is_ok();
        let t0 = std::time::Instant::now();
        for (i, j) in jobs.into_iter().enumerate() {
            if self.senders[i % w]
                .send(Msg::Job(j, self.done_tx.clone()))
                .is_err()
            {
                break;
            }
        }
        let t1 = std::time::Instant::now();
        for _ in 0..n {
            if self.done_rx.recv().is_err() {
                break;
            }
        }
        if dbg {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k < 20 {
                eprintln!("[cpu-pool] n={} send={:.3} ms wait={:.3} ms", n, (t1-t0).as_secs_f64()*1000.0, t1.elapsed().as_secs_f64()*1000.0);
            }
        }
    }'''
new='''        let w = self.senders.len();
        for (i, j) in jobs.into_iter().enumerate() {
            if self.senders[i % w]
                .send(Msg::Job(j, self.done_tx.clone()))
                .is_err()
            {
                break;
            }
        }
        for _ in 0..n {
            if self.done_rx.recv().is_err() {
                break;
            }
        }
    }'''
assert old in t
t=t.replace(old,new,1)
# remove temporary bench_tmp and pool_test modules
for name in ['#[cfg(test)]\nmod bench_tmp {','#[cfg(test)]\nmod pool_test {']:
    if name in t:
        a=t.index(name)
        # find matching closing brace of module: locate next '\n#[cfg(test)]\nmod tests {' or end
        nxt=t.find('\n#[cfg(test)]', a+10)
        if nxt==-1:
            t=t[:a]
        else:
            t=t[:a]+t[nxt+1:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('cleaned, len',len(t))
