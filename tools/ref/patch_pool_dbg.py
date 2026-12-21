p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
old='''        let w = self.senders.len();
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
new='''        let w = self.senders.len();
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
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('pool debug added')
