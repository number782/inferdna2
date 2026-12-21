p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
old='''            let h = std::thread::Builder::new()
                .name(format!("inf-cpu-share-{t}"))
                .spawn(move || loop {
                    match rx.recv() {
                        Ok(Msg::Job(job, done)) => {
                            unsafe { run_task(&job) };
                            let _ = done.send(());
                        }
                        Ok(Msg::Quit) | Err(_) => break,
                    }
                })
                .map_err(|e| format!("cpu-share thread spawn: {e}"))?;'''
new='''            let h = std::thread::Builder::new()
                .name(format!("inf-cpu-share-{t}"))
                .spawn(move || loop {
                    // Spin briefly before parking: layers are ~1-2 ms apart and
                    // blocking-recv wake latency would otherwise dominate the
                    // per-layer CPU work.
                    let spin_until = std::time::Instant::now()
                        + std::time::Duration::from_micros(
                            std::env::var("INF_CPU_SHARE_SPIN_US")
                                .ok()
                                .and_then(|v| v.parse::<u64>().ok())
                                .unwrap_or(3000),
                        );
                    let msg = loop {
                        match rx.try_recv() {
                            Ok(m) => break Some(m),
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                if std::time::Instant::now() >= spin_until {
                                    break None;
                                }
                                std::hint::spin_loop();
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => break None,
                        }
                    };
                    let msg = match msg {
                        Some(m) => m,
                        None => match rx.recv() {
                            Ok(m) => m,
                            Err(_) => break,
                        },
                    };
                    match msg {
                        Msg::Job(job, done) => {
                            unsafe { run_task(&job) };
                            let _ = done.send(());
                        }
                        Msg::Quit => break,
                    }
                })
                .map_err(|e| format!("cpu-share thread spawn: {e}"))?;'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('spin wait added')
