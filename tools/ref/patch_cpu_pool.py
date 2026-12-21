p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('''pub struct CpuPool {
    tx: Option<Sender<Msg>>,
    done_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
}''','''pub struct CpuPool {
    tx: Option<Sender<Msg>>,
    done_tx: Sender<()>,
    done_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
}''')
t=t.replace('''        Ok(Self {
            tx: Some(tx),
            done_rx,
            handles,
        })''','''        Ok(Self {
            tx: Some(tx),
            done_tx,
            done_rx,
            handles,
        })''')
old='''    /// Run all jobs to completion; each job writes its own `out` slice.
    pub fn run(&self, jobs: Vec<CpuJob>) {
        if jobs.is_empty() {
            return;
        }
        let n = jobs.len();
        if let Some(tx) = &self.tx {
            for j in jobs {
                tx.send(Msg::Job(j, {
                    // Every worker sends exactly one completion per job on the
                    // shared done channel; the sender is not needed per job, so
                    // use the pool's shared clone via a fresh send? Use done_tx
                    // cloned into the job message by a helper channel below.
                    let (dtx, _) = channel::<()>();
                    dtx
                }))
                .ok();
            }
        }
        let _ = n;
    }'''
new='''    /// Run all jobs to completion; each job writes its own `out` slice.
    pub fn run(&mut self, jobs: Vec<CpuJob>) {
        if jobs.is_empty() {
            return;
        }
        let n = jobs.len();
        if let Some(tx) = &self.tx {
            for j in jobs {
                if tx.send(Msg::Job(j, self.done_tx.clone())).is_err() {
                    break;
                }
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
t=t.replace('''    pub out: *mut f32,
    pub input_supported: bool,
}''','''    pub out: *mut f32,
}''')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('pool fixed')
