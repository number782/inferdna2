p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
a=t.index('/// Persistent worker pool')
b=t.index('#[cfg(test)]\nmod tests {', a)
new = r'''/// Persistent worker pool (threads spawned once per MoeEngine). Each worker has
/// its own channel so all workers can wait concurrently; jobs are assigned
/// round-robin across workers (tasks are row chunks of similar cost).
pub struct CpuPool {
    senders: Vec<Sender<Msg>>,
    done_tx: Sender<()>,
    done_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
}

impl CpuPool {
    pub fn new(threads: usize) -> Result<Self, String> {
        let n = threads.max(1);
        let mut senders = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);
        let (done_tx, done_rx) = channel::<()>();
        for t in 0..n {
            let (tx, rx) = channel::<Msg>();
            let done = done_tx.clone();
            let h = std::thread::Builder::new()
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
                .map_err(|e| format!("cpu-share thread spawn: {e}"))?;
            senders.push(tx);
            handles.push(h);
        }
        Ok(Self {
            senders,
            done_tx,
            done_rx,
            handles,
        })
    }

    pub fn threads(&self) -> usize {
        self.handles.len()
    }

    /// Run all jobs to completion; each job writes its own `out` slice.
    pub fn run(&mut self, jobs: Vec<CpuTask>) {
        let n = jobs.len();
        if n == 0 || self.senders.is_empty() {
            return;
        }
        let w = self.senders.len();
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
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        for tx in self.senders.drain(..) {
            let _ = tx.send(Msg::Quit);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

'''
t=t[:a]+new+t[b:]
# remove mutex imports
t=t.replace('use std::sync::mpsc::{channel, Receiver, Sender};\nuse std::sync::{Arc, Mutex};\n','use std::sync::mpsc::{channel, Receiver, Sender};\n')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('pool refactored')
