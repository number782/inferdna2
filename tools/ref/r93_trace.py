p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let [sg, su, sd] = self.shared_mats[l];
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);'''
new='''        let [sg, su, sd] = self.shared_mats[l];
        let t_build = Instant::now();
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);'''
assert old in s; s=s.replace(old,new,1)
old='''        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 21);
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {
            eprintln!(
                "[qwen4-gpu] moe l={} ids={:?} total={:.1}ms",
                l,
                ids,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }'''
new='''        self.vk.end_cmd(self.cmd);
        let t_pre_submit = t_build.elapsed().as_secs_f64() * 1000.0;
        let t_wait0 = Instant::now();
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 21);
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {
            eprintln!(
                "[qwen4-gpu] moe l={} ids={:?} copy={:.1}ms build={:.1}ms wait={:.1}ms total={:.1}ms",
                l,
                ids,
                t_copy,
                t_pre_submit,
                t_wait0.elapsed().as_secs_f64() * 1000.0,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('moe trace patched')
