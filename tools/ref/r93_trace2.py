p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let [sg, su, sd] = self.shared_mats[l];
        let t_build = Instant::now();'''
new='''        let [sg, su, sd] = self.shared_mats[l];
        let t_copy = t_moe.elapsed().as_secs_f64() * 1000.0;
        let t_build = Instant::now();'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
