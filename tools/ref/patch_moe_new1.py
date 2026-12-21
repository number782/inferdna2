p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('''        if cfg.arch != "qwen3moe" {
            return Err(format!("MoeEngine: unsupported MoE arch '{}'", cfg.arch));
        }''','''        if cfg.arch != "qwen3moe" && cfg.arch != "ernie4_5-moe" {
            return Err(format!("MoeEngine: unsupported MoE arch '{}'", cfg.arch));
        }''')
t=t.replace('''        if h > 2048 {
            return Err(format!("hidden {h} > 2048 not supported by rmsnorm kernel"));
        }''','''        if h > 4096 {
            return Err(format!("hidden {h} > 4096 not supported by rmsnorm kernel"));
        }''')
t=t.replace('''        let max_gate = layers.iter().map(|l| l.gate.expert_bytes).max().unwrap();
        let max_up = layers.iter().map(|l| l.up.expert_bytes).max().unwrap();
        let max_down = layers.iter().map(|l| l.down.expert_bytes).max().unwrap();''','''        let moe_layers: Vec<&MoeLayer> = layers.iter().filter(|l| l.is_moe).collect();
        if moe_layers.is_empty() {
            return Err("MoeEngine: no MoE layers found".into());
        }
        let max_gate = moe_layers.iter().map(|l| l.gate.expert_bytes).max().unwrap();
        let max_up = moe_layers.iter().map(|l| l.up.expert_bytes).max().unwrap();
        let max_down = moe_layers.iter().map(|l| l.down.expert_bytes).max().unwrap();''')
t=t.replace('''        for layer in 0..cfg.n_layers {
            for (role, suffix) in [
                ("gate", "ffn_gate_exps.weight"),''','''        for layer in 0..cfg.n_layers {
            if !layers[layer as usize].is_moe {
                continue;
            }
            for (role, suffix) in [
                ("gate", "ffn_gate_exps.weight"),''')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('patched geometry/arena')
