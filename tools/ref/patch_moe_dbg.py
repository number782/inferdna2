p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
# add dbg method before decode_token_ernie
anchor='    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {'
helper='''    fn dbg_dump(&self, cmd: vk::CommandBuffer, tag: &str, buf: &Buffer, n: usize) {
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        copy_to_host(self.vk, cmd, buf, &self.logits_host, n as u64 * 4);
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let v = read_host_f32(self.logits_host_ptr, n);
        let mut mx = 0f32;
        let mut nan = 0usize;
        for &x in &v {
            if !x.is_finite() {
                nan += 1;
            }
            if x.abs() > mx {
                mx = x.abs();
            }
        }
        eprintln!("[dbg] {tag}: nan={nan} maxabs={mx:.4} first4={:?}", &v[..4.min(v.len())]);
    }

'''
assert anchor in t
t=t.replace(anchor, helper+anchor,1)
old='''        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        let lw0 = self.layers[0];
        if !lw0.is_moe {
            let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
            let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
            let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
            self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
        }
        submit(self, cmd)?;
'''
new='''        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).
        let dbg = std::env::var("INF_DBG_ERNIE").is_ok();
        let lw0 = self.layers[0];
        if dbg {
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.append_embed(cmd, token)?;
            submit(self, cmd)?;
            self.dbg_dump(cmd, "embed_x", &self.x, cfg.hidden as usize);
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.append_pre_attn(cmd, 0, pos)?;
            submit(self, cmd)?;
            self.dbg_dump(cmd, "attn_x", &self.x, cfg.hidden as usize);
            self.dbg_dump(cmd, "ffn_xn", &self.xn, cfg.hidden as usize);
            if !lw0.is_moe {
                let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
                let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
                let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
                submit(self, cmd)?;
                self.dbg_dump(cmd, "dense_ffn_x", &self.x, cfg.hidden as usize);
            }
        } else {
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.append_embed(cmd, token)?;
            self.append_pre_attn(cmd, 0, pos)?;
            if !lw0.is_moe {
                let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
                let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
                let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
                self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
            }
            submit(self, cmd)?;
        }
'''
assert old in t
t=t.replace(old,new,1)
t=t.replace('return Err("topk_softmax_bias: bad softmax sum".into());','return Err(format!("topk_softmax_bias: bad softmax sum (max={max} first={:?})", &logits[..4.min(logits.len())]));')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('dbg patched')
