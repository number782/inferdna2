p=r'crates\inferdna2-engine\src\qwen35moe.rs'
t=open(p,encoding='utf-8').read()
attn_start=t.index('    /// Phase A of a layer:')
fill_start=t.index('    /// Fill the staging buffer')
old_attn=t[attn_start:fill_start]
fill_end=t.index('    /// Phase B: copy the selected experts')
fill_text=t[fill_start:fill_end]
old_ffn=t[fill_end:t.index('    fn head(&mut self)')]
old_head=t[t.index('    fn head(&mut self)'):t.index('    fn forward_token(&mut self,')]
prefill_idx=t.index('    pub fn prefill(&mut self,')
# transform attn
sa=old_attn
sa=sa.replace('    /// Phase A of a layer: attention/GDN + post-attention norm + router GEMV +\n    /// router logits readback. Leaves `xn` holding the FFN input.\n    fn layer_attn_router(&mut self, l: usize, pos: u32) -> Result<Vec<f32>, String> {\n        let p = self.p;\n        let cmd = self.cmd;\n        self.vk.reset_cmd(cmd);\n        self.vk.begin_cmd(cmd);\n',
'    /// Append layer `l` attention/GDN + post-attention norm + router GEMV +\n    /// router-logits copy into an already-recording command buffer.\n    fn append_attn_router(&mut self, cmd: vk::CommandBuffer, l: usize, pos: u32) -> Result<(), String> {\n        let p = self.p;\n')
tail='        self.vk.end_cmd(cmd);\n        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);\n        let mut r = vec![0f32; p.n_experts];\n        unsafe {\n            std::ptr::copy_nonoverlapping(self.router_ptr as *const f32, r.as_mut_ptr(), p.n_experts);\n        }\n        Ok(r)\n    }\n'
assert tail in sa, 'attn tail not found'
sa=sa.replace(tail,'        Ok(())\n    }\n')
new_attn=sa
read_router='''\n    fn read_router(&self) -> Vec<f32> {\n        let n = self.p.n_experts;\n        let mut r = vec![0f32; n];\n        unsafe {\n            std::ptr::copy_nonoverlapping(self.router_ptr as *const f32, r.as_mut_ptr(), n);\n        }\n        r\n    }\n'''
# transform ffn command body
cmd_part=old_ffn[old_ffn.index('        let cmd = self.cmd;'):]
cmd_part=cmd_part.replace('        let cmd = self.cmd;\n        self.vk.reset_cmd(cmd);\n        self.vk.begin_cmd(cmd);\n','')
tail_ffn='        self.vk.end_cmd(cmd);\n        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);\n        Ok(())\n    }\n'
assert tail_ffn in cmd_part, 'ffn tail not found'
cmd_part=cmd_part.replace(tail_ffn,'        Ok(())\n    }\n')
stage_ffn='''    /// Resolve the selected experts into per-layer LRU cache slots and fill the
    /// host staging buffer with misses (no command recording).
    fn stage_experts(&mut self, l: usize, ids: &[u32]) -> Result<(Vec<usize>, Vec<(usize, usize)>), String> {
        let p = self.p;
        let lw = self.layers[l].clone();
        let n_use = p.n_used;
        let cap = self.cache_cap;
        self.tick += 1;
        let tick = self.tick;
        let mut chosen = vec![0usize; n_use];
        let mut misses: Vec<(usize, usize)> = Vec::new();
        for i in 0..n_use {
            let e = ids[i];
            let hit = self.slot_expert[l].iter().position(|&x| x == e);
            let local = if let Some(s) = hit {
                self.slot_tick[l][s] = tick;
                self.hits += 1;
                s
            } else {
                let s = match self.slot_expert[l].iter().position(|&x| x == u32::MAX) {
                    Some(s) => s,
                    None => {
                        let mut m = 0usize;
                        for j in 1..cap {
                            if self.slot_tick[l][j] < self.slot_tick[l][m] {
                                m = j;
                            }
                        }
                        m
                    }
                };
                self.slot_expert[l][s] = e;
                self.slot_tick[l][s] = tick;
                self.misses += 1;
                misses.push((i, l * cap + s));
                s
            };
            chosen[i] = l * cap + local;
        }
        if !misses.is_empty() {
            self.fill_staging(ids, &misses, &lw)?;
        }
        Ok((chosen, misses))
    }

    /// Append expert copies + routed MoE FFN + shared expert + gated add into an
    /// already-recording command buffer (staging must already hold the misses).
    fn append_ffn(&self, cmd: vk::CommandBuffer, l: usize, chosen: &[usize], ws: &[f32], misses: &[(usize, usize)]) -> Result<(), String> {
        let p = self.p;
        let lw = &self.layers[l];
        let exps = lw.exps;
        let gb = exps.gate_bytes as u32;
        let ub = exps.up_bytes as u32;
        let db = exps.down_bytes as u32;
        let n_use = p.n_used;
'''
# transform head
sh=old_head.replace('    fn head(&mut self) -> Result<(), String> {\n        let h = self.p.hidden as u32;\n        let cmd = self.cmd;\n        self.vk.reset_cmd(cmd);\n        self.vk.begin_cmd(cmd);\n',
'    fn append_head(&self, cmd: vk::CommandBuffer) -> Result<(), String> {\n        let h = self.p.hidden as u32;\n')
tail_head='        self.vk.end_cmd(cmd);\n        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);\n        Ok(())\n    }\n'
assert tail_head in sh, 'head tail not found'
sh=sh.replace(tail_head,'        Ok(())\n    }\n')
new_fwd='''    fn forward_token(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        let p = self.p;
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached; raise --ctx", self.max_ctx));
        }
        if token >= self.cfg.vocab {
            return Err(format!("token id {token} >= vocab {}", self.cfg.vocab));
        }
        let pos = self.pos;
        let t_tok = Instant::now();
        let h0 = self.hits;
        let m0 = self.misses;
        let cmd = self.cmd;
        // Command 1: embedding row + layer 0 attention + router 0 readback.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.dispatch_deq_row(cmd, self.tok_embd.off + token * rb, p.hidden as u32)?;
        barrier(self.vk, cmd);
        self.append_attn_router(cmd, 0, pos)?;
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let mut router = self.read_router();
        // One submit per layer: FFN(l) + attention(l+1) + router(l+1) (or head).
        for l in 0..p.n_layer {
            let (ids, ws) = topk_softmax(&router, p.n_used)?;
            let (chosen, misses) = self.stage_experts(l, &ids)?;
            let cmd = self.cmd;
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.append_ffn(cmd, l, &chosen, &ws, &misses)?;
            if l + 1 == p.n_layer {
                if want_logits {
                    self.append_head(cmd)?;
                }
            } else {
                self.append_attn_router(cmd, l + 1, pos)?;
            }
            self.vk.end_cmd(cmd);
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            if l + 1 < p.n_layer {
                router = self.read_router();
            }
        }
        self.pos += 1;
        if std::env::var("QWEN35MOE_CACHE_DEBUG").is_ok() {
            eprintln!(
                "[qwen35moe] pos={pos} {:.1} ms; experts hits={} misses={} ({:.0}% hit)",
                t_tok.elapsed().as_secs_f64() * 1000.0,
                self.hits - h0,
                self.misses - m0,
                if self.hits + self.misses > 0 {
                    100.0 * self.hits as f64 / (self.hits + self.misses) as f64
                } else {
                    0.0
                }
            );
        }
        Ok(())
    }

'''
new_block = new_attn + read_router + '\n' + fill_text + stage_ffn + cmd_part + '\n' + sh + '\n' + new_fwd
t2 = t[:attn_start] + new_block + t[prefill_idx:]
open(p,'w',encoding='utf-8',newline='\n').write(t2)
print('refactored, len',len(t),'->',len(t2))


