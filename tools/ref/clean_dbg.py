p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
a=t.index('    fn dbg_dump(')
b=t.index('    fn decode_token_ernie(', a)
t=t[:a]+t[b:]
a=t.index('        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).')
b=t.index('        // MoE layers (layer 0 too if a model has no dense lead).', a)
clean='''        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).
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
t=t[:a]+clean+t[b:]
old='''                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
                if dbg && layer <= 2 {
                    self.dbg_dump(cmd, &format!("L{layer}_x"), &self.x, cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_xn"), &self.xn, cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_router"), &self.router_logits, 8);
                }
            }
            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
            if dbg && layer <= 2 {
                eprintln!("[dbg] L{layer} ids={:?} ws={:?}", ids, ws);
            }
'''
new='''                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
            }
            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
'''
if old in t: t=t.replace(old,new,1)
else: print('WARN route debug block not found')
old='''            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
            if dbg && layer <= 2 {
                self.dbg_dump(cmd, &format!("L{layer}_ffn_x"), &self.x, cfg.hidden as usize);
                if std::env::var("INF_DBG_FFN").is_ok() {
                    self.dbg_dump(cmd, &format!("L{layer}_moe_h"), &self.moe_h, 6 * cfg.moe_ffn as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_moe_part"), &self.moe_part, 6 * cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_moe_part0"), &self.moe_part, 8);
                }
            }
        }'''
new='''            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
        }'''
if old in t: t=t.replace(old,new,1)
else: print('WARN ffn debug block not found')
t=t.replace('''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        let skip_exp = std::env::var("INF_DBG_NO_EXP").is_ok();
        let n_use = slots.len().min(8);''','''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        let n_use = slots.len().min(8);''')
t=t.replace('''        if !skip_exp {
        let gu = match lw.gate.ty {''','''        let gu = match lw.gate.ty {''')
t=t.replace('''        barrier(self.vk, cmd);
        }
        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if std::env::var("INF_DBG_NO_SHEXP").is_ok() {
            return Ok(());
        }
        if let Some(sh) = lw.shexp {''','''        barrier(self.vk, cmd);
        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if let Some(sh) = lw.shexp {''')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('cleaned; left INF_DBG:',t.count('INF_DBG'),'dbg_dump:',t.count('dbg_dump'),'let dbg:',t.count('let dbg'))
