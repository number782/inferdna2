p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
old='''            if layer > 0 {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
            }
            let router = self.read_router();'''
new='''            if layer > 0 {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
                if dbg && layer <= 2 {
                    self.dbg_dump(cmd, &format!("L{layer}_x"), &self.x, cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_xn"), &self.xn, cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_router"), &self.router_logits, 8);
                }
            }
            let router = self.read_router();'''
assert old in t
t=t.replace(old,new,1)
# also dump pre-attn x before layer1: place after layer0 dense? already dense_ffn_x; layer1 append_pre_attn input is dense_ffn_x.
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('loop dbg patched')
