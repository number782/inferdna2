p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
old='''            if dbg && layer <= 2 {
                self.dbg_dump(cmd, &format!("L{layer}_ffn_x"), &self.x, cfg.hidden as usize);
            }'''
new='''            if dbg && layer <= 2 {
                self.dbg_dump(cmd, &format!("L{layer}_ffn_x"), &self.x, cfg.hidden as usize);
                if std::env::var("INF_DBG_FFN").is_ok() {
                    self.dbg_dump(cmd, &format!("L{layer}_moe_h"), &self.moe_h, 6 * ff as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_moe_part"), &self.moe_part, 6 * cfg.hidden as usize);
                    self.dbg_dump(cmd, &format!("L{layer}_moe_part0"), &self.moe_part, 8);
                }
            }'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ok')
