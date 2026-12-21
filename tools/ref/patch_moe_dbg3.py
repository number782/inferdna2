p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
old='''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        let n_use = slots.len().min(8);'''
new='''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        if std::env::var("INF_DBG_NO_EXP").is_ok() {
            return Ok(());
        }
        let n_use = slots.len().min(8);'''
assert old in t
t=t.replace(old,new,1)
old='''        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if let Some(sh) = lw.shexp {'''
new='''        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if std::env::var("INF_DBG_NO_SHEXP").is_ok() {
            return Ok(());
        }
        if let Some(sh) = lw.shexp {'''
assert old in t
t=t.replace(old,new,1)
old='''            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
        }'''
new='''            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
            if dbg && layer <= 2 {
                self.dbg_dump(cmd, &format!("L{layer}_ffn_x"), &self.x, cfg.hidden as usize);
            }
        }'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('toggles patched')
