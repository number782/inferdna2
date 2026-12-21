p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
old='''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        if std::env::var("INF_DBG_NO_EXP").is_ok() {
            return Ok(());
        }
        let n_use = slots.len().min(8);'''
new='''        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        let skip_exp = std::env::var("INF_DBG_NO_EXP").is_ok();
        let n_use = slots.len().min(8);'''
assert old in t
t=t.replace(old,new,1)
# open brace before 'let gu'
old='''        let gu = match lw.gate.ty {'''
new='''        if !skip_exp {
        let gu = match lw.gate.ty {'''
assert old in t
t=t.replace(old,new,1)
# close brace before shared expert comment
old='''        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if std::env::var("INF_DBG_NO_SHEXP").is_ok() {'''
new='''        }
        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if std::env::var("INF_DBG_NO_SHEXP").is_ok() {'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('toggle patched')
