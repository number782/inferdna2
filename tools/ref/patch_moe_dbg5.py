p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
old='''        eprintln!("[dbg] {tag}: nan={nan} maxabs={mx:.4} first4={:?}", &v[..4.min(v.len())]);
    }'''
new='''        eprintln!("[dbg] {tag}: nan={nan} maxabs={mx:.4} first4={:?}", &v[..4.min(v.len())]);
        if tag == "L1_xn" || tag == "L1_moe_h" || tag == "L1_moe_part" {
            let mut b = Vec::with_capacity(v.len() * 4);
            for x in &v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            let _ = std::fs::write(format!("tools/ref/dbg_{tag}.bin"), b);
        }
    }'''
assert old in t
t=t.replace(old,new,1)
old='''            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
            if let Some(c) = self.calib.as_mut() {'''
new='''            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
            if dbg && layer <= 2 {
                eprintln!("[dbg] L{layer} ids={:?} ws={:?}", ids, ws);
            }
            if let Some(c) = self.calib.as_mut() {'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('dump patched')
