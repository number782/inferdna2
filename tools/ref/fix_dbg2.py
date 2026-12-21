p=r'crates\inferdna2-engine\src\qwen35moe.rs'
t=open(p,encoding='utf-8').read()
old='''            let router = self.layer_attn_router(l, pos)?;
            if dbg && (l == 0 || l == 1) {
                let xv = self.dbg_read(self.x.buffer, 8);
                let xnv = self.dbg_read(self.xn.buffer, 8);
                let r = &router[..6];
                let nan = router.iter().any(|v| !v.is_finite());
                eprintln!("[dbg] L{l} pre-ffn x={:?} xn={:?} router[0..6]={:?} router_nan={}", xv, xnv, r, nan);
            }
            let (ids, ws) = topk_softmax(&router, p.n_used)?;
            if dbg && (l == 0 || l == 1) {
                eprintln!("[dbg] L{l} ids={:?} ws={:?}", ids, ws);
            }
            self.layer_ffn(l, &ids, &ws)?;
            if dbg && (l == 0 || l == 1 || l == 39) {
                let xv = self.dbg_read(self.x.buffer, 8);
                let mv = self.dbg_read(self.moe_h.buffer, 8);
                let pv = self.dbg_read(self.moe_part.buffer, 8);
                let sv = self.dbg_read(self.shared_out.buffer, 8);
                eprintln!("[dbg] L{l} post-ffn x={:?} moe_h={:?} moe_part={:?} shared={:?}", xv, mv, pv, sv);
            }'''
new='''            let router = self.layer_attn_router(l, pos)?;
            let router_nan = router.iter().any(|v| !v.is_finite());
            if dbg && router_nan {
                let xv = self.dbg_read(self.x.buffer, 4);
                let xnv = self.dbg_read(self.xn.buffer, 4);
                eprintln!("[dbg] L{l} pre-ffn router has NaN; x={:?} xn={:?}", xv, xnv);
            }
            let (ids, ws) = topk_softmax(&router, p.n_used)?;
            if dbg && (l == 0 || l == 1) {
                eprintln!("[dbg] L{l} ids={:?} ws={:?}", ids, ws);
            }
            self.layer_ffn(l, &ids, &ws)?;
            if dbg {
                let xv = self.dbg_read(self.x.buffer, 4);
                let bad = xv.iter().any(|v| !v.is_finite());
                if bad {
                    let mv = self.dbg_read(self.moe_h.buffer, 4);
                    let pv = self.dbg_read(self.moe_part.buffer, 4);
                    let sv = self.dbg_read(self.shared_out.buffer, 4);
                    let gnv = self.dbg_read(self.gn.buffer, 4);
                    eprintln!("[dbg] L{l} post-ffn NONFINITE x={:?} moe_h={:?} moe_part={:?} shared={:?} gn={:?}", xv, mv, pv, sv, gnv);
                    break;
                }
            }'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('dbg updated')
