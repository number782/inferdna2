p=r'crates\inferdna2-engine\src\qwen35moe.rs'
t=open(p,encoding='utf-8').read()
old='''            if dbg && router_nan {
                let xv = self.dbg_read(self.x.buffer, 4);
                let xnv = self.dbg_read(self.xn.buffer, 4);
                eprintln!("[dbg] L{l} pre-ffn router has NaN; x={:?} xn={:?}", xv, xnv);
            }'''
new='''            if dbg && router_nan {
                let xv = self.dbg_read(self.x.buffer, 4);
                let xnv = self.dbg_read(self.xn.buffer, 4);
                let cy = self.dbg_read(self.conv_y.buffer, 4);
                let dout = self.dbg_read(self.delta_out.buffer, 4);
                let gnv = self.dbg_read(self.gn.buffer, 4);
                let qkv_v = self.dbg_read(self.qkv.buffer, 4);
                let zv = self.dbg_read(self.z.buffer, 4);
                let av = self.dbg_read(self.alpha.buffer, 4);
                let bv = self.dbg_read(self.beta.buffer, 4);
                eprintln!("[dbg] L{l} pre-ffn router has NaN; x={:?} xn={:?}", xv, xnv);
                eprintln!("[dbg] L{l} qkv={:?} z={:?} alpha={:?} beta={:?}", qkv_v, zv, av, bv);
                eprintln!("[dbg] L{l} conv_y={:?} delta_out={:?} gn={:?}", cy, dout, gnv);
            }'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('ok')
