p=r'crates\inferdna2-engine\src\qwen35moe.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('fn dbg_read(&mut self, buf: &Buffer, n: usize) -> Vec<f32> {','fn dbg_read(&mut self, buf: vk::Buffer, n: usize) -> Vec<f32> {')
t=t.replace('cmd, buf.buffer, self.dbg_host.buffer,','cmd, buf, self.dbg_host.buffer,')
import re
t=re.sub(r'self\.dbg_read\(&self\.(\w+), (\d+)\)', r'self.dbg_read(self.\1.buffer, \2)', t)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('patched dbg_read')
