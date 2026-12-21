p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
a=t.index('/// One expert\'s FFN job:')
b=t.index('enum Msg {', a)
new = r'''/// One row-range task of an expert FFN. GateUp computes
/// act[r] = silu(W_gate[r] . x) * (W_up[r] . x); Down computes
/// out[r] = W_down[r] . act. Splitting rows lets one/two missed experts per
/// layer use the whole CPU pool.
pub enum CpuTask {
    GateUp {
        gate: *const u8,
        up: *const u8,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        h: u32,
        x: *const f32,
        act: *mut f32,
        row_start: u32,
        row_end: u32,
    },
    Down {
        down: *const u8,
        down_ty: GgmlType,
        ff: u32,
        act: *const f32,
        out: *mut f32,
        row_start: u32,
        row_end: u32,
    },
}
unsafe impl Send for CpuTask {}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

unsafe fn run_task(t: &CpuTask) {
    match t {
        CpuTask::GateUp {
            gate,
            up,
            gate_ty,
            up_ty,
            h,
            x,
            act,
            row_start,
            row_end,
        } => {
            let xv = std::slice::from_raw_parts(*x, *h as usize);
            let rb_g = row_bytes(*gate_ty, *h);
            let rb_u = row_bytes(*up_ty, *h);
            for r in *row_start..*row_end {
                let g_row = std::slice::from_raw_parts(gate.add(r as usize * rb_g), rb_g);
                let u_row = std::slice::from_raw_parts(up.add(r as usize * rb_u), rb_u);
                let g = dot_row(*gate_ty, g_row, xv);
                let u = dot_row(*up_ty, u_row, xv);
                *act.add(r as usize) = silu(g) * u;
            }
        }
        CpuTask::Down {
            down,
            down_ty,
            ff,
            act,
            out,
            row_start,
            row_end,
        } => {
            let av = std::slice::from_raw_parts(*act, *ff as usize);
            let rb_d = row_bytes(*down_ty, *ff);
            for r in *row_start..*row_end {
                let d_row = std::slice::from_raw_parts(down.add(r as usize * rb_d), rb_d);
                *out.add(r as usize) = dot_row(*down_ty, d_row, av);
            }
        }
    }
}

'''
t=t[:a]+new+t[b:]
t=t.replace('Job(CpuJob, Sender<()>),','Job(CpuTask, Sender<()>),')
t=t.replace('''                        Ok(Msg::Job(job, done)) => {
                            unsafe { run_job(&job) };''','''                        Ok(Msg::Job(job, done)) => {
                            unsafe { run_task(&job) };''')
t=t.replace('pub fn run(&mut self, jobs: Vec<CpuJob>) {','pub fn run(&mut self, jobs: Vec<CpuTask>) {')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('cpu tasks rewritten')
