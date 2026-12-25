"""Local, process-only adapter for the pinned BeyondMimic Isaac Lab release.

Keep its PPO, observations, rewards and reset noise. Construct adaptive bins
within each motion. Never use the last pose as a random starting frame.
"""
import os, sys, json, math, inspect, textwrap
from pathlib import Path

def layout(lengths, width=50):
    if width<1 or not lengths or any(n<2 for n in lengths):
        raise ValueError('Empty or too short motion')
    starts, sizes, frame_bins, limits = [], [], [], []
    for n in lengths:
        base=len(limits)
        limits.extend([base+n]*n)
        for k in range(0,n-1,width):
            starts.append(base+k)
            sizes.append(min(width,n-1-k))
            frame_bins.extend([len(starts)-1]*sizes[-1])
        frame_bins.append(len(starts)-1)
    return starts,sizes,frame_bins,limits

def pack(files,dest):
    import numpy as np
    if len(files)!=40 or len(set(files))!=40:raise ValueError('40 unique motions required')
    arrays={}
    for k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w'):
        batch=[]
        for path in files:
            with np.load(path,allow_pickle=False) as data:
                x=np.asarray(data[k],dtype=np.float32)
                if not np.isfinite(x).all() or float(data['fps'].item())!=50:raise ValueError(path)
                batch.append(x)
        if k=='joint_pos':
            lengths=[len(x) for x in batch]
            layout(lengths)
        if [len(x) for x in batch]!=lengths:raise ValueError(k)
        arrays[k]=np.concatenate(batch)
    with dest.open('xb') as out:np.savez(out,**arrays,fps=np.array([50]),clip_lengths=lengths)
    return lengths

def sample(self,env_ids):
    import torch
    ids=torch.as_tensor(env_ids,dtype=torch.long,device=self.device)
    failed=self._env.termination_manager.terminated[ids]
    bins=self._wm_bins[self.time_steps[ids]]
    self._current_bin_failed.scatter_add_(0,bins,failed.float())
    prob=self.bin_failed_count+self.cfg.adaptive_uniform_ratio/self.bin_count
    prob=prob/prob.sum()
    selected=torch.multinomial(prob,len(ids),replacement=True)
    self.time_steps[ids]=self._wm_start[selected]+(torch.rand(len(ids),device=self.device)*self._wm_size[selected]).long()
    self.metrics['sampling_entropy'][:]=-(prob*(prob+1e-12).log()).sum()/math.log(self.bin_count)
    top,idx=prob.max(0)
    self.metrics['sampling_top1_prob'][:]=top
    self.metrics['sampling_top1_bin'][:]=idx.float()/self.bin_count

def advance(self):
    """Return a reset list before indexing the following clip or a past-end frame."""
    import torch
    last=self.time_steps+1>=self._wm_limits[self.time_steps]
    self.time_steps.add_((~last).long())
    return torch.where(last)[0]

def adapt_update(code):
    original='        self.time_steps += 1\n        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]'
    # Source has been dedented from its Python class.
    original=original.replace('        ','    ')
    if code.count(original)!=1:raise ValueError('Check upstream motion boundary implementation')
    return code.replace(original,'    env_ids = wm_advance(self)')

def install(cfg):
    from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
    import torch
    if cfg.commands.motion.class_type is not MotionCommand:raise ValueError('Unexpected motion command')
    if not math.isclose(cfg.decimation*cfg.sim.dt,.02):raise ValueError('Expected 50 Hz control')
    cfg.commands.motion.motion_file=str(Path('motions_40.npz').resolve())
    init=MotionCommand.__init__
    def setup(self,cfg,env):
        init(self,cfg,env)
        if self.cfg.adaptive_kernel_size!=1 or self.cfg.adaptive_uniform_ratio<=0:raise ValueError('Expected default sampler')
        if self.motion.time_step_total!=sum(LENGTHS) or self.motion._body_pos_w.shape[1]!=len(self.robot.body_names):
            raise ValueError('Check Isaac Lab G1 body order and motion conversion')
        self._wm_start,self._wm_size,self._wm_bins,self._wm_limits=[
            torch.tensor(x,dtype=torch.long,device=self.device) for x in layout(LENGTHS)]
        self.bin_count=len(self._wm_start)
        self.bin_failed_count=torch.zeros(self.bin_count,device=self.device)
        self._current_bin_failed=torch.zeros_like(self.bin_failed_count)
        Path('isaac_order.json').write_text(json.dumps(dict(body_names=list(self.robot.body_names),
            joint_names=list(self.robot.joint_names),lengths=LENGTHS,bins=self.bin_count),indent=2))
    fn=MotionCommand._update_command
    ns=dict(fn.__globals__,wm_advance=advance)
    exec(compile(adapt_update(textwrap.dedent(inspect.getsource(fn))),'<wm10-motion>','exec'),ns)
    MotionCommand.__init__=setup
    MotionCommand._adaptive_sampling=sample
    MotionCommand._update_command=ns['_update_command']

def train_source(code):
    start=code.index('    # load the motion file from the wandb registry')
    end=code.index('    # specify directory for logging experiments',start)
    return code[:start]+'    registry_name = None\n    wm_install(env_cfg)\n    agent_cfg.device = args_cli.device\n'+code[end:]

def preflight(repo):
    import ast
    cmd=repo/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py'
    source=cmd.read_text(encoding='utf8')
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='MotionCommand')
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_update_command')
    update=textwrap.dedent('\n'.join(source.splitlines()[fn.lineno-1:fn.end_lineno]))
    compile(adapt_update(update),str(cmd),'exec')
    entry=repo/'scripts/rsl_rl/train.py'
    return entry,compile(train_source(entry.read_text(encoding='utf8')),str(entry),'exec')

if __name__=='__main__':
    if not __debug__ or 'WM10_BEYOND_ROOT' not in os.environ:raise SystemExit('Use external/lafan.py')
    repo=Path(os.environ['WM10_BEYOND_ROOT'])
    path,code=preflight(repo)
    files=[Path(x) for x in json.loads(Path('motions.json').read_text(encoding='utf8'))]
    LENGTHS=pack(files,Path('motions_40.npz'))
    sys.path.insert(0,str(path.parent))
    sys.argv[0]=str(path)
    exec(code,dict(__name__='__main__',__file__=str(path),wm_install=install))
