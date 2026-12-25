"""Keep separate actor snapshots without changing the upstream training update or editing its files."""
import os,sys
if __name__=='__main__':
    if 'WM10_EXT_SEED' not in os.environ:raise SystemExit('Use external/lafan.py')
    import random,inspect,textwrap,numpy as np,torch
    seed=int(os.environ['WM10_EXT_SEED'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    from supermimic.scripts.train import main
    from supermimic.runners.supermimic_runner import SuperMimicRunner
    fn=SuperMimicRunner.run
    code=textwrap.dedent(inspect.getsource(fn))
    anchor='if step % self.cfg.save_interval == 0:'
    assert code.count(anchor)==1
    line=next(x for x in code.splitlines() if anchor in x)
    pad=line[:line.index(anchor)]
    capture=pad+'if (step+1)%1000==0 or step+1 in (3500,self.cfg.max_iterations):\n'
    capture+=pad+'  torch.save(self.policy_learner.actor.state_dict(), f"policy_{step+1:06d}.pt")\n'
    env=dict(fn.__globals__)
    exec(compile(code.replace(line,capture+line),'<SuperMimic snapshot hook>','exec'),env)
    SuperMimicRunner.run=env['run']
    main()
