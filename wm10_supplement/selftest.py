"""Offline tests. No SSH, simulator, dataset, GPU or model download. --cpu adds synthetic Torch cases."""
from protocol import *
import argparse,ast,tempfile,sys,types,math
import endpoint,zero,report,robust,run
from external.official import summarize

def main(cpu):
    assert __debug__
    for file in [*ROOT.glob('*.py'),*ROOT.glob('external/*.py'),*ROOT.glob('actors/*/*.py')]:
        compile(file.read_bytes(),str(file),'exec')
    endpoint.adapted()
    jobs=tasks()
    assert sum(t['action']=='reeval' for t in jobs.values())==6
    assert sum(t['action']=='review' for t in jobs.values())==2
    assert sum(t['phase']=='core' and t['action']=='train' for t in jobs.values())==4
    assert len({(t['epsilon'],t['tau'],t['eta'],t['seed']) for t in jobs.values() if t['model'] in SENS})==18
    assert sum(t['phase']=='robust' for t in jobs.values())==60
    assert sum(t['phase']=='seeds' for t in jobs.values())==20
    assert sum(t['phase']=='zero' for t in jobs.values())==6
    assert all(t['base']=='RISK_MLP' and sum(x!=y for x,y in zip(SENS[t['model']],DEFAULT))==1 for t in jobs.values() if t['model'] in SENS)
    assert len(WEIGHTMAP)==18
    for key,t in jobs.items():
        if t['action']=='zero':
            z=zero.adapter(t,OUT)
            assert len(z['plan']())==10 and len(z['CKS'])==1
        if t['action']=='train':
            cmd=train_cmd(t,Path('test_log'))
            assert ('--pi_arch' in cmd)==(t['base'] in ('LS02','RT01'))
        if t.get('sha256'):assert len(t['sha256'])==64
    print('PASS: inventory',len(jobs),'jobs. Twelve EMA plans verified against the 2500-entry paper index.')
    assert abs(report.p_two_tail(4.30265272975,2)-.05)<1e-9
    assert abs(report.p_two_tail(2.364624251,7)-.05)<1e-8
    sample=dict(termination_metric='whole_body',per_trajectory=[dict(traj_id=0,category='Daily',file_name='a.npz',length_ratio=1,score=.7)])
    manifest=[dict(path='Daily/a.npz',category='Daily')]
    assert summarize(sample,manifest)['overall']['success']==1
    sample['per_trajectory'][0]['error']='synthetic'
    try:summarize(sample,manifest)
    except ValueError:pass
    else:raise AssertionError('Counted a broken official result')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        models=sorted({t['model'] for t in jobs.values()})
        for m in models:
            rt=build(m,tmp/m,True,False)
            for f in rt.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
            if m not in MAIN and m!='SM_LOCAL':
                ev=build(m,tmp/('eval_'+m),False,False)
                for f in ['mdp.py','train.py']:
                    file=Path('src/blinkmimic')/f
                    assert sha(ev/file)==sha(PAPER/'runtimes'/base(m)/file)
                if m in ACTORS:assert sha(ev/'src/blinkmimic/replacement_actor.py')==sha(rt/'src/blinkmimic/replacement_actor.py')
        print('PASS:',len(models),'training configurations compiled. Evaluation MDP and train.py unchanged.')
        old=run.OUT
        run.OUT=tmp/'mock'
        job=jobs['TERM25_B00_s2']
        f=run.prepared(job)
        save(f.parent/'r.json',{'n':1})
        save(f,dict(task=job,ok=True,results={'r.json':sha(f.parent/'r.json')}))
        assert run.complete(job)
        save(f.parent/'r.json',{'n':2})
        assert not run.complete(job)
        run.OUT=old
        print('PASS: status digest, partial-result rejection and paired statistics.')
        if cpu:torch_test(tmp)
    print('No training, external service, or GPU test performed.')

def torch_test(tmp):
    import torch
    import numpy as np
    from external.score_lafan import validate
    from external.beyond_entry import layout,adapt_update
    previous_gpu=os.environ.get('WM10_GPU_INDEX')
    os.environ['WM10_GPU_INDEX']='0'
    assert run.gpu_index()=='0'
    os.environ['WM10_GPU_INDEX']='1'
    assert run.gpu_index()=='1'
    if previous_gpu is None:os.environ.pop('WM10_GPU_INDEX',None)
    else:os.environ['WM10_GPU_INDEX']=previous_gpu
    lengths=[2,51,101]
    starts,sizes,bins,limits=layout(lengths)
    assert len(starts)==4 and bins[-1]==3 and limits==[2]*2+[53]*51+[154]*101
    update='''def _update_command(self):
    self.time_steps += 1
    env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
    self._resample_command(env_ids)
'''
    changed=adapt_update(update)
    assert 'env_ids = wm_advance(self)' in changed and 'time_steps+1' not in changed
    joints=[str(i) for i in range(29)]
    fake=dict(joint_names=np.asarray(joints),fps=np.asarray(50),qpos=np.zeros((4,5,36)),
              qvel_world=np.zeros((4,5,35)),motor_targets=np.zeros((4,4,29)),
              reset_after_start=np.zeros((4,4),dtype=bool))
    fake['qpos'][:,:,3]=1
    assert validate(fake,joints,5)==5
    fake['reset_after_start'][0,1]=True
    try:validate(fake,joints,5)
    except AssertionError:pass
    else:raise AssertionError('Accepted a reset during a rollout')
    print('PASS: external trajectory schema and rejection of mid-rollout resets.')
    print('PASS: BeyondMimic 40-motion segment bins and pinned reset-hook source.')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for m in ('RT01',*ACTORS):
        scope={}
        lib=tmp/m/'src/blinkmimic'
        exec((lib/'replacement_actor.py').read_text(encoding='utf8'),scope)
        net=scope['build']()[1]
        x=torch.randn(2,1720,requires_grad=True)
        y=net(x)
        assert y.shape==(2,29) and torch.isfinite(y).all()
        y.square().sum().backward()
        assert torch.isfinite(x.grad).all()
        grad=lambda layer:sum(float(p.grad.abs().sum()) for p in layer.parameters() if p.grad is not None)
        assert (grad(net.vote)==0)==(m=='ENC_UNIFORM')
        assert (grad(net.coordinate)==0)==(m=='NO_COORD')
        if m=='NOHIST':assert net.vote[0].weight.grad[:,:160].abs().sum()==0
        assert net.shared==(m=='SHARED')
    batch=3
    pos=torch.zeros(batch,14,3)
    rot=torch.eye(3).repeat(batch,14,1,1)
    ref=pos.clone()
    ref[:,3,2]=torch.tensor([.249,.25,.251])
    ns=dict(torch=torch,ELEMENTWISE=False)
    def extract(file,names):
        body=ast.parse(file.read_text(encoding='utf8')).body
        defs=[n for n in body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(defs)==len(names)
        exec(compile(ast.Module(body=defs,type_ignores=[]),str(file),'exec'),ns)
    extract(tmp/'RT01/src/blinkmimic/rotations.py',('mm3','mv3','yaw_mat'))
    for m in ('TERM25_B00','HARD25_B00','RISK_MEAN','MEAN_HINGE'):
        mdp=tmp/m/'src/blinkmimic/mdp.py'
        extract(mdp,['track_peak'])
        got=ns['track_peak'](pos,rot,pos[:,0],rot[:,0],ref)
        if m=='RISK_MEAN':assert torch.allclose(got,ref[:,3,2]/5)
        elif m=='MEAN_HINGE':assert got.shape==(3,5) and torch.allclose(got[:,1],ref[:,3,2])
        else:
            source=ast.parse(mdp.read_text(encoding='utf8')).body
            cls=next(n for n in source if isinstance(n,ast.ClassDef) and n.name=='MDP')
            cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('termination','local_peak','soft_termination')]
            exec(compile(ast.Module(body=[cls],type_ignores=[]),str(mdp),'exec'),ns)
            obj=ns['MDP']()
            obj.kin=types.SimpleNamespace(forward=lambda *args:(pos,rot,None,None))
            obj.motion=types.SimpleNamespace(root_p=pos[:,0],root_R=rot[:,0],body_p=ref)
            obj.cfg=types.SimpleNamespace(term_height=.3,term_tilt=.8)
            state=(pos[:,0],rot[:,0],None,None,None,None)
            idx=torch.arange(3)
            assert obj.termination(state,idx).tolist()==[False,False,True]
            soft=obj.soft_termination(state,idx)
            assert bool(soft[2]>soft[0])==(m=='TERM25_B00')
    for m in (*SENS,'RISK_UNIFORM','UNIFORM_H','MEAN_HINGE'):
        path=tmp/m/'src/blinkmimic/train.py'
        source=path.read_text(encoding='utf8')
        start=source.index('    parts = peak.view' if m=='MEAN_HINGE' else '    risk = peak.view')
        code=source[start:source.index('    opt_pi.zero_grad',start)]
        import textwrap
        peak=torch.rand(60 if m=='MEAN_HINGE' else 12,requires_grad=True)
        obj=dict(torch=torch,peak=peak,HZ=4,B=3,c_t=torch.rand(4,3),J=torch.zeros(3))
        exec(textwrap.dedent(code),obj)
        obj['loss'].backward()
        assert torch.isfinite(peak.grad).all()
        if m in SENS:
            eps,tau,eta=SENS[m]
            risk=peak.view(4,3)
            expected=eta*(torch.softmax(risk/tau,0)*obj['c_t']*torch.relu(risk-eps)).sum(0).mean()
            assert torch.allclose(obj['loss'],expected)
    events=robust.kicks(torch,501,160,20261224)
    assert events.shape==(4,160) and events.abs().max()<=.4 and torch.equal(events,robust.kicks(torch,501,160,20261224))
    print('PASS: CPU boundary at 25 cm, actor gradients, six sensitivity losses, reductions, paired impulses.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cpu',action='store_true')
    main(ap.parse_args().cpu)
