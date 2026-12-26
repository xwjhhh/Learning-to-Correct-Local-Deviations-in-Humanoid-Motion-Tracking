"""Run the checked-in upstream evaluator from EMA files, with separate endpoint and time-curve results."""
import sys,os,json,csv,hashlib
from pathlib import Path
import torch
D=Path(__file__).resolve().parent
run=Path(sys.argv[1]).resolve();mode=sys.argv[2];group=int(sys.argv[3])
assert mode in ('endpoint','curve','extra')
log=run/'train'
paths=sorted(log.glob('ckpt*.pt')) if mode=='curve' else [log/'ckpt_003500.pt']
def read(p):
    x=torch.load(p,map_location='cpu',weights_only=True)
    config = x['args']
    assert config['robot'] == 'g1' and config['seed'] == int(os.environ['WM10_LOCAL_SEED'])
    assert not config['pi_ema'] and not config.get('pi_ref_skip') and x.get('pi_avg') is None
    assert not config.get('motion_dir') and config['hist'] == config['goal_frames'] == 10
    assert int(p.stem.split('_')[-1])==x['iteration']
    return {k:x[k] for k in ('iteration','pi','args','wall_time')}
history=[read(p) for p in paths]
assert history[-1]['iteration']==3500
src=D/'eval_mem.py'
prog=src.read_text()
def replace_once(old,new):
    global prog
    assert prog.count(old)==1,old
    prog=prog.replace(old,new)
prog=prog[:prog.index('raw=sys.stdin')]+'hist=history\n'+prog[prog.index('assert hist and all'):]
replace_once("a['ckpt_every']==a['ckpt_minutes']==0","a['ckpt_every'] in (100,3500) and a['ckpt_minutes']==0 and a['ckpt_light']")
replace_once('anonymous pipe and RAM, no checkpoint files','EMA checkpoint files')
replace_once("'snapshot_in_memory':True","'snapshot_in_memory':False")
if mode=='curve':replace_once('si={len(hist)-1}','si=set()')
if mode=='extra':prog=prog[:prog.index('\nrows=[]')]+'\n'
sys.argv=[str(src),'--output',str(run/mode),'--train-log',str(log/'train_log.csv'),'--group-size',str(group)]
if mode=='curve':sys.argv+=['--full-curve']
ns=globals().copy()
exec(compile(prog,str(src),'exec'),ns)
status=dict(run=run.name,mode=mode,iterations=[h['iteration'] for h in history],evaluator=hashlib.sha256(prog.encode()).hexdigest())
pi_final=ns['policy'](history[-1]);n=sum(p.numel() for p in pi_final.parameters() if p.requires_grad)
status['policy_params']=n
modelname=run.name.rsplit('_s',1)[0]
assert n==({'MATCH':3668845,'B00':9116477,'RISK_MLP':9116477}.get(modelname,3668849)),n
if mode=='endpoint':
    f=json.loads((run/'endpoint.json').read_text())['snapshots'][-1]
    st=json.loads((run/'endpoint_strict.json').read_text())['3500']
    assert st['total']==160 and not st['nonfinite'] and len(f['per_clip'])==40
    status.update(return_mean=f['norm_return'],passed=st['passed'],failed_replicas=f['failed_replicas'])
elif mode=='extra':
    import extended
    with torch.no_grad():extended.collect(run,ns,pi_final)
else:
    assert len(json.loads((run/'curve.json').read_text())['snapshots'])==35
(run/(mode+'.done.json')).write_text(json.dumps(status,indent=2,allow_nan=False))
print(status)
