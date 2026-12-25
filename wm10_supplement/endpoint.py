"""Internal entry. Use run.py --id NAME, optionally with --execute."""
from protocol import *
import sys
def adapted():
    src=PAPER/'evaluation/diagnostics/evaluate_ac.py'
    code=src.read_text(encoding='utf8')
    for old,new in [
        ('weights_only=False','weights_only=True'),
        ("    return {k:x[k] for k in", """    meta=x['args']
    assert meta['robot']=='g1' and meta['seed']==task['seed']
    assert meta['pi_ema']==(0. if task['model']=='SM_LOCAL' else .995)
    if task['model']=='SM_LOCAL':assert not meta.get('pi_ref_skip') and x.get('pi_avg') is None
    assert not meta.get('motion_dir') and meta['hist']==meta['goal_frames']==10
    assert ((meta.get('pi_spec') or {}).get('actor')=='LS02') == (task['base'] in ('LS02','RT01'))
    if x.get('pi_avg') is not None:
        assert all(torch.equal(v,x['pi_avg']['module.'+k]) for k,v in x['pi'].items())
    return {k:x[k] for k in"""),
        ("a['ckpt_every'] in (100,3500) and a['ckpt_minutes']==0 and a['ckpt_light']",
         "a['ckpt_minutes']==0 and (a['ckpt_every']==0 or (a['ckpt_every'] in (100,3500) and a['ckpt_light']))")]:
        assert code.count(old)==1
        code=code.replace(old,new)
    return compile(code,str(src),'exec'),str(src)
if __name__=='__main__':
    if len(sys.argv)!=3 or os.getenv('WM10_JOB')!=sys.argv[1] or not __debug__:raise SystemExit(__doc__)
    task=tasks()[sys.argv[1]]
    code,src=adapted()
    sys.argv=[src,sys.argv[2],'endpoint','1']
    exec(code,dict(__file__=src,__name__='__main__',task=task))
