"""Paper replay with one frozen policy, separate from the official simulator. Use run.py."""
from protocol import *
import sys
def adapter(t,out):
    src=PAPER/'evaluation/zero_shot/evaluate.py'
    index=src.with_name('paper_index.json')
    assert sha(src)==SOURCE['zero_source'] and sha(index)==SOURCE['zero_index']
    assert sha(PAPER/'runtimes/RT01/strict.py')==SOURCE['paper_strict']
    # The portable package added import os and a configurable upstream path.
    code=src.read_text(encoding='utf8')
    for old,new,count in [
        ("name.startswith('RT01_')","name.startswith(('RT01_', 'LS02_'))",2),
        ('assert sha(st.__file__) == INDEX["strict_sha256"]','assert sha(st.__file__) == PORTABLE',1),
        ('assert set(CKS) == {f"{model}_s{seed}" for model in ("B00","RT01") for seed in (1,2,3)}',
         'assert len(CKS)==1 and set(CKS)=={selected}',1),
        ('Verified all six checkpoints','Verified selected checkpoint',1),
        ("script_sha256=sha(__file__)","script_sha256=sha(driver),paper_script_sha256=sha(__file__)",1),
        ('training_seeds=[1,2,3]','training_seeds=[selected_seed]',1)
    ]:
        assert code.count(old)==count,old
        code=code.replace(old,new)
    name=t['model']+'_s'+str(t['seed'])
    ns=dict(__name__='paper_replay',__file__=str(src),driver=__file__,selected=name,selected_seed=t['seed'],PORTABLE=SOURCE['paper_strict'])
    exec(compile(code,str(src),'exec'),ns)
    if name in ns['CKS']:assert ns['CKS'][name][1]==t['sha256']
    ns.update(CKS={name:(WEIGHTS/t['required'],t['sha256'])},OUT=out)
    return ns
def main(t,folder):
    out=folder/'raw'
    z=adapter(t,out)
    jobs=z['plan']()
    z['verify_inputs'](jobs)
    z['load_runtime']()
    out.mkdir()
    name=z['selected']
    groups={}
    with z['torch'].no_grad():
        for key,rows in jobs.items():
            z['run_batch'](key,rows,[name])
            r=read(out/(key+'.json'))
            assert r['files']==rows and r['models'][name]['checkpoint_sha256']==t['sha256']
            for x,y in zip(rows,r['models'][name]['clips'],strict=True):
                if y['nonfinite']:raise ValueError('Nonfinite state: '+x['path'])
                for group in ('overall',x['category']):
                    stat=groups.setdefault(group,dict(n=0,full_length=0,strict=0))
                    stat['n']+=1
                    stat['full_length']+=int(y['official_success'])
                    stat['strict']+=int(y['success'])
            z['gc'].collect()
            z['torch'].cuda.empty_cache()
    assert groups['overall']['n']==2500 and len(groups)==5
    save(folder/'metrics.json',dict(model=name,total=2500,source='paper replay only',groups=groups))
if __name__=='__main__':
    if len(sys.argv)!=3 or os.getenv('WM10_JOB')!=sys.argv[1] or not __debug__:raise SystemExit(__doc__)
    main(tasks()[sys.argv[1]],Path(sys.argv[2]))
