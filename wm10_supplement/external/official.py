"""One HumanTracker run at a time. --smoke selects one motion in an isolated output folder."""
from pathlib import Path
import os,sys,argparse,subprocess,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import *
from run import guard,idle,env_for,stamp

def summarize(result,manifest):
    rows=result['per_trajectory']
    assert result['termination_metric']=='whole_body' and len(rows)==len(manifest)
    assert sorted(r['traj_id'] for r in rows)==list(range(len(rows)))
    groups={}
    for row in rows:
        ref=manifest[row['traj_id']]
        if row.get('error') or not math.isfinite(float(row['score'])):raise ValueError(row)
        assert row['category']==ref['category'] and row['file_name']==Path(ref['path']).name
        ratio=float(row['length_ratio'])
        assert 0<=ratio<=1
        for g in ('overall',row['category']):
            stat=groups.setdefault(g,dict(n=0,success=0))
            stat['n']+=1
            stat['success']+=int(ratio>=1.)
    return groups

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name',choices=['sonic','hgpt']+[k for k in WEIGHTMAP if k.rsplit('_s',1)[0] in MAIN])
    ap.add_argument('--repo',type=Path,default=Path(os.getenv('HT_REPO',ROOT/'vendor/HumanTracker')))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    if a.check and a.execute:ap.error('Choose --check or --execute')
    repo=a.repo.resolve()
    src=DATA/'humantracker_sources'
    ours=a.name not in ('sonic','hgpt')
    tracker='wm10' if ours else a.name
    folder=OUT/('official_smoke' if a.smoke else 'official')/a.name
    output=folder/'result.json'
    rev=read(ROOT/'external/revisions.json')['HumanTracker']
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve().with_name('ht_entry.py')),'--tracker',tracker,
        '--mocap_path',str(src/'test'),'--test_json',str(src/'official_test.json'),'--workers','1',
        '--termination_metric','whole_body','--output_json',str(output)]
    if ours:cmd.extend(['--wm10_model',a.name])
    if a.smoke:cmd.extend(['--max_trajs','1'])
    print('HumanTracker',rev,'\n',*cmd)
    if not (a.check or a.execute):return
    if not __debug__:raise SystemExit('Use normal Python')
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=rev:
        raise ValueError('Review HumanTracker revision before running')
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','src/humantracker/eval'],text=True).strip():
        raise ValueError('Check local changes to official evaluation code')
    idx=read(PAPER/'evaluation/zero_shot/paper_index.json')
    if sha(src/'official_test.json')!=idx['manifest_sha256']:raise ValueError('Test manifest differs from paper')
    manifest=read(src/'official_test.json')
    index={x['path']:x for b in idx['batches'].values() for x in b}
    assert len(index)==len(manifest)==2500
    if a.smoke:manifest=manifest[:1]
    assets=[repo/'storage/assets/unitree_g1_5010/scene_mjx_track_papergray.xml',repo/'storage/checkpoints/reward_model/best.pt']
    ck=repo/'storage/checkpoints/trackers'
    if tracker=='sonic':assets+=[ck/'sonic_v1_1/model_encoder.onnx',ck/'sonic_v1_1/model_decoder.onnx']
    if tracker=='hgpt':assets+=[ck/'hgpt/pns_wo_priv264.onnx']
    if ours:
        model=WEIGHTMAP[a.name]
        ema=WEIGHTS/model['local_relative']
        if sha(ema)!=model['sha256']:raise ValueError(ema)
        robot=DATA/'g1_description/g1_29dof.xml'
        if sha(robot)!=idx['mjcf_sha256']:raise ValueError(robot)
        assets+=[ema,robot]
    hashes={str(f):sha(f) for f in assets}
    for r in manifest:
        clip=src/'test'/r['path']
        assert sha(clip)==index[r['path']]['sha256'] and index[r['path']]['category']==r['category']
    print('Files verified',len(manifest))
    if not a.execute:return
    with guard():
        OUT.mkdir(parents=True,exist_ok=True)
        uuid=idle(OUT)
        folder.mkdir(parents=True,exist_ok=False)
        runtime=build(a.name.rsplit('_s',1)[0],folder/'runtime',False) if ours else folder
        env=env_for(uuid,runtime)
        env['PYTHONPATH']=os.pathsep.join(map(str,[repo/'src',runtime/'src',ROOT]))
        env['WM10_HT']='single'
        save(folder/'protocol.json',dict(name=a.name,tracker=tracker,commit=rev,weights=hashes,cmd=cmd,
             adapter=sha(ROOT/'external/wm10_backend.py') if ours else None,start=stamp(),smoke=a.smoke,gpu=uuid))
        with (folder/'official.log').open('x') as log:
            subprocess.run(cmd,cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        summary=summarize(read(output),manifest)
        save(folder/'verified.json',dict(name=a.name,groups=summary,sha256=sha(output),end=stamp(),smoke=a.smoke))
        print(summary)
        from run import refresh
        refresh()
if __name__=='__main__':main()
