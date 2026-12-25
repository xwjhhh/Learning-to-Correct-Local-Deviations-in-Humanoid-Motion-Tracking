"""Isolated external preparation/training. Produces no WM10 comparison scores."""
from pathlib import Path
import os,sys,argparse,subprocess,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import *
from run import guard,idle,env_for,stamp,refresh

def canonical():
    return sorted(read(PAPER/'metadata/results/main/B00_s1/endpoint_strict.json')['3500']['per_clip'])
def motions(d):
    files=sorted(d.glob('*.npz'))
    if [f.stem for f in files]!=canonical():raise ValueError('Expected 40 converted NPZs with paper clip IDs')
    if any(',' in str(f) for f in files):raise ValueError('Commas in motion paths')
    import numpy as np
    for f in files:
        with np.load(f,allow_pickle=False) as npz:
            for name in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','fps'):
                if name not in npz or not np.isfinite(npz[name]).all():raise ValueError((f,name))
            q=npz['joint_pos']
            if q.ndim!=2 or len(q)<2 or q.shape[1]!=29 or q.shape!=npz['joint_vel'].shape or float(npz['fps'].item())!=50:
                raise ValueError(f)
            n=npz['body_pos_w'].shape[1]
            assert n>=14 and all(npz[k].shape==(len(q),n,4 if k=='body_quat_w' else 3)
                for k in ('body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w'))
            if not np.allclose(np.linalg.norm(npz['body_quat_w'],axis=-1),1,atol=1e-3):raise ValueError(f)
    return files
def mapping(p):
    with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==40 and sorted(r['clip'] for r in rows)==canonical()
    ids=[int(r['bfm_id']) for r in rows]
    if len(set(ids))!=40 or min(ids)<0:raise ValueError('Provide 40 distinct nonnegative BFM motion IDs')
    return ids
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('method',choices=['supermimic','whole_body_tracking','BFM-Zero'])
    ap.add_argument('--repo',type=Path)
    ap.add_argument('--motions',type=Path,default=WEIGHTS/'converted')
    ap.add_argument('--model',type=Path,default=WEIGHTS/'bfm_model')
    ap.add_argument('--data',type=Path,default=WEIGHTS/'lafan_29dof.pkl')
    ap.add_argument('--mapping',type=Path,default=ROOT/'external/motions.csv')
    ap.add_argument('--seed',type=int,choices=(1,2,3),default=1)
    ap.add_argument('--iterations',type=int,default=3500)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    if a.iterations<3500 or a.check and a.execute:ap.error('Use >=3500 iterations. Check and execute separately.')
    method=a.method
    repo=(a.repo or ROOT/'vendor'/method).resolve()
    rev=read(ROOT/'external/revisions.json')[method]
    beyond=method=='whole_body_tracking'
    training=method!='BFM-Zero'
    folder=OUT/'external'/((method+f'_s{a.seed}_n{a.iterations}') if training else method)
    checking=a.check or a.execute
    if checking:
        if not __debug__:raise ValueError('Use normal Python')
        if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=rev:raise ValueError('Unexpected upstream revision: '+rev)
    inputs={}
    if beyond:
        from external.beyond_entry import preflight
        if checking:
            preflight(repo)
            files=motions(a.motions.resolve())
            inputs={f.name:sha(f) for f in files}
        cmd=[sys.executable,'-B','-u',str(ROOT/'external/beyond_entry.py'),'--task',
             'Tracking-Flat-G1-Wo-State-Estimation-v0','--registry_name','wm10_local',
             '--logger','tensorboard','--headless','--device','cuda:0','--seed',str(a.seed),
             '--max_iterations',str(a.iterations)]
        print('Experimental BeyondMimic adaptation. Verify Isaac Sim GPU isolation and Isaac-order NPZs first.')
    elif training:
        cmd=[sys.executable,'-B','-u',str(ROOT/'external/super_entry.py'),'SuperMimic-GenCoord-G1',
             '--runner.run_name',folder.name,'--env.seed',str(a.seed),'--runner.max_iterations',str(a.iterations),
             '--runner.save_interval',str(a.iterations-1),'--motion_file']
        if checking:
            assert (repo/'src/supermimic/scripts/train.py').is_file()
            files=motions(a.motions.resolve())
            inputs={f.name:sha(f) for f in files}
            cmd.append(','.join(map(str,files)))
        else:cmd.append('<40 converted NPZ paths>')
    else:
        if checking:
            if not (a.model/'checkpoint').is_dir() or not a.data.is_file():raise ValueError('Need trusted BFM model and data')
            ids=mapping(a.mapping)
            inputs={str(f):sha(f) for f in [a.data,a.mapping,a.model/'config.json',*filter(Path.is_file,(a.model/'checkpoint').rglob('*'))]}
        else:ids=['<40 mapped IDs>']
        cmd=[sys.executable,'-B','-u','-m','humanoidverse.tracking_inference','--model_folder',str(folder/'model'),
             '--data_path',str(a.data.resolve()),'--simulator','mujoco','--disable-dr','--disable-obs-noise','--motion-list',*map(str,ids)]
    print(method,rev,'\n',*cmd,flush=True)
    if not a.execute:return
    with guard():
        OUT.mkdir(parents=True,exist_ok=True)
        uuid=idle(OUT)
        env=env_for(uuid,folder)
        env.update(WANDB_MODE='offline',WANDB_DISABLED='true',WM10_EXT_SEED=str(a.seed),
                   PYTHONPATH=os.pathsep.join(map(str,[repo/'src',repo])))
        folder.mkdir(parents=True,exist_ok=False)
        if beyond:
            env.update(WM10_BEYOND_ROOT=str(repo),PYTHONPATH=str(repo/'source/whole_body_tracking'))
            save(folder/'motions.json',list(map(str,files)))
        save(folder/'settings.json',dict(command=cmd,commit=rev,inputs=inputs,start=stamp(),gpu=uuid))
        if not training:
            dst=folder/'model'
            dst.mkdir()
            shutil.copy2(a.model/'config.json',dst/'config.json')
            shutil.copytree(a.model/'checkpoint',dst/'checkpoint')
        with (folder/'process.log').open('x') as log:
            subprocess.run(cmd,cwd=folder if training else repo,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
        if beyond:
            assert len(read(folder/'isaac_order.json')['lengths'])==40
            assert any((folder/'logs').rglob('model_*.pt'))
        elif training:
            assert (folder/f'policy_{a.iterations:06d}.pt').is_file() and (folder/'policy_003500.pt').is_file()
        save(folder/'process_exit.json',dict(exit=0,end=stamp(),is_paper_result=False,settings_sha256=sha(folder/'settings.json')))
        refresh()
if __name__=='__main__':main()
