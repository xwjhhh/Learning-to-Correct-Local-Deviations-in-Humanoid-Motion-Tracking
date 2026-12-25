"""Independent 40-clip scoring of external G1 trajectories. CPU only, two threads, explicit --execute."""
from pathlib import Path
import os,sys,argparse,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import *
from run import guard
from external.lafan import canonical

def validate(arrays,joints,frames=None):
    import numpy as np
    qpos,qvel,target=(arrays[k] for k in ('qpos','qvel_world','motor_targets'))
    n=qpos.shape[1]
    assert n>1 and qpos.shape==(4,n,36) and qvel.shape==(4,n,35) and target.shape==(4,n-1,29)
    assert frames is None or n==frames
    assert all(np.isfinite(m).all() for m in (qpos,qvel,target))
    assert np.allclose(np.linalg.norm(qpos[:,:,3:7],axis=2),1.,atol=1e-4)
    assert float(arrays['fps'].item())==50 and list(arrays['joint_names'].astype(str))==list(joints)
    assert not np.any(arrays['reset_after_start']) and arrays['reset_after_start'].shape==(4,n-1)
    return n

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('method',choices=['supermimic','whole_body_tracking','BFM-Zero'])
    ap.add_argument('folder',type=Path)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if not __debug__ or a.seed<0 or a.check and a.execute:ap.error('Normal Python, nonnegative seed, separate --check and --execute')
    dest=OUT/'external_scores'/f'{a.method}_s{a.seed}'
    print('40 clips, four trajectories per clip. Output',dest)
    if not (a.check or a.execute):return
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    import runpy,numpy as np
    files=sorted(a.folder.glob('*.npz'))
    if [f.stem for f in files]!=canonical():raise ValueError('Expected 40 trajectory NPZs named by paper clip')
    names=runpy.run_path(str(PAPER/'runtimes/B00/src/blinkmimic/g1/motion_io.py'))['HUMANTRACKER_JOINTS']
    sig={}
    for f in files:
        with np.load(f,allow_pickle=False) as x:validate(x,names)
        sig[f.stem]=sha(f)
    print('Trajectory schema validated. Check simulator provenance separately.')
    if not a.execute:return
    with guard():
        if sha(DATA/'g1_description/g1_29dof.xml')!=read(PAPER/'evaluation/zero_shot/paper_index.json')['mjcf_sha256']:
            raise ValueError('G1 XML mismatch')
        dest.mkdir(exist_ok=False,parents=True)
        rt=build('B00',dest/'runtime',False)
        os.environ['HUMANTRACKER_UPSTREAM']=str(PAPER/'evaluation/humantracker_upstream')
        sys.path[:0]=[str(rt),str(rt/'src')]
        import strict as st
        from blinkmimic.mdp import MAX_STEP_REWARD
        torch=st.torch
        torch.set_num_threads(2)
        with torch.no_grad():
            robot=st.get_robot('g1')
            kin=st.Kinematics(robot,'cpu')
            motion=st.MotionLib.from_dir(robot.motion_dir,robot,kin,'cpu')
            assert sorted(motion.names)==canonical() and list(robot.joint_names)==list(names)
            q0=torch.tensor(robot.default_joint_pos_list())
            scale=torch.tensor(robot.action_scale_list())
            mdp=st.MDP(kin,motion,q0,st.XiLayout(robot,'cpu').dim,robot.sensing)
            model=st.mujoco.MjModel.from_xml_path(robot.mjcf_path)
            detail={}
            total_pos=total_root=n_alive=0.
            for j,name in enumerate(motion.names):
                path=a.folder/(name+'.npz')
                assert sha(path)==sig[name]
                with np.load(path,allow_pickle=False) as z:
                    n=validate(z,names,int(motion.clip_len[j]))
                    qp,qv,targets=[torch.from_numpy(z[k]).float().transpose(0,1) for k in ('qpos','qvel_world','motor_targets')]
                states=torch.cat((qp[:,:,:7],qv[:,:,:6],qp[:,:,7:],qv[:,:,6:]),dim=-1)
                idx=motion.clip_start[j]+torch.arange(n)
                init=motion.ref_state(idx[:1])
                want=(*init[:4],torch.clamp(init[4],kin.q_lo,kin.q_hi),init[5])
                if not all(torch.allclose(v,w.expand_as(v),atol=2e-4,rtol=1e-4) for v,w in zip(st.unflatten_state(states[0]),want)):
                    raise ValueError('Reset differs from the original paper: '+name)
                actions=(targets-q0)/scale
                prev=torch.cat((torch.zeros_like(actions[:1]),actions[:-1]),0)
                S=st.unflatten_state(states[1:].flatten(0,1))
                frames=idx[1:].repeat_interleave(4)
                reward,terms=mdp.reward(S,frames,actions.flatten(0,1),prev.flatten(0,1),terms=True,w_contact=0.)
                term=mdp.termination(S,frames).view(n-1,4)
                alive=torch.cat((torch.ones_like(term[:1]),~term[:-1]),0).int().cumprod(0).bool()
                ret=(reward.view(n-1,4)*alive).sum(0)/((n-1)*MAX_STEP_REWARD)
                n_alive+=int(alive.sum())
                total_pos+=float(terms['e_body_pos'][alive.flatten()].sum())
                total_root+=float(terms['e_root_pos'][alive.flatten()].sqrt().sum())
                series,audit=st.score(states,torch.full((4,),j,dtype=torch.long),motion,st.Kinematics(robot,'cpu'),model)
                assert len(series)==4 and not any(r['nonfinite'] for r in series)
                detail[name]=dict(series=series,audit=audit,passed=sum(int(r['success']) for r in series),
                                  failed_replicas=int(term.any(0).sum()),norm_return=float(ret.mean()))
            result=dict(method=a.method,seed=a.seed,protocol='external trajectories / B00 scorer',source_sha256=sig,
                        total=160,passed=sum(x['passed'] for x in detail.values()),per_clip=detail,
                        failed_replicas=sum(x['failed_replicas'] for x in detail.values()),
                        norm_return=sum(x['norm_return'] for x in detail.values())/40,
                        body_pos_cm=100*math.sqrt(total_pos/n_alive),root_pos_cm=100*total_root/n_alive)
            save(dest/'result.json',result)
            print('Strict success',result['passed'],'/ 160')
if __name__=='__main__':main()
