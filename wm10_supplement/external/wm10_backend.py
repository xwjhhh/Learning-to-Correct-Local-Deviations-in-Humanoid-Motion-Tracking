"""Project-supplied adapter for HumanTracker 492f128. No edits to the upstream package."""
from pathlib import Path
import numpy as np
import torch
from humantracker.eval.backends import load_ref_traj
from humantracker.eval.core.mj_sim import MJSim
from humantracker.eval.core.rm_feature_extractor import extract_frame_fields,sequence_features_from_history
from humantracker.eval.core.rm_scorer import load_reward_model,score_reward_model
from humantracker.eval.core.termination_metrics import calculate_trajectory_length
from humantracker.eval.core.tracking_errors import calculate_joint_tracking_error,calculate_kpt_mae_error,calculate_root_tracking_error
from humantracker.eval.core.smoothness_metrics import compute_smoothness_metrics,compute_contact_consistency_from_height
from humantracker.eval.core.summary import compute_category_summary,compute_overall_summary,print_category_summary,print_overall_summary
from protocol import WEIGHTS,WEIGHTMAP,sha,tasks
from blinkmimic.g1 import g1_constants as g1
from blinkmimic import networks
from blinkmimic.kinematics import Kinematics
from blinkmimic.dr import XiLayout
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib
from blinkmimic.rotations import quat_to_mat
from blinkmimic.future import actor_goal
from zero import adapter

OPTIONS=(('--wm10_model',dict(required=True)),)
REF_FIELDS_CONSUMED=('qpos',)
def validate(args):
    if args.workers!=1 or args.termination_metric!='whole_body' or args.ref_noise!='none' or args.video_interval or args.rollout_dir:
        raise ValueError('Clean one-worker whole_body evaluation only')
    t=tasks()['ZERO_'+args.wm10_model]
    if sha(WEIGHTS/t['required'])!=t['sha256']:raise ValueError('EMA mismatch')
def build_context(args,xml_path):
    robot=g1.SPEC
    dev='cuda:0'
    torch.manual_seed(0)
    assert torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32=True
    networks.AMP_DTYPE=torch.bfloat16
    sim=MJSim(xml_path,ctrl_dt=.02,sim_dt=.005,headless=True)
    model=sim.mj_model
    names=list(robot.joint_names)
    assert (model.nq,model.nv,model.nu)==(36,35,29)
    if [model.joint(i+1).name for i in range(29)]!=names or not np.array_equal(model.actuator_trnid[:,0],np.arange(1,30)):
        raise ValueError('Verify G1 joint and actuator order before evaluation')
    motors=[g1.motor_of(n) for n in names]
    sim.kps=np.asarray([g1._kp(x[2]) for x in motors])
    sim.kds=np.asarray([g1._kd(x[2]) for x in motors])
    sim.torque_limit=np.asarray([x[0] for x in motors])
    loader=adapter(tasks()['ZERO_'+args.wm10_model],Path('.'))
    loader.update(torch=torch,networks=networks)
    return dict(sim=sim,robot=robot,kin=Kinematics(robot,dev),dev=dev,loader=loader,
                model_id=args.wm10_model,reward_model=load_reward_model(args.rm_checkpoint,args.rm_device))

@torch.no_grad()
def evaluate(ctx,task):
    ident,path,category,_=task
    ref=load_ref_traj(Path(path))
    n=len(ref['qpos'])
    robot,kin,dev,sim=(ctx[k] for k in ('robot','kin','dev','sim'))
    motion=MotionLib([str(path)],kin,dev,robot.load_motion)
    if int(motion.clip_len[0])!=n or ref['kpt2gv_pose'].shape!=(n,14,4,4):raise ValueError('Frame count or pose mismatch')
    if 'joint_names' in ref and list(ref['joint_names'].astype(str))!=list(robot.joint_names):raise ValueError('Reference joint order')
    default=torch.tensor(robot.default_joint_pos_list(),dtype=torch.float32,device=dev)
    scale=torch.tensor(robot.action_scale_list(),dtype=torch.float32,device=dev)
    xi=torch.zeros(1,XiLayout(robot,dev).dim,device=dev)
    mdp=MDP(kin,motion,default,xi.shape[1],robot.sensing)
    if 'policy' not in ctx:
        ctx['policy'],ctx['ck_args']=ctx['loader']['policy'](ctx['model_id'],robot,mdp,motion)
    goal=actor_goal(motion,ctx['ck_args'])
    sim.init_qpos=ref['qpos'][0].copy()
    sim.init_qpos[:2]=0
    state=sim.reset(sim.init_state())
    previous=torch.zeros(1,29,device=dev)
    history=None
    states,targets,features,errors=[],[],[],[]
    def reference(i):
        return {k:v[i:i+1] for k,v in ref.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==n}
    frames=torch.arange(n,device=dev)
    for i in range(n):
        data=state.mj_data
        qp=torch.as_tensor(data.qpos.copy(),device=dev,dtype=torch.float32)[None,:]
        qv=torch.as_tensor(data.qvel.copy(),device=dev,dtype=torch.float32)[None,:]
        rot=quat_to_mat(qp[:,3:7])
        # MuJoCo free-joint angular velocity is body-local. MDP.obs takes it in world coordinates.
        S=(qp[:,:3],rot,qv[:,:3],(rot@qv[:,3:6,None]).squeeze(-1),qp[:,7:],qv[:,6:])
        f=frames[i:i+1]
        o=mdp.obs(S,previous,xi,f).unsqueeze(1)
        history=o.repeat(1,10,1) if history is None else torch.cat((history[:,1:],o),dim=1)
        previous=ctx['policy'](history,goal(f,10))
        target=(default+scale*previous[0]).float().cpu().numpy()
        if not np.isfinite(target).all():raise ValueError('Nonfinite target')
        state=sim.step(state,target)
        data=state.mj_data
        if not np.isfinite(data.qpos).all():raise ValueError('Nonfinite pose')
        curr,nxt=reference(i),reference(min(n-1,i+1))
        errors.append((*calculate_joint_tracking_error(state,curr),*calculate_root_tracking_error(state,curr),
                       *calculate_kpt_mae_error(state,curr,nxt,sim.mj_model)))
        states.append({k:getattr(data,k).copy() for k in ('qpos','qvel','xpos','xmat','site_xpos')})
        targets.append(target.copy())
        features.append(extract_frame_fields(sim.mj_model,data,curr,nxt,previous[0].float().cpu().numpy(),target))
    length,step=calculate_trajectory_length(states,ref,sim.mj_model,'whole_body')
    result=dict(traj_id=ident,file_name=Path(path).name,length_ratio=length,termination_step=step,total_frames=n)
    fields=('joint_pos_mae','joint_vel_mae','root_pos_err_mm','root_vel_err_mms','root_yaw_err','kpt_pos_mae','kpt_rot_mae')
    result.update({k:float(np.mean(arr)) for k,arr in zip(fields,zip(*errors),strict=True)})
    result.update(compute_smoothness_metrics(states,ctrl_dt=.02,action_history=targets))
    result.update(compute_contact_consistency_from_height(states,ref,sim.mj_model))
    prompt,trajectory=sequence_features_from_history(features,fps=50)
    result.update(score_reward_model(ctx['reward_model'],prompt,trajectory))
    return result
