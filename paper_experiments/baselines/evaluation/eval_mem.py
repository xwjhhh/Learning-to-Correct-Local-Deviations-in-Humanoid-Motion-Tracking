"""Evaluate training snapshots transferred over an anonymous pipe. Never writes model weights."""
import argparse,csv,io,json,math,os,sys
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--output',required=True);ap.add_argument('--train-log',required=True)
ap.add_argument('--full-curve',action='store_true');ap.add_argument('--strict-target',action='store_true');ap.add_argument('--group-size',type=int,default=6)
args=ap.parse_args()
import torch
import blinkmimic.networks as networks
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim,make_sim
from blinkmimic.future import actor_goal
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MAX_STEP_REWARD,MDP
from blinkmimic.motion import MotionLib
from blinkmimic.networks import Policy,policy_kwargs
from blinkmimic.robot import get_robot
GPU=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
assert GPU and ',' not in GPU and GPU!='-1', 'Set CUDA_VISIBLE_DEVICES to one GPU'
torch.set_num_threads(2);dev='cuda:0'
raw=sys.stdin.buffer.read()
hist=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);del raw
assert hist and all('pi' in ck and 'args' in ck for ck in hist)
a=hist[-1]['args']
assert a['iterations']==3500 and a['ckpt_every']==a['ckpt_minutes']==0
assert len(hist)==(35 if args.full_curve else 1),len(hist)
its=[int(x['iteration']) for x in hist]
assert its==(list(range(100,3501,100)) if args.full_curve else [3500])
robot=get_robot('g1');kin=Kinematics(robot,dev)
motion=MotionLib.from_dir(a.get('motion_dir') or robot.motion_dir,robot,kin,dev)
mdp=MDP(kin,motion,torch.tensor(robot.default_joint_pos_list(),device=dev),XiLayout(robot,dev).dim,robot.sensing)
C=len(motion.names);assert C==40
torch.backends.cuda.matmul.allow_tf32=True
def policy(ck):
 a=ck['args'];widths=lambda k:tuple(int(x) for x in a.get(k,'2048,1024,512,256').split(','))
 pi=Policy(mdp.obs_dim,motion.goal_dim(a['goal_frames']),robot.num_joints,hist=a['hist'],
  enc_hidden=widths('enc_hidden'),dec_hidden=widths('dec_hidden'),**policy_kwargs(a,robot)).to(dev)
 pi.load_state_dict(ck['pi']);return pi.eval()
@torch.no_grad()
def evalgroup(cks,reps=4):
 networks.AMP_DTYPE=torch.bfloat16 if cks[0]['args'].get('amp','none')=='bf16' else None
 pis=[policy(ck) for ck in cks]
 N=C*len(pis)*reps;env=TrackingSim(make_sim(robot),N,robot,motion,mdp,dev,eval_mode=True,randomize=False)
 clips=torch.arange(N,device=dev)%C
 env.done_eval[:]=False;env.failed_eval[:]=False
 env.reset(torch.arange(N,device=dev),motion.clip_start[clips].clone())
 clip_end=motion.clip_end[clips];ret=torch.zeros(N,device=dev)
 names=('n','pos','ori','root','joint','slip','slip_n','ref_slip','ref_slip_n','contact_ok','contact_n','pen')
 acc={k:torch.zeros(N,device=dev) for k in names}
 feet=torch.tensor([robot.tracked_bodies.index(x) for x in ('left_ankle_roll_link','right_ankle_roll_link')],device=dev)
 history=env.observe().unsqueeze(1).repeat(1,a['hist'],1);env._obs=None
 pos,ep,prev=env.f,env.ep_step,env.a_prev
 actions=torch.zeros(N,robot.num_joints,device=dev)
 steps=int(motion.clip_len.max())
 def step():
  h=torch.cat((history[:,1:],env.observe().unsqueeze(1)),1)
  g=motion.goal(env.f,a['goal_frames'])
  for j,pi in enumerate(pis):
   lo,hi=j*reps*C,(j+1)*reps*C
   actions[lo:hi]=pi(h[lo:hi],g[lo:hi])
  alive=(~env.done_eval.clone())
  out=env.step(actions);ret.add_(torch.where(alive,out['r'],0.))
  f1=torch.minimum(out['f']+1,clip_end-1)
  st=env.state();term=out['terms'];bp,_,bv,_=kin.forward(*st)
  bp_feet=bp.index_select(1,feet);bv_feet=bv.index_select(1,feet)
  rp_feet=motion.body_p[f1].index_select(1,feet);rv_feet=motion.body_v[f1].index_select(1,feet)
  fz,fv=bp_feet[:,:,2],bv_feet[:,:,:2].norm(dim=-1)
  rz,rv=rp_feet[:,:,2],rv_feet[:,:,:2].norm(dim=-1)
  cs,cr=fz<.045,rz<.045
  acc['n'].add_(alive);acc['pos'].add_(alive*term['e_body_pos']);acc['ori'].add_(alive*term['e_body_ori'])
  acc['root'].add_(alive*term['e_root_pos'].sqrt());acc['joint'].add_(alive*(st[4]-motion.q[f1]).abs().mean(-1))
  acc['slip'].add_(alive*(fv*cs).sum(-1));acc['slip_n'].add_(alive*cs.float().sum(-1))
  acc['ref_slip'].add_(alive*(rv*cr).sum(-1));acc['ref_slip_n'].add_(alive*cr.float().sum(-1))
  acc['contact_ok'].add_(alive*(cs==cr).float().sum(-1));acc['contact_n'].add_(alive*2)
  acc['pen'].add_(alive*(.033-fz).clamp(min=0).sum(-1)/2)
  history.copy_(h);pos.copy_(torch.minimum(env.f,clip_end-1));ep.copy_(env.ep_step);prev.copy_(env.a_prev)
  env.f,env.ep_step,env.a_prev=pos,ep,prev
 if steps>4:
  import warp as wp
  from mjlab.sim.sim_data import TorchArray
  for _ in range(3):step()
  torch.cuda.synchronize()
  captured=torch.cuda.CUDAGraph()
  old_setitem,old_graph=TorchArray.__setitem__,env.sim.use_cuda_graph
  env.sim.use_cuda_graph=False;TorchArray.__setitem__=lambda self,i,v:self._tensor.__setitem__(i,v)
  try:
   with torch.cuda.graph(captured,stream=torch.cuda.Stream(),capture_error_mode='thread_local'):
    stream=wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream,sync_enter=False,sync_exit=False):
     wp.capture_begin(stream=stream,external=True)
     try:step()
     finally:wp_graph=wp.capture_end(stream=stream)
  finally:TorchArray.__setitem__,env.sim.use_cuda_graph=old_setitem,old_graph
  for _ in range(steps-4):captured.replay()
 else:
  for _ in range(steps-1):step()
 torch.cuda.synchronize()
 assert bool(env.done_eval.all()) and torch.isfinite(ret).all()
 norm=ret/((motion.clip_len[clips]-1).float()*MAX_STEP_REWARD);failed=env.failed_eval.float();result=[]
 for m,ck in enumerate(cks):
  lo,hi=m*reps*C,(m+1)*reps*C;per=norm[lo:hi].view(reps,C).mean(0);fr=failed[lo:hi].view(reps,C)
  sums={k:v[lo:hi].sum().item() for k,v in acc.items()};n=max(sums['n'],1)
  result.append({'iteration':int(ck['iteration']),'train_wall_s':float(ck['wall_time']),
   'norm_return':float(per.mean()),
   'norm_return_framew':float((ret[lo:hi].sum()/((motion.clip_len[clips[lo:hi]]-1).sum()*MAX_STEP_REWARD)).item()),
   'n_failed':float(fr.sum(1).float().mean()),'failed_replicas':int(fr.sum().item()),
   'per_clip':{motion.names[i]:round(float(per[i]),6) for i in range(C)},
   'per_clip_failed_replicas':{motion.names[i]:int(fr[:,i].sum().item()) for i in range(C)},
   'bottom10_return':float(per.sort().values[:4].mean()),
   'body_pos_cm':100*math.sqrt(sums['pos']/n),'body_ori_deg':57.2958*math.sqrt(sums['ori']/n),
   'root_pos_cm':100*sums['root']/n,'joint_deg':57.2958*sums['joint']/n,
   'slip_cm_s':100*sums['slip']/max(sums['slip_n'],1),'ref_slip_cm_s':100*sums['ref_slip']/max(sums['ref_slip_n'],1),
   'contact_acc':sums['contact_ok']/max(sums['contact_n'],1),'pen_mm':1000*sums['pen']/n})
 del env,pis,ret,acc,actions
 torch.cuda.synchronize();torch.cuda.empty_cache()
 return result
rows=[]
for start in range(0,len(hist),args.group_size):
 rows.extend(evalgroup(hist[start:start+args.group_size]));print('evaluated',min(start+args.group_size,len(hist)),'/',len(hist),flush=True)
assert [r['iteration'] for r in rows]==its
def first_target():return next((i for i,r in enumerate(rows) if round(r['norm_return'],6)>=.82),None)
def stable_target(k=3):
 for i in range(len(rows)-k+1):
  z=rows[i:i+k]
  if all(z[j]['iteration']==z[0]['iteration']+100*j for j in range(k)) and all(round(r['norm_return'],6)>=.82 and r['n_failed']==0 for r in z):return i
 return None
def info(i):
 return None if i is None else {'iteration':rows[i]['iteration'],'train_wall_s':rows[i]['train_wall_s'],'train_wall_min':rows[i]['train_wall_s']/60}
target=stable_target();first=first_target()
result={'protocol':{'clips':40,'reps':4,'frequency_hz':50,'group_checkpoints':args.group_size,
 'storage':'anonymous pipe and RAM, no checkpoint files','threshold':.82,'stable_evaluations':3},
 'snapshots':rows,'time_to_target':{'first_crossing':info(first),'stable_3':info(target)},
 'cumulative_failed_clips_from_iter_1000':sum(r['n_failed'] for r in rows if r['iteration']>=1000)}
p=Path(args.train_log)
if p.exists():
 with p.open() as f:tr=list(csv.DictReader(f))
 result['training_curve']=[{'iteration':int(x['iteration']),'train_wall_s':float(x['wall_h'])*3600,
  'train_ep_return_norm':float(x['ep_ret_norm']),'sim_reward':float(x['sim_rew']),
  'world_model_error_8':float(x['wm_err8']),'iteration_per_s':float(x['it_per_s'])} for x in tr]
o=Path(args.output);o.parent.mkdir(parents=True,exist_ok=True)
fields=['iteration','train_wall_s','norm_return','n_failed','failed_replicas','bottom10_return','body_pos_cm','body_ori_deg','root_pos_cm','joint_deg','slip_cm_s','ref_slip_cm_s','contact_acc','pen_mm']
with o.with_suffix('.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
o.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print('TIME_TO_TARGET',json.dumps(result['time_to_target']),flush=True)
si={len(hist)-1}
if args.strict_target and target is not None:si.add(target)
if si:
 import mujoco,strict as sm
 old_goal=motion.goal;motion.goal=actor_goal(motion,a)
 model=mujoco.MjModel.from_xml_path(robot.mjcf_path);strict_result={}
 for i in sorted(si):
  ck=hist[i];networks.AMP_DTYPE=torch.bfloat16 if ck['args'].get('amp','none')=='bf16' else None
  torch.manual_seed(0);reps=4;refs=torch.arange(C,device=dev).repeat(reps)
  env=TrackingSim(make_sim(robot),len(refs),robot,motion,mdp,dev,eval_mode=True,randomize=False)
  pi=policy(ck);states=sm.simulate(env,motion,pi,ck['args']['goal_frames'],ck['args']['hist'],refs,True)
  per,audit=sm.score(states,refs,motion,kin,model)
  kin.axes=kin.axes.float();kin.off_p=kin.off_p.float();kin.off_R=kin.off_R.float()
  strict_result[str(ck['iteration'])]={'passed':sum(x['success'] for x in per),'total':len(per),
   'success_rate':sum(x['success'] for x in per)/len(per),'completion':sum(x['completion'] for x in per)/len(per),
   'nonfinite':sum(x['nonfinite'] for x in per),'audit':audit,'iteration':int(ck['iteration']),
   'train_wall_s':float(ck['wall_time']),'snapshot_in_memory':True,
   'per_clip':{n:{'success_rate':sum(x['success'] for x in per[j::C])/reps,'replicas':per[j::C]} for j,n in enumerate(motion.names)}}
  print('STRICT',ck['iteration'],strict_result[str(ck['iteration'])]['passed'],'/',len(per),flush=True)
  del env,pi,states;torch.cuda.empty_cache()
 motion.goal=old_goal
 o.with_name(o.stem+'_strict.json').write_text(json.dumps(strict_result,indent=2,allow_nan=False))


