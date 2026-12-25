"""Internal paired robustness evaluation. Use run.py. Strict and conventional success are separate."""
from protocol import *
from dataclasses import replace,asdict
import sys,random

def kicks(torch,steps,n,seed):
    # Keyed by (event, replica, clip), independent of policy RNG and early failures.
    gen=torch.Generator(device='cpu').manual_seed(seed)
    return torch.empty(((steps-2)//100,n),device='cpu').uniform_(-.4,.4,generator=gen)
def simulate(st,env,motion,pi,refs,mode,seed):
    torch=st.torch
    dev=motion.device
    n=len(refs)
    steps=int(motion.clip_len.max())
    lengths=motion.clip_len[refs]
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(n,device=dev),motion.clip_start[refs].clone())
    cap=motion.clip_end[refs]-1
    initial=st.flatten_state(env.state())
    states=initial.new_empty((steps,*initial.shape))
    states[0].copy_(initial)
    history=None
    events=kicks(torch,steps,n,seed).to(dev) if mode=='push' else None
    # Keep sensing RNG independent of per-policy weight initialization and DR draws.
    torch.manual_seed(seed+1)
    returns=torch.zeros(n,device=dev)
    for i in range(steps-1):
        if events is not None and i>0 and i%100==0:
            ids=(lengths>i+1).nonzero(as_tuple=False).flatten()
            if len(ids):
                _,_,v,w,_,_=env.state()
                vel=torch.cat((v[ids],w[ids]),-1)
                vel[:,0]+=events[i//100-1,ids]
                env.robot.write_root_link_velocity_to_sim(vel,env_ids=ids)
        obs=env.observe().unsqueeze(1)
        history=obs.repeat(1,10,1) if history is None else torch.cat((history[:,1:],obs),1)
        a=pi(history,motion.goal(env.f,10))
        alive=~env.done_eval.clone()
        out=env.step(a)
        returns+=torch.where(alive,out['r'],0.)
        states[i+1].copy_(out['s1'])
        env.f=torch.minimum(env.f,cap)
    return states,returns,events

def main(t,folder):
    import strict as st
    from blinkmimic.future import actor_goal
    from blinkmimic.mdp import MAX_STEP_REWARD
    torch=st.torch
    mode=t['mode']
    dyn=mode in ('dynamics','all')
    sensor=mode in ('sensing_delay','all')
    seed=t['eval_seed']
    dev='cuda:0'
    assert torch.cuda.device_count()==1 and mode in MODES
    from zero import adapter
    z=adapter(t,folder)
    # Same fixed-EMA validation and policy loader as the paper's zero-shot driver.
    z.update(torch=torch,networks=st.networks)
    robot=st.get_robot('g1')
    if sensor:robot=replace(robot,sensing=replace(robot.sensing,delay_hold_prob=.25))
    kin=st.Kinematics(robot,dev)
    motion=st.MotionLib.from_dir(robot.motion_dir,robot,kin,dev)
    assert len(motion.names)==40
    mdp=st.MDP(kin,motion,torch.tensor(robot.default_joint_pos_list(),device=dev),st.XiLayout(robot,dev).dim,robot.sensing)
    pi,args=z['policy'](z['selected'],robot,mdp,motion)
    motion.goal=actor_goal(motion,args)
    torch.backends.cuda.matmul.allow_tf32=True
    st.networks.AMP_DTYPE=torch.bfloat16
    refs=torch.arange(40,device=dev).repeat(4)
    random.seed(seed)
    st.np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.no_grad():
        env=st.TrackingSim(st.make_sim(robot),len(refs),robot,motion,mdp,dev,eval_mode=True,randomize=dyn)
        # env.randomizer is configured at construction. env.randomize drives observe()/filter_update().
        env.randomize=sensor
        env.push_enabled=False
        assert env.randomizer.eval_mode==bool(not dyn) and env.pipe.stateful==sensor
        states,ret,events=simulate(st,env,motion,pi,refs,mode,seed)
        model=st.mujoco.MjModel.from_xml_path(robot.mjcf_path)
        per,audit=st.score(states,refs,motion,kin,model)
        assert len(per)==160 and not any(x['nonfinite'] for x in per)
        norm=(ret/((motion.clip_len[refs]-1)*MAX_STEP_REWARD)).tolist()
        for i,x in enumerate(per):
            x.update(clip=motion.names[i%40],replica=i//40+1,norm_return=norm[i],failed=bool(env.failed_eval[i]))
        save(folder/'rollouts.json',dict(audit=audit,rollouts=per,kicks_mps=events.cpu().tolist() if events is not None else []))
        save(folder/'metrics.json',dict(task=t,total=160,passed=sum(int(x['success']) for x in per),
             failed_replicas=int(env.failed_eval.sum()),norm_return=sum(norm)/160,
             completion=sum(x['completion'] for x in per)/160,randomized_dynamics=dyn,
             sensing_delay=sensor,sensing_config=asdict(robot.sensing) if sensor else None,
             sim_seed=seed,sensor_seed=seed+1,velocity_impulse=mode=='push',control_hz=50,
             xi_sha256=hashlib.sha256(env.xi.detach().cpu().numpy().tobytes()).hexdigest()))
if __name__=='__main__':
    if len(sys.argv)!=3 or os.getenv('WM10_JOB')!=sys.argv[1] or not __debug__:raise SystemExit(__doc__)
    main(tasks()[sys.argv[1]],Path(sys.argv[2]))
