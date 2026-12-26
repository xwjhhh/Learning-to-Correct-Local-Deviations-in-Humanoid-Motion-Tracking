"""Use the paper simulator and metrics with the selected upstream policy implementation."""
import os
from pathlib import Path
import sys
import torch

from protocol import PAPER, DATA, G1_ASSET_SHA256, read, save, sha


def settings(method, args, seed):
    meta = args['xmimic'] if method == 'xm' else args
    assert meta['seed'] == seed and meta['iterations'] == meta['ckpt_every'] == 3500
    assert args['goal_frames'] == args['hist'] == 10
    if method in ('supertrack', 'supermimic'):
        assert args['config'] == f'lafan1-{method}-fast' and args['algo'] == method
        assert args['sim_backend'] == 'paper-B00-mjlab' and not args['resume']
        assert Path(args['motion_dir']).resolve() == DATA/'lafan1_g1'
        assert method == 'supertrack' or args['sm_residual']
    elif method == 'xm':
        assert meta['layout'] == '1GPU' and args['pi_ref_skip']
    else:
        assert args['robot'] == 'g1' and args['pi_ema'] == .995 and not args.get('motion_dir')
        if method == 'it12':
            assert args['ref_residual'] == 1 and args['muon']
        else:
            assert method == 'it14' and args['pi_ref_skip'] and args['eprobe_active'] == 372


def policy_loader(method, namespace):
    if method in ('supertrack', 'supermimic'):
        import ndm_backend
        return ndm_backend.policy_loader(namespace)
    if method == 'xm':
        return namespace['policy']
    import instanttrack.networks as networks
    from instanttrack.robot import get_robot
    from instanttrack.motion import MotionLib
    from instanttrack.mdp import MDP
    robot = namespace['robot']
    other = get_robot('g1')
    assert tuple(other.joint_names) == tuple(robot.joint_names)
    assert Path(other.mjcf_path).resolve() == Path(robot.mjcf_path).resolve()
    for field in ('default_joint_pos_list', 'action_scale_list'):
        torch.testing.assert_close(torch.tensor(getattr(robot,field)()),torch.tensor(getattr(other,field)()))
    motion = namespace['motion']
    frames = torch.cat((motion.clip_start, motion.clip_end-10))
    torch.testing.assert_close(motion.goal(frames,10), MotionLib.goal(motion,frames,10))
    mdp = namespace['mdp']
    inputs = (motion.ref_state(frames), torch.zeros(len(frames),29,device=frames.device),
              torch.zeros(len(frames),33,device=frames.device), frames)
    torch.testing.assert_close(mdp.obs(*inputs), MDP.obs(mdp,*inputs))

    def load(snapshot):
        args = snapshot['args']
        networks.AMP_DTYPE = torch.bfloat16 if args.get('amp') == 'bf16' else None
        options = (dict(ref_residual=args['ref_residual'],experts=args.get('pi_experts',1),
                        simba_arch=args.get('pi_simba','')) if method == 'it12' else networks.policy_kwargs(args,other))
        widths = {key:tuple(map(int,args.get(key,'2048,1024,512,256').split(','))) for key in ('enc_hidden','dec_hidden')}
        policy = networks.Policy(mdp.obs_dim, motion.goal_dim(args['goal_frames']), robot.num_joints,
                                 hist=args['hist'], **widths, **options).to(namespace['dev'])
        policy.load_state_dict(snapshot['pi'], strict=True)
        return policy.eval()
    return load


def main():
    method, seed_text, source, destination = sys.argv[1:]
    target = Path(destination)
    checkpoint = Path(source)
    snapshot = torch.load(checkpoint, map_location='cpu',weights_only=True)
    assert snapshot['iteration'] == 3500 and __debug__
    settings(method,snapshot['args'],int(seed_text))
    assert sha(DATA/'g1_description/g1_29dof.xml') == G1_ASSET_SHA256
    script = Path(__file__).resolve().parent/'evaluation/eval_mem.py'
    code = script.read_text()
    start = code.index('raw=sys.stdin.buffer.read()')
    end = code.index('assert len(hist)==',start)
    code = code[:start] + "hist=[snapshot]\na=snapshot['args']\n" + code[end:]
    assert code.count('\nrows=[]') == 1
    code = code.replace('\nrows=[]', '\npolicy=policy_loader(method,globals())\nrows=[]')
    code = code.replace('anonymous pipe and RAM, no checkpoint files','external policy on B00 simulator')
    code = code.replace("'snapshot_in_memory':True", "'snapshot_in_memory':False")
    sys.argv = [str(script),'--output',str(target/'endpoint'),'--train-log',str(target/'unused.csv'),'--group-size','1']
    namespace = dict(__name__='__main__',__file__=str(script),snapshot=snapshot,policy_loader=policy_loader,method=method)
    exec(compile(code,str(script),'exec'),namespace)
    strict = read(target/'endpoint_strict.json')['3500']
    regular = read(target/'endpoint.json')['snapshots'][0]
    assert strict['total'] == 160 and not strict['nonfinite'] and len(strict['per_clip']) == 40
    assert all(len(clip['replicas']) == 4 for clip in strict['per_clip'].values())
    save(target/'result.json',dict(method=method,seed=int(seed_text),iteration=3500,checkpoint_sha256=sha(checkpoint),
                                   evaluator_sha256=sha(script),adapter_sha256=sha(__file__),protocol='G1 B00 40x4',
                                   passed=strict['passed'],total=160,completion=strict['completion'],
                                   norm_return=regular['norm_return'],root_pos_cm=regular['root_pos_cm'],
                                   body_pos_cm=regular['body_pos_cm'],train_wall_s=snapshot['wall_time']))


if __name__ == '__main__':
    main()
