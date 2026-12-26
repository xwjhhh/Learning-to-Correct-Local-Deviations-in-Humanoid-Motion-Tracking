"""Run ndm-gym's LAFAN1 learners with the paper's mjlab G1 physics backend."""
from contextlib import nullcontext
import inspect
import math
from pathlib import Path
from types import MethodType

import torch
from blinkmimic.env import TrackingSim as PaperSim, make_sim as paper_sim
from blinkmimic.robot import get_robot
from ndm_gym import train
from ndm_gym.algos import eprobe
from ndm_gym.algos.common import reference_setpoints
from ndm_gym.motion.library import MotionLib
from ndm_gym.robots import g1
from ndm_gym.state import XI_DIM
from ndm_gym.tasks.tracking import MDP, OBS_DIM


def check_robot(robot):
    assert tuple(g1.G1_JOINT_NAMES) == tuple(robot.joint_names)
    assert Path(g1.MJCF_PATH).resolve() == Path(robot.mjcf_path).resolve()
    torch.testing.assert_close(torch.tensor(g1.default_joint_pos_list()), torch.tensor(robot.default_joint_pos_list()))
    scales = torch.tensor([g1.action_scale(name) for name in robot.joint_names])
    torch.testing.assert_close(scales, torch.tensor(robot.action_scale_list()), atol=0, rtol=0)


def make_sim(device, args, paired, njmax):
    assert not paired and not njmax and device == 'cuda:0'
    robot = get_robot('g1')
    check_robot(robot)
    return paper_sim(robot)


class TrackingSim(PaperSim):
    def __init__(self, config, count, motion, mdp, **options):
        assert len(motion.names) == 40 and motion.num_frames == 441140
        mdp.obs_dim, mdp.xi_dim = OBS_DIM, XI_DIM
        super().__init__(config, count, get_robot('g1'), motion, mdp, motion.device, **options)

    def step(self, action, state=None, inplace=False):
        return super().step(action)


class PaperProbe(eprobe.EvalProbe):
    def __init__(self, args, motion, env, log_dir):
        self.args, self.motion, self.env = args, motion, env
        self.tiles = eprobe.probe_tiles(motion, args.eprobe_tile)
        self.focus = eprobe.FailureFocus(motion, args.eprobe_win, args.eprobe_decay)
        self.pending = self.sweep = None
        self.restarts = 0

    @torch.no_grad()
    def tick(self, iteration, policy):
        args = self.args
        if self.pending is not None and iteration >= self.pending[0]:
            distribution = self.focus.update(self.pending[1])
            if distribution is not None:
                self.env.set_focus(distribution, args.eprobe_share)
            self.pending = None
        if iteration < args.eprobe_start or iteration % args.eprobe_every:
            return
        assert self.pending is None
        lead = int(torch.randint(args.eprobe_lead_min, args.eprobe_lead_max + 1, (1,)))
        first = self.sweep is None
        with torch.random.fork_rng(devices=[0]):
            if first:
                probe = TrackingSim(paper_sim(get_robot('g1')), len(self.tiles), self.motion, self.env.mdp, eval_mode=True)
                offsets = reference_setpoints(self.motion, probe.default_q, probe.alpha)
                self.sweep = eprobe.ProbeSweep(probe, policy, self.motion, probe.mdp, args.goal_frames, args.hist,
                                               True, offsets, self.tiles, args.eprobe_tile, graph=False)
            sweep = self.sweep
            sweep.pi = policy
            start, stop, cap = eprobe.sweep_frames(self.motion, self.tiles, lead, args.eprobe_tile)
            sweep.stop.copy_(stop)
            sweep.cap.copy_(cap)
            sweep.fail_f.fill_(-1)
            probe = sweep.env
            probe.done_eval.zero_()
            probe.failed_eval.zero_()
            probe.reset(sweep.ids, start)
            sweep.hist = probe.observe().unsqueeze(1).repeat(1, args.hist, 1)
            for step in range(lead + args.eprobe_tile):
                sweep._step(probe.state())
                if bool(probe.done_eval.all()):
                    break
            delay = math.ceil((lead + args.eprobe_tile - (3 if first else 0)) / args.eprobe_async)
            self.pending = (iteration + delay, sweep.fail_f.cpu())
            print('B00 probe', iteration, 'failures', int((self.pending[1] >= 0).sum()), 'apply', iteration + delay, flush=True)

    def close(self):
        self.sweep = None


def parse_args():
    train.add_launcher_args = lambda parser: None
    args = train.parse_args()
    assert args.config == f'lafan1-{args.algo}-fast' and args.algo in ('supertrack', 'supermimic')
    assert args.layout == '1GPU' and not args.resume and not args.paired and not args.clips
    assert args.algo == 'supertrack' or args.sm_residual
    if args.algo == 'supertrack':
        args.combo_kernels = False
    args.collect_graph = args.reset_masked = False
    args.sim_backend = 'paper-B00-mjlab'
    args.probe_backend = 'in-process eager sweep, delayed focus'
    return args


def run_training():
    source = inspect.getsource(train.main)
    for original in ('    from ndm_gym.sim.rigid.isaaclab_mjwarp import PairedTrackingSim, TrackingSim, make_sim',
                     '    from ndm_gym.algos.eprobe import EvalProbe'):
        assert source.count(original) == 1
        source = source.replace(original, '')
    namespace = dict(vars(train), make_sim=make_sim, TrackingSim=TrackingSim, EvalProbe=PaperProbe,
                     parse_args=parse_args, launch_simulation=lambda config, args: nullcontext())
    exec(compile(source, train.__file__, 'exec'), namespace)
    namespace['main']()


def policy_loader(namespace):
    import ndm_gym.core.nets as nets
    from ndm_gym.policies.tracking_policy import TrackingPolicy
    robot, motion, mdp = (namespace[key] for key in ('robot', 'motion', 'mdp'))
    check_robot(robot)
    device = namespace['dev']
    scale = torch.tensor(robot.action_scale_list(), device=device)
    motion.goal_table = None
    motion.goal = MethodType(MotionLib.goal, motion)
    frames = torch.cat((motion.clip_start, motion.clip_end - 1))
    inputs = (motion.ref_state(frames), torch.zeros(len(frames), 29, device=device),
              torch.zeros(len(frames), XI_DIM, device=device), frames)
    torch.testing.assert_close(mdp.obs(*inputs), MDP.obs(mdp, *inputs))
    torch.testing.assert_close(motion.goal(frames, 10)[:, 15:44], motion.q[frames + 1])

    def load(snapshot):
        args = snapshot['args']
        nets.AMP_DTYPE = torch.bfloat16 if args['amp'] == 'bf16' else None
        policy = TrackingPolicy(OBS_DIM, 730, hist=10).to(device)
        policy.load_state_dict(snapshot['pi'], strict=True)
        policy.eval()

        def setpoints(history, goal):
            return policy(history, goal) + (goal[:, 15:44] - mdp.default_q) / scale
        return setpoints
    return load


if __name__ == '__main__':
    run_training()
