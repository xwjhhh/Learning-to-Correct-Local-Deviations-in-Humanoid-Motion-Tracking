"""All options of a run. The defaults are the configuration behind the published H100 results; every option is also a
command-line flag of train.py (``--name value``).

The algorithm block is BlinkMimic's PRESET[main] (pinned commit d264658) and should stay as it is for comparable results.
"""

from __future__ import annotations

import argparse
import dataclasses

LAYOUTS = ("1GPU", "FP1", "FP", "AL", "ALP", "AWL", "AWLP", "AWLL")
GPUS_PER_LAYOUT = {"1GPU": 1, "FP1": 1, "FP": 2, "AL": 2, "ALP": 3, "AWL": 3, "AWLP": 4, "AWLL": 4}


@dataclasses.dataclass
class Config:
    # ---- algorithm (BlinkMimic PRESET[main])
    num_envs: int = 4096  # simulated worlds
    iterations: int = 3500
    buffer_steps: int = 1000  # replay buffer length in control steps (x num_envs transitions)
    # TRACK-NABLA 12-09: --utd 0.2 holds the target 0.4 min earlier on 4 L40S cards (AWLP) when the actor card idles (NablaEngine physics)
    utd: float = 0.4  # update-to-data ratio: 1 / utd collection steps per iteration on average (2, 3, 2, 3, ...)
    horizon: int = 32  # imagined steps per policy update (backpropagation through time)
    goal_frames: int = 10  # future reference frames in the policy's goal
    hist: int = 10  # observation history of the policy
    wm_window: int = 8  # world-model loss: open-loop prediction over windows of this many steps
    wm_batches: int = 5  # world-model updates per iteration
    wm_batch: int = 2048
    pi_batch: int = 2048  # imagined rollouts per policy update
    lr: float = 4e-4
    wm_lr_mult: float = 1.0  # TRACK SCALE: the world-model rate is lr x this (1.0 = the published recipe)
    wm_lr_end: float = 1.0  # linear decay of wm_lr_mult to wm_lr_mult * wm_lr_end over wm_decay_at..+wm_decay_len (1.0 = constant)
    wm_decay_at: int = 200
    wm_decay_len: int = 400
    critic_lr_mult: float = 1.0  # TRACK SCALE: the critic rate is lr x this (1.0 = the published recipe)
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    action_noise_end: float = -1.0  # >=0: linearly decay action_noise to this value over action_noise_decay_at..+len
    action_noise_decay_at: int = 200
    action_noise_decay_len: int = 400
    wspace_std: float = 0.0  # >0: PSSVF antithetic multiplicative uniform weight-space noise on dec[-1] during collection
    wspace_end: float = -1.0  # >=0: linearly decay wspace_std to this value over action_noise_decay_at..+len
    wspace_radial_cap: float = 0.50
    wspace_resample: int = 100
    critic_epochs: int = 5
    critic_minibatches: int = 4
    wm_hidden: str = "1024,1024,1024"
    enc_hidden: str = "2048,1024,512,256"
    dec_hidden: str = "2048,1024,512,256"
    fail_reset: float = 0.3  # share of resets drawn near recent failures
    # ---- PROBE generation 9: the reset rule as options (defaults = the published program). The simulator reads them at
    #      trace time through the trainer's cfg, so the sweep engine can make them runtime inputs
    max_episode_steps: int = 500  # cap of a training episode in control steps (name of TRACK-SCALE's candidate)
    ep_long_share: float = 0.0  # this share of the worlds keeps a cap of at least 500 steps when max_episode_steps is lower
    reset_uni: float = 0.5  # reset mixture: share of the uniform part ...
    reset_soft: float = 0.4  # ... and of the low-return softmax (the rest, 0.1, is the softmax's running average)
    reset_temp: float = 25.0  # sharpness of the softmax over the bin returns
    bin_ema: float = 0.8  # weight of the old value in the per-bin return average
    fail_decay: float = 0.999  # decay of the per-bin fall statistic per control step. MEASURED (census): with 0.999 the falls of
    #                            the first 100 iterations hold most of the failure share of the resets for the whole run
    ep_long_cap: int = 500  # the episode cap of the ep_long_share worlds (a large value: they play to the end of the clip)
    soft_k: float = 0.0  # TRACK-SCALE (SCALE_02): 0 = the published low-return part softmax(-25 G / Gmax). k > 0: softmax(k z),
    #                      z = (mean G - G) / std G over the start bins, cut at soft_zmax (the published part collapses onto one bin)
    soft_zmax: float = 3.0
    # ---- PROBE generation 10: source worlds (defaults = the published program)
    src_share: float = 0.0  # this share of the worlds (the last ones by index) resets ONLY near current falls and probe focus
    src_cap: int = 500  # the episode cap of the source worlds (they must reach the fall when max_episode_steps is low)
    fail_lead: int = 1  # the failure part resets 1..fail_lead bins before a fall (1 = the published rule, at most 10)
    prior_share: float = 0.0  # PRE: this share of the source worlds' resets goes near bins with a tilted reference root
    prior_r22: float = -0.3  # ... a bin counts when its lowest reference R22 (1 = upright, below 0 = inverted) is below this
    prior_lead: int = 6  # ... and the resets are spread over the bins 0..prior_lead before it (at most 10)
    def_share: float = 0.0  # ALGO: this share of the base resets goes to bins whose running step reward is below the mean
    def_pow: float = 1.0  # ... weight = (mean - bin reward)^def_pow
    def_clipw: float = 1.0  # ... x (1 / bins of the clip)^def_clipw (1 = the evaluator's measure: every clip weighs the same)
    # TRACK-XSALGO generation 11 (label PRE: a mask from the reference motion alone, built in milliseconds): the learner draws a part of its
    # imagination starts and of its world-model windows from buffer transitions whose reference root is tilted now or within hard_lead frames
    hard_slots: float = 0.0  # static: this share of each batch MAY come from such frames (0 = the published sampler, bit for bit)
    hard_r22: float = 0.3  # static: a frame counts when the reference R22 (1 = upright) is below this within the next hard_lead frames
    hard_lead: int = 50  # static: frames of lead-in (50 = one second)
    hard_pi_p: float = 1.0  # runtime: chance that a hard candidate is preferred for an imagination start (0 = uniform again)
    hard_wm_p: float = 1.0  # runtime: the same for the world-model windows
    hard_follow: float = 0.0  # static: chance that a window candidate in a bin where the policy fails NOW is preferred like a hard frame (0 = off)
    hard_follow_pi: float = 0.0  # static: chance that an imagination-start candidate in a failing bin is preferred like a hard frame (0 = off)
    census: int = 0  # 1 (1GPU layout): log per-bin world-steps, terminations, timeouts, resets and the reset statistics
    pi_beta1: float = 0.9
    pi_mom: float = 0.95  # Muon momentum for policy hidden matrices (0.95 = published)
    wm_mom: float = 0.95  # Muon momentum for world-model hidden matrices (0.95 = published)
    ns_steps: int = 5  # Muon Newton-Schulz iterations (5 = published; 3..4 faster)
    ns_polar: int = 0  # 1: Polar Express optimal per-step coefficients (faster orthogonalization in 3 steps)
    pi_normuon: int = 0  # 1: NorMuon per-column RMS equalization on policy hidden matrices
    wm_normuon: int = 0  # 1: NorMuon per-column RMS equalization on world-model hidden matrices
    critic_muon: int = 0  # 1: apply Muon (with ns_steps/ns_polar) to critic hidden matrices
    critic_normuon: int = 0  # 1: NorMuon per-column RMS equalization on critic hidden matrices (with critic_muon=1)
    critic_hidden: str = "256,128"  # critic MLP hidden widths
    critic_sym: int = 0  # 1: exact sagittal mirror invariance for the critic (xmimic/sym.py)
    critic_hlg: int = 0  # 1: HL-Gauss distributional critic over [-v_lim, v_lim]
    critic_hlg_atoms: int = 51
    critic_hlg_zero_init: int = 1  # 1: zero last-layer weights & center bias on E[V]=0
    critic_hlg_sigma: float = 0.75
    critic_hlg_vlim: float = 0.0  # 0 = MAX_STEP_REWARD / (1 - gamma)
    critic_vclip_sym: int = 0  # 1: symmetric clip(V, -v_lim, v_lim) instead of one-sided minimum(V, v_lim)
    pi_clip_value: float = 0.1  # elementwise policy-gradient clip
    pi_ema: float = 0.995  # weight average of the policy; the average is the deployed and evaluated policy
    pi_ema_warm: float = 0.0  # >0: EMA decay warm-up min(target, (1 + t) / (K + t)) after t policy updates (0: off)
    pi_ema_end: float = -1.0  # >=0 with pi_ema_ramp>0: linearly anneal EMA decay target from pi_ema to pi_ema_end
    pi_ema_ramp: int = 0  # policy updates over which EMA decay ramps linearly from pi_ema to pi_ema_end
    term_rot: float = 0.0  # TRACK XSLAYOUT (ALGO): a TRAINING-ONLY extra termination. A training episode and an imagined rollout also end
    #                        when the root rotation angle against the reference is above this many rad (0: off, the published rule).
    #                        The evaluator and the probe sweeps keep the published rule (height and tilt). WHY: jumps1_subject2 fails
    #                        its backward roll when the robot did not follow the turn on the floor 100 to 300 frames earlier, a miss
    #                        that the tilt and height rule cannot see (MEASURED: xmimic/roll_entry.py, 0 of 232 against 0.52).
    warmup_steps: int = 64  # collection steps before the first update
    contact_reward: float = 0.25
    wm_mirror: float = 0.5  # share of each world-model batch mirrored left-right
    pi_lr_mult: float = 4.0  # policy LR multiplier until the decay trigger, then ramped down to pi_lr_end over lr_decay_len
    pi_lr_end: float = 1.0  # target policy LR multiplier at end of decay (1.0 = v3 default)
    pi_lr_cos: int = 0  # 1: cosine ramp from pi_lr_mult to pi_lr_end over lr_decay_len (0: linear)
    lr_decay_fix: int = 0  # 1: allow lr_decay_by to fire even when lr_decay_ret == 0 (fixes v3 dead-trigger bug)
    pi_wd: float = 0.0  # >0: decoupled weight decay on 2D policy weight matrices (MuonW/AdamW)
    lr_decay_interval: int = 0  # 0 preserves log_every. Use 50 to reproduce the short-run trigger window.
    lr_decay_ret: float = 0.75  # decay trigger: mean episode return of a decision window reaches this ...
    lr_decay_len: int = 300
    lr_decay_by: int = 1400  # ... or this iteration is reached
    lr_decay_iters: int = 250_000  # cosine LR schedule length
    # ---- evaluation-guided resets: probe sweeps of the averaged policy over all clips under evaluation conditions; the
    #      failures they find become a focus distribution for the training resets (BlinkMimic --eprobe_*)
    eprobe_share: float = 0.15  # share of resets drawn from the focus distribution (0 disables the probes)
    eprobe_tile: int = 300  # one probe world per tile of this many frames (1,489 worlds for the 40 clips)
    eprobe_lead_min: int = 200  # probes start a random lead before their tile
    eprobe_lead_max: int = 450
    eprobe_every: int = 125  # a sweep starts every this many iterations ...
    eprobe_start: int = 1000  # ... from this iteration on
    eprobe_win: int = 10  # failures spread over this many bins before them
    eprobe_decay: float = 0.7  # decay of the failure counts per sweep
    eprobe_async: int = 20  # 1GPU layout: sweep steps per training iteration while a sweep runs
    eprobe_trip: int = 0  # PROBE track, layouts with a prober: 1 = a sweep runs lead + tile steps (what the 1GPU layout's
    #                       in-loop sweep runs) in place of lead_max + tile. The steps that are cut record nothing.
    eprobe_catchup: int = 0  # PROBE track, layouts with a prober: 1 = a sweep that fell due while the prober was busy is not
    #                          skipped, it starts as soon as the prober is idle (ALGO: more sweeps on fast layouts).
    clock_prime: int = 0  # PROBE track, start-up work that upstream runs inside the training clock: 1 = build the run log
    #                       (its test vector, small eager programs) and compile the small rows / flat programs before the
    #                       clock (every layout but FP). 2 (1GPU, AL / ALP, AWL / AWLP) = also run the warm-up program once
    #                       (1GPU: and one iteration program) on a scratch copy before the clock
    #                       (Warp kernel loads, first CUDA graph capture) and touch the replica's memory on the world-model
    #                       card. The training itself is unchanged. The time is printed like the compile time.
    log_thread: int = 0  # PROBE track, AWL / AWLP: 1 = a logger thread reads and stacks the statistics of a log interval and
    #                      writes the row. Upstream does it on the main thread (about 1,300 eager calls per interval), which
    #                      stalls the learner dispatch. The logged values are the same.
    eprobe_lean: int = 0  # PROBE track: 1 = a probe sweep step skips the reward (forward kinematics and reference gathers).
    #                       A sweep reads only the termination, so its result is the same. All layouts.
    eprobe_relay: int = 0  # PROBE track (ALGO), every layout (1GPU in-loop sweeps and the prober of the others): 1 = relay probes. At every sweep a probe goes on into the next tile
    #                        of its clip from the state it reached (no reset, no lead). The probe of a clip's last tile starts
    #                        the clip again from its first frame, a failed probe restarts on the reference at its new tile.
    #                        A sweep is eprobe_tile steps. The probes then play whole clips, as the evaluator does.
    # ---- run
    log_every: int = 50  # iterations per log line (and per compiled program on one GPU)
    ckpt_every: int = 100
    seed: int = 0
    motion_dir: str = "data/lafan1_g1"
    log_dir: str = "runs/xmimic"
    max_minutes: float = 0.0  # stop after this much training time (0: run all iterations)
    # ---- physics call (machinery, the same MuJoCo Warp step: xmimic/thin.py)
    phys_call: str = "mjx"  # mjx (reference: 4 MJX steps per control step) | thin (one direct MuJoCo Warp call per control step)
    phys_graph: str = "staged"  # thin: staged | staged_ex (graph on Warp's staging buffers, captured once) | warp (per address set)
    phys_fuse: int = 0  # thin: 1 = the three backward tree passes as one kernel each, 2 = also 9 launches per solver trip, 3 = also strided solver row kernels (2 and 3 need --phys_dense 0)
    phys_dense: int = 0  # thin: 1 = dense constraint Jacobian
    phys_cull: int = 0  # thin: 1 = same contacts, short narrow phase (box-against-plane filter, hull walk from a start table)
    # ---- layout and learner
    layout: str = "1GPU"  # 1GPU | FP1 | FP | AL | ALP | AWL | AWLP (README, "How it gets fast")
    learner: str = "fast"  # fast (xmimic/fast.py) | reference (xmimic/algorithm.py): the same algorithm
    prober_gpu: int = -1  # FP1 / AL / AWL: GPU of the prober process (-1: GPU 0 for FP1, GPU 1 for AL and AWL)
    critic_offload: int = 1  # AWL / AWLP: run the critic fit on the world-model learner's GPU (one iteration older critic)
    learner_xla: str = "xla_gpu_command_buffer_scheduling_mode:CONCURRENT"  # XLA options of the learner programs only
    #                                                                          (AL, ALP, AWL, AWLP), "key:value,..."
    # ---- TRACK NN: network layers and normalization (the defaults are the published networks)
    pi_norm: str = "none"  # policy encoder and decoder: none | ln | rms | dyt on every hidden layer, ln1 | rms1 | dyt1 on the first only
    wm_norm: str = "ln"  # world model hidden layers: ln | rms | dyt | none (also ln1 | rms1 | dyt1)
    #                      TRACK NN (patch NN_02): "rms" learns as fast per iteration and costs less
    critic_norm: str = "none"
    pi_act: str = "elu"  # elu | silu | gelu | relu | mish | tanh
    wm_act: str = "silu"
    critic_act: str = "elu"
    pi_gclip: float = 0.0  # TRACK OPT (ALGO): robust backward pass of the imagination. At every imagined step the cotangent that a rollout sends back through the step carry is clipped to pi_gclip times the batch median of its norm. 0 = off (published), 4 = measured
    gclip_mode: str = ""  # "" (= env XMIMIC_GCLIP_MODE or "median") | median | ffi | sort | bmed | rms | winsor
    pi_gam: float = 0.0  # TRACK OPT (ALGO): the actor's own discount of the imagined rewards. 0 = gamma (published). 1.02 weighs deep imagined rewards more. The terminal value keeps gamma**H
    pi_out_gain: float = 0.01  # scale of the decoder's last weight matrix at the start
    pi_sym: int = 0  # TRACK NN (ALGO): 1 = the policy is exactly left-right equivariant by weight ties (xmimic/sym.py)
    wm_sym: int = 0  # TRACK NN (ALGO): 1 = the world model is exactly left-right equivariant (use it with --wm_mirror 0)
    z_dim: int = 32  # width of the goal encoding
    wm_unit: int = 0  # 1: after every step project the world model's Muon matrices back to their start Frobenius norm
    pi_unit: int = 0  # the same for the policy's Muon matrices
    # ---- simulation and memory
    physics: str = "mjwarp"  # mjwarp (MJX, MuJoCo Warp: the reference) | nabla (NablaEngine forest engine, training sim only)
    nabla_iters: int = 100  # nabla: Newton iteration cap per substep (the model's own cap)
    nabla_hull: int = 0  # nabla: 1 = start tables for the plane-versus-mesh hull walk (xmimic/nabla_fast.py, same end vertex but for ties)
    nabla_defer: int = 1  # nabla: 0 = -DCV_DEFER=0, the mesh pairs inside k_pre (bitwise the same, pays only with --nabla_hull 1)
    nabla_defs: str = ""  # nabla: more -D options of the forward unit, comma separated (H200: SPLIT_POST_MINB=16, bitwise the same)
    probe_physics: str = "mjwarp"  # mjwarp | nabla: physics of the probe sweeps (evaluation conditions: no CoM offset,
    #                                friction 1, where NablaEngine equals MuJoCo at float32 level)
    njmax: int = 256  # MuJoCo Warp constraint rows per world (BlinkMimic: 500; 256 overflows a few times per run)
    imag_remat: str = "none"  # none | dots | full: recompute imagination activations in the backward pass to save memory
    # ---- opt-in sim2real and shaping (all default 0 / "default" = zero overhead on headline benchmarks)
    trust_xml: int = 0  # 1: keep scene.xml parameters without checking/overwriting from meta["exact"]
    sim2real: int = 0  # 1: enable hardware-ready preset (obs_mode=tilt, settled_starts=1, delay 0-40 ms, speed_limit=1, dr_pd=0.15, smoothness + self-col)
    obs_mode: str = "default"  # default (BlinkMimic global-yaw ref ori) | tilt (yaw-cancelled IMU-only tracking, zero mocap/odometry)
    settled_starts: int = 0  # 1: initialize a_prev = (q - default_q - dq0) / alpha on reset (removes step-0 handover impulse)
    delay_max_substeps: int = 0  # >0: substep-exact action delay U{0..N} substeps (8 = 0..40 ms) + differentiable substep-averaged delay in WM/BPTT
    speed_limit: int = 0  # 1: asymmetric DC motor torque-speed curve (rolls off motoring torque, preserves full regenerative braking)
    dr_pd: float = 0.0  # >0: per-episode kp/kd randomization U[1-d, 1+d] + true floor+robot friction randomization [0.4, 1.25]
    track_dense: float = 0.0  # >0: pseudo-Huber dense body/root tracking aid in imagination
    td_fade_it: int = 0  # >0: linearly fade track_dense from 1 to 0 over the first td_fade_it policy updates (0: constant)
    w_q_track: float = 0.0  # >0: direct joint-position tracking exp(-mean((q - ref_q)^2) / 0.25) in imagination
    w_action_jerk: float = 0.0  # <0: 2nd-order action smoothness sum((a_t - 2 a_{t-1} + a_{t-2})^2) in imagination
    w_qacc: float = 0.0  # <0: joint velocity-delta (accel) penalty sum((qd_t - qd_{t-1})^2) in imagination
    w_torque_lim: float = 0.0  # <0: pre-clip torque-near-limit penalty sum(relu(|tau|/effort - 0.85)^2) in imagination
    w_self_col: float = 0.0  # <0: differentiable JAX FK non-adjacent body-sphere self-collision penalty in imagination
    # ---- zero-overhead stability & accuracy options (all default 0 = bitwise unchanged)
    critic_vmax: int = 0  # 1: clamp critic bootstrap & GAE targets to MAX_STEP_REWARD/(1-gamma) and skip critic fit on non-finite actor grad
    reset_keep_sq: int = 0  # 1: effort-squared rehearsal memory (soft^2 instead of soft) in reset mixture
    wm_huber: float = 0.0  # >0: pseudo-Huber delta in wm_loss (0 = MSE; dampens rare contact-spike outliers)
    wm_step_gamma: float = 1.0  # geometric weight wm_step_gamma**j across wm_window steps (1.0 = uniform)
    wm_strapdown: int = 0  # 1: singularity-free SO(3) body-frame strapdown world model (policy obs/goal untouched)
    st_term: int = 0  # 1: straight-through forward-sharp / backward-smooth sigmoid in mdp.soft_termination
    st_term_sharp: float = 0.25  # forward temp / backward temp ratio for st_term=1
    pi_term_credit: int = 1  # 0: stop_gradient(d) in imagined actor return (critic still sees d)

    @property
    def gpus(self) -> int:
        return GPUS_PER_LAYOUT[self.layout]


SIM2REAL_DEFAULTS = {
    "obs_mode": "tilt",
    "settled_starts": 1,
    "delay_max_substeps": 8,
    "speed_limit": 1,
    "dr_pd": 0.15,
    "w_q_track": 0.3,
    "w_action_jerk": -0.07,
    "w_qacc": -0.004,
    "w_torque_lim": -0.25,
    "w_self_col": -2.0,
}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="Train XMimic (all options: xmimic/config.py).", allow_abbrev=False)
    for f in dataclasses.fields(Config):
        p.add_argument("--" + f.name, type=type(f.default), default=f.default)
    ns = p.parse_args(argv)
    # Apply --sim2real 1 bundle only to fields that were not explicitly overridden on the CLI
    raw = list(argv) if argv is not None else None
    if ns.sim2real:
        import sys

        toks = {a.partition("=")[0] for a in (sys.argv[1:] if raw is None else raw)}
        for k, v in SIM2REAL_DEFAULTS.items():
            if f"--{k}" not in toks:
                setattr(ns, k, v)
    cfg = Config(**vars(ns))
    assert cfg.layout in LAYOUTS, f"--layout must be one of {LAYOUTS}"
    assert cfg.learner in ("fast", "reference"), "--learner must be fast or reference"
    assert cfg.learner == "fast" or (cfg.pi_gclip == 0 and cfg.pi_gam == 0), "--pi_gclip and --pi_gam are read by --learner fast only"
    assert cfg.imag_remat in ("none", "dots", "full"), "--imag_remat must be none, dots or full"
    assert cfg.obs_mode in ("default", "tilt"), "--obs_mode must be default or tilt"
    assert cfg.gclip_mode in ("", "median", "ffi", "sort", "bmed", "rms", "winsor"), "--gclip_mode invalid"
    assert 0 <= cfg.delay_max_substeps <= 8, "--delay_max_substeps must be in [0, 8] (0..40 ms)"
    norms = ("none", "ln", "rms", "dyt", "ln1", "rms1", "dyt1")
    acts = ("elu", "silu", "gelu", "relu", "mish", "tanh")
    assert cfg.pi_norm in norms and cfg.wm_norm in norms and cfg.critic_norm in norms, f"norms must be one of {norms}"
    assert cfg.pi_act in acts and cfg.wm_act in acts and cfg.critic_act in acts, f"activations must be one of {acts}"
    assert cfg.pi_wd >= 0.0 and cfg.pi_lr_end >= 0.0 and cfg.critic_hlg_atoms >= 3, "invalid pi_wd/pi_lr_end/critic_hlg_atoms"
    assert cfg.st_term_sharp > 0.0 and cfg.wspace_std >= 0.0 and cfg.wspace_radial_cap > 0.0, "invalid st_term_sharp/wspace"
    assert (cfg.pi_ema_end < 0.0 or cfg.pi_ema_end < 1.0) and cfg.pi_ema_ramp >= 0, "invalid pi_ema_end/pi_ema_ramp"
    return cfg
