"""Build controlled follow-up training variants.

Variants
  TERM25_B00   B00 plus a 25 cm local peak in hard and soft termination.
  RISK_MEAN    peak-loss model with the five local errors averaged spatially.
  RISK_UNIFORM peak-loss model with uniform alive-frame temporal weights.
  POS2X_B00    B00 with the body-position reward term multiplied by two.

The two architecture ablations discussed separately are intentionally absent.
"""
from __future__ import annotations
import shutil
from pathlib import Path

VARIANTS = {
    "TERM25_B00": {"source": "B00", "actor": "baseline", "patch": "termination_local_25cm", "description": "B00 with 25 cm local termination only"},
    "RISK_MEAN": {"source": "RISK_MLP", "actor": "baseline", "patch": "peak_spatial_mean", "description": "peak-loss model with five-point spatial mean"},
    "RISK_UNIFORM": {"source": "RISK_MLP", "actor": "baseline", "patch": "temporal_uniform", "description": "peak-loss model with uniform alive-frame weighting"},
    "POS2X_B00": {"source": "B00", "actor": "baseline", "patch": "body_position_reward_2x", "description": "B00 with body-position reward weight multiplied by two"},
}

def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected one occurrence in {path}: {count}\\n{old}")
    path.write_text(text.replace(old, new), encoding="utf8")

def copy_runtime(src: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

def add_track_peak_if_missing(text: str) -> str:
    """B00 has no peak-loss helper, so add the same five-body proxy used by RT01."""
    if "def track_peak(" in text:
        return text
    marker = "def state_dim(J: int) -> int:\n"
    if text.count(marker) != 1:
        raise RuntimeError("cannot locate mdp state_dim marker")
    helper = '''def track_peak(bp, bR, rp, rR, rb):
    p, R = bp[:, 0], bR[:, 0]
    align = mm3(yaw_mat(R), yaw_mat(rR).transpose(-1, -2))
    anchor = torch.cat((p[:, :2], rp[:, 2:3]), -1)
    delta = (anchor[:, None] - bp) + mv3(align[:, None], rb - rp[:, None])
    dz = (delta * bR[..., 2]).sum(-1)
    return torch.stack((dz[:, 0], dz[:, 3], dz[:, 6], dz[:, 10], dz[:, 13]), -1).abs().amax(-1)

'''
    return text.replace(marker, helper + marker)

def patch_term25(runtime: Path) -> None:
    p = runtime / "src/blinkmimic/mdp.py"
    text = add_track_peak_if_missing(p.read_text(encoding="utf8"))
    p.write_text(text, encoding="utf8")
    old = '''    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive
'''
    new = '''    def local_peak(self, S, f) -> torch.Tensor:
        p, R, v, w, q, qd = S
        bp, bR, _, _ = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        return track_peak(bp, bR, rp, rR, self.motion.body_p[f])

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt) | (self.local_peak(S, f) > 0.25)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        local = torch.sigmoid((self.local_peak(S, f) - 0.25) / tz)
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt)) * (1 - local)
        return 1 - alive
'''
    replace_once(p, old, new)

def patch_spatial_mean(runtime: Path) -> None:
    p = runtime / "src/blinkmimic/mdp.py"
    replace_once(p, "    return torch.stack((dz[:, 0], dz[:, 3], dz[:, 6], dz[:, 10], dz[:, 13]), -1).abs().amax(-1)\n", "    return torch.stack((dz[:, 0], dz[:, 3], dz[:, 6], dz[:, 10], dz[:, 13]), -1).abs().mean(-1)\n")

def patch_temporal_uniform(runtime: Path) -> None:
    p = runtime / "src/blinkmimic/train.py"
    replace_once(p, "    focus = torch.softmax(risk.detach() / .025, dim=0) * c_t.detach()\n", "    alive = c_t.detach()\n    focus = alive / alive.sum(0, keepdim=True).clamp_min(1e-8)\n")

def patch_position_2x(runtime: Path) -> None:
    p = runtime / "src/blinkmimic/mdp.py"
    replace_once(p, "            torch.exp(-e_pos / c.body_pos_std**2)\n", "            2.0 * torch.exp(-e_pos / c.body_pos_std**2)\n")

