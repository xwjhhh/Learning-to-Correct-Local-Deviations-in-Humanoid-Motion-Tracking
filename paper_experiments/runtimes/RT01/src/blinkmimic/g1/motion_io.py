"""LAFAN1 CSV and HumanTracker G1 NPZ reference trajectories."""

from pathlib import Path

import numpy as np


HUMANTRACKER_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def load_motion_file(path, target_joints):
    """Read root position, wxyz quaternion, joints in target order, and source FPS."""
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        raw = np.loadtxt(path, delimiter=",", ndmin=2)[:, :36]
        quat_columns, source_joints, fps = [6, 3, 4, 5], HUMANTRACKER_JOINTS, 30.0
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as motion:
            raw = motion["qpos"]
            source_joints = HUMANTRACKER_JOINTS
            if "joint_names" in motion:
                source_joints = tuple(motion["joint_names"].astype(str).tolist())
            fps = float(np.asarray(motion["fps"]).item()) if "fps" in motion else 50.0
        quat_columns = [3, 4, 5, 6]
    else:
        raise ValueError(f"Unsupported G1 motion extension: {path}")
    if raw.ndim != 2 or raw.shape[1] != 36 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError(f"Expected at least two finite 36-column G1 poses: {path}")
    if len(source_joints) != 29 or set(source_joints) != set(target_joints):
        raise ValueError(f"Motion joint names do not match the 29 G1 joints: {path}")
    quat = raw[:, quat_columns]
    if not np.isfinite(fps) or fps <= 0 or np.any(np.linalg.norm(quat, axis=1) < 1e-8):
        raise ValueError(f"Invalid frame rate or zero root quaternion: {path}")
    joint_columns = [7 + source_joints.index(name) for name in target_joints]
    return raw[:, :3], quat, raw[:, joint_columns], fps
