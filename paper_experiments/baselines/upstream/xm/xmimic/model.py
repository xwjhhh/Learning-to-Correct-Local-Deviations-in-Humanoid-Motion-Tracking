"""The Unitree G1 tracking scene as a MuJoCo model, with the simulation options BlinkMimic applies at runtime.

``assets/g1/scene.xml`` and ``meta.json`` were exported from BlinkMimic's mjlab scene (tools/export_g1_from_blinkmimic.py);
the meshes are downloaded by tools/download_data.sh. The XML prints floats with about 7 significant digits, so the fields
it rounds (actuator gains, control ranges, armature, masses, inertias) are restored from the exact values in meta.json:
every compared model array then matches mjlab's.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "g1"


def load_meta(path: Path = ASSETS) -> dict:
    """Robot metadata: joint and body order, actuators, default pose, action scale, domain randomization, solver options."""
    return json.loads((path / "meta.json").read_text())


def load_model(path: Path = ASSETS, trust_xml: bool = False) -> tuple[mujoco.MjModel, dict]:
    """(MjModel with BlinkMimic's solver options and exact parameter values, metadata).

    Guards against silent mismatches between ``scene.xml`` and ``meta["exact"]`` (e.g., if PD gains or masses are
    edited in ``scene.xml`` without regenerating ``meta.json``). Pass ``trust_xml=True`` to keep XML values as-is.
    """
    if not (path / "assets" / "meshes").is_dir():
        raise FileNotFoundError(f"G1 meshes not found in {path / 'assets' / 'meshes'}: run tools/download_data.sh first")
    meta = load_meta(path)
    m = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    s = meta["sim"]
    m.opt.timestep = s["timestep"]
    m.opt.integrator = s["integrator"]
    m.opt.cone = s["cone"]
    m.opt.solver = s["solver"]
    m.opt.iterations = s["iterations"]
    m.opt.tolerance = s["tolerance"]
    m.opt.ls_iterations = s["ls_iterations"]
    m.opt.ls_tolerance = s["ls_tolerance"]
    m.opt.ccd_iterations = s["ccd_iterations"]
    m.opt.impratio = s["impratio"]
    if not trust_xml:
        for field, value in meta["exact"].items():
            cur = np.asarray(getattr(m, field), dtype=np.float64)
            exact = np.asarray(value, dtype=np.float64).reshape(cur.shape)
            if not np.allclose(cur, exact, rtol=1e-4, atol=1e-4):
                diff = float(np.abs(cur - exact).max())
                raise ValueError(
                    f"scene.xml and meta.json['exact']['{field}'] disagree (max diff {diff:.3e} > 1e-4). "
                    "Regenerate meta.json after editing scene.xml, or pass --trust_xml 1 to use XML values."
                )
            getattr(m, field)[:] = exact
    return m, meta
