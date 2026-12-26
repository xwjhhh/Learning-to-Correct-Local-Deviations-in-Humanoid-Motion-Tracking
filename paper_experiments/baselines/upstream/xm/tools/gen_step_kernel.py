"""Generate native/xmk_step.inc: the CUDA C text of the per-row step kernels of the policy update (TRACK LEARNER).

    python3 -I tools/gen_step_kernel.py            write native/xmk_step.inc
    python3 -I tools/gen_step_kernel.py --check    also run the same generated statements as Python (float64) against a
                                                   plain transcription of the reference functions and against finite
                                                   differences (pure Python, no JAX, no GPU)

LANES (generation 6): a GPU thread runs about 45 scalar statements per microsecond, so a kernel is as slow as its longest
thread program. Every world gets several threads ("lanes"). A joint lane computes the outputs of ONE joint (one program for
all joints, the joint number shifts every index). A core lane computes a group of root outputs with only the statements that
group needs (shared work is repeated). The backward kernel uses that the transposed map is linear in the cotangents: a core
lane sweeps back from ITS group of output cotangents only, the lanes' partial input gradients are added in a fixed order
through shared memory. A joint warp holds ONE row, the thread's place in the warp is the joint: its loads and stores are
then coalesced (MEASURED on L40S: 32 rows per joint warp cost 13 us more per kernel). Layout: XM_STEP_CFG=F<n>B<m>[-t<threads
per forward block>][-y] at generation time (default F6B5-t64, F1B1 = one core lane each, -y = the first layout).

The block (one world = one row, no reductions over rows):
    in : X (76) = p, R (row-major), v, w, q, qd        state S of nets.wm_integrate
         Y (70) the world model's raw output, A (29) the action, RR (9) the reference root rotation of frame f+1,
         NZ (99) the observation noise, DQ0 (29) the joint offsets of the row,
         C  (509) = out_norm std, out_norm mean, default_q, obs_norm mean, obs_norm std, in_norm mean[:71], in_norm std[:71]
    out: X1 (76) = nets.wm_integrate(S, Y * std + mean, dt)
         O  (99) = rn_apply(obs_norm, mdp.obs(S1, A, RR) + NZ)                      (the new frame of the history)
         FT (71) = rn_apply(in_norm, mdp.invariant_features(S1))                    (the state part of the next wm input)
The forward statements are recorded on a tape of scalar operations, the reverse sweep is derived from the tape. The
backward kernel recomputes the few forward values that it needs from X, Y, RR and C.
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
from collections import defaultdict

J = 29
DT, DRIFT_W = 0.02, 0.625
NX, NY, NO, NF = 18 + 2 * J, 12 + 2 * J, 3 * J + 12, 13 + 2 * J
C_OSTD, C_OMEAN, C_DQ, C_BMEAN, C_BSTD, C_IMEAN, C_ISTD, NC = 0, NY, 2 * NY, 2 * NY + J, 2 * NY + J + NO, 2 * NY + J + 2 * NO, 2 * NY + J + 2 * NO + NF, 2 * NY + J + 2 * NO + 2 * NF
DIFF = ("X", "Y", "A")  # arrays with a gradient


class Tape:
    def __init__(self):
        self.ops, self.inputs = [], {}

    def node(self, *op):
        self.ops.append(op)
        return V(self, len(self.ops) - 1)

    def inp(self, arr, k):
        if (arr, k) not in self.inputs:
            self.inputs[(arr, k)] = self.node("in", arr, k)
        return self.inputs[(arr, k)]


class V:
    __slots__ = ("t", "i")

    def __init__(self, t, i):
        self.t, self.i = t, i

    def _c(self, o):
        return o if isinstance(o, V) else self.t.node("const", float(o))

    def __add__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.t.node("add", self.i, self._c(o).i)

    __radd__ = __add__

    def __sub__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.t.node("sub", self.i, self._c(o).i)

    def __rsub__(self, o):
        return -self if o == 0.0 else self.t.node("sub", self._c(o).i, self.i)

    def __mul__(self, o):
        if isinstance(o, float):
            if o == 0.0:
                return 0.0
            if o == 1.0:
                return self
        return self.t.node("mul", self.i, self._c(o).i)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self.t.node("div", self.i, self._c(o).i)

    def __rtruediv__(self, o):
        return self.t.node("div", self._c(o).i, self.i)

    def __neg__(self):
        return self.t.node("neg", self.i)


def fn1(name, x):
    return x.t.node(name, x.i)


def sel(c, x, y):
    t = c.t
    return t.node("sel", c.i, x.i if isinstance(x, V) else t.node("const", float(x)).i, y.i if isinstance(y, V) else t.node("const", float(y)).i)


# ---------------------------------------------------------------- the reference math on lists (rot.py, nets.py, mdp.py)
def s3(a, b, c):  # a reduction over three elements in index order
    return (a + b) + c


def mv(A, v):  # rot.mv3
    return [s3(A[i][0] * v[0], A[i][1] * v[1], A[i][2] * v[2]) for i in range(3)]


def mtv(A, v):  # rot.mv3(rot.tr3(A), v)
    return [s3(A[0][i] * v[0], A[1][i] * v[1], A[2][i] * v[2]) for i in range(3)]


def mm(A, B):  # rot.mm3
    return [[s3(A[i][0] * B[0][k], A[i][1] * B[1][k], A[i][2] * B[2][k]) for k in range(3)] for i in range(3)]


def mtm(A, B):  # rot.mm3(rot.tr3(A), B)
    return [[s3(A[0][i] * B[0][k], A[1][i] * B[1][k], A[2][i] * B[2][k]) for k in range(3)] for i in range(3)]


def step_math(X, Y, A, RR, NZ, DQ0, C, sqrt, sin, cos, lt, where, strapdown: bool = False):
    """The block on any scalar type. Returns (X1, O, FT) as lists."""
    p, R, v, w, q, qd = X[0:3], [X[3 + 3 * i : 6 + 3 * i] for i in range(3)], X[12:15], X[15:18], X[18 : 18 + J], X[18 + J :]
    rr = [RR[3 * i : 3 * i + 3] for i in range(3)]
    d = [Y[k] * C[C_OSTD + k] + C[C_OMEAN + k] for k in range(NY)]
    dp, dth, dv, dw, dq, dqd = d[0:3], d[3:6], d[6:9], d[9:12], d[12 : 12 + J], d[12 + J :]
    Rdv, Rdw = mv(R, dv), mv(R, dw)
    v1 = [v[i] + Rdv[i] for i in range(3)]
    w1 = [w[i] + Rdw[i] for i in range(3)]
    qd1 = [qd[j] + dqd[j] for j in range(J)]
    a, b = DT * (1 - DRIFT_W), DT * DRIFT_W

    def yaw(M):  # rot.yaw_mat
        fx, fy = M[0][0], M[1][0]
        n = sqrt(fx * fx + fy * fy + 1e-9)
        c, s = fx / n, fy / n
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

    Yw = R if strapdown else yaw(R)
    gp = mtv(Yw, [a * v[i] + b * v1[i] for i in range(3)])
    gth = mtv(R, [a * w[i] + b * w1[i] for i in range(3)])
    gq = [a * qd[j] + b * qd1[j] for j in range(J)]
    Yd = mv(Yw, [dp[i] + gp[i] for i in range(3)])
    p1 = [p[i] + Yd[i] for i in range(3)]
    u = [dth[i] + gth[i] for i in range(3)]  # rot.so3_exp(u)
    th2 = s3(u[0] * u[0], u[1] * u[1], u[2] * u[2])
    th = sqrt(th2 + 1e-12)
    small = lt(th2, 1e-8)
    ca = where(small, 1 - th2 / 6, sin(th) / th)
    cb = where(small, 0.5 - th2 / 24, (1 - cos(th)) / (th2 + 1e-12))
    K = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]]
    KK = mm(K, K)
    E = [[((1.0 if i == k else 0.0) + ca * K[i][k]) + cb * KK[i][k] for k in range(3)] for i in range(3)]
    R1 = mm(R, E)
    q1 = [(q[j] + dq[j]) + gq[j] for j in range(J)]
    X1 = p1 + R1[0] + R1[1] + R1[2] + v1 + w1 + q1 + qd1
    # mdp.obs(S1, A, rr) + noise, normalized
    Rtw = mtv(R1, w1)
    M = mtm(R1, rr)
    o = [(q1[j] - C[C_DQ + j]) - DQ0[j] for j in range(J)] + qd1 + Rtw + [-R1[2][k] for k in range(3)] + list(A) + [M[0][0], M[0][1], M[1][0], M[1][1], M[2][0], M[2][1]]
    O = [((o[k] + NZ[k]) - C[C_BMEAN + k]) / C[C_BSTD + k] for k in range(NO)]
    # mdp.invariant_features(S1, strapdown=strapdown), normalized
    if strapdown:
        ori6 = [R1[2][0], R1[2][1], 0.0, R1[2][2], 0.0, 0.0]
    else:
        T6 = mtm(yaw(R1), R1)
        ori6 = [T6[0][0], T6[0][1], T6[1][0], T6[1][1], T6[2][0], T6[2][1]]
    f = [p1[2]] + ori6 + mtv(R1, v1) + Rtw + q1 + qd1
    FT = [(f[k] - C[C_IMEAN + k]) / C[C_ISTD + k] for k in range(NF)]
    return X1, O, FT


# ---------------------------------------------------------------- tape -> statements
def build(strapdown: bool = False):
    t = Tape()
    arr = lambda name, n: [t.inp(name, k) for k in range(n)]  # noqa: E731
    ins = (arr("X", NX), arr("Y", NY), arr("A", J), arr("RR", 9), arr("NZ", NO), arr("DQ0", J), arr("C", NC))
    outs = step_math(*ins, lambda x: fn1("sqrt", x), lambda x: fn1("sin", x), lambda x: fn1("cos", x),
                     lambda x, c: x.t.node("lt", x.i, x.t.node("const", float(c)).i), sel, strapdown=strapdown)  # fmt: skip
    return t, dict(zip(("X1", "O", "FT"), outs))


def lit(v, lang):
    s = "%.9g" % v
    if lang == "py":
        return "(" + repr(v) + ")"
    if "." not in s and "e" not in s and "inf" not in s:
        s += ".0"
    return s + "f"


class Emit:
    def __init__(self, t, lang, jsh=False):
        self.t, self.lang, self.used, self.jsh = t, lang, set(), (" + j" if jsh else "")

    def ref(self, i):  # the name of a primal value (recorded: the backward kernel computes only what it reads)
        self.used.add(i)
        return f"t{i}"

    def primal(self, i):
        op, L = self.t.ops[i], self.lang
        k, r = op[0], lambda j: f"t{j}"
        if k == "in":
            return f"{op[1]}[{op[2]}{self.jsh}]" if L == "py" else f"p{op[1]}[{op[2]}{self.jsh}]"
        if k == "const":
            return lit(op[1], L)
        if k in ("add", "sub", "mul", "div"):
            return f"({r(op[1])} {dict(add='+', sub='-', mul='*', div='/')[k]} {r(op[2])})"
        if k == "neg":
            return f"(-{r(op[1])})"
        if k in ("sqrt", "sin", "cos"):
            return (f"math.{k}" if L == "py" else f"{k}f") + f"({r(op[1])})"
        if k == "lt":
            return f"({r(op[1])} < {r(op[2])})"
        if k == "sel":
            return f"({r(op[2])} if {r(op[1])} else {r(op[3])})" if L == "py" else f"({r(op[1])} ? {r(op[2])} : {r(op[3])})"
        raise ValueError(k)

    def deps(self, i):
        op = self.t.ops[i]
        return [] if op[0] in ("in", "const") else [x for x in op[1:]]

    def stmt(self, name, expr):
        return f"{name} = {expr}" if self.lang == "py" else f"const float {name} = {expr};"

    def forward(self, need=None):
        """Statements of the primal values (all, or only the nodes in ``need`` and what they depend on)."""
        n = len(self.t.ops)
        keep = [need is None] * n
        if need is not None:
            for i in sorted(need, reverse=True):
                keep[i] = True
            for i in range(n - 1, -1, -1):
                if keep[i]:
                    for j in self.deps(i):
                        keep[j] = True
        out = []
        self.kept = [i for i in range(n) if keep[i]]
        for i in range(n):
            if keep[i]:
                e = self.primal(i)
                if self.t.ops[i][0] == "lt" and self.lang != "py":
                    out.append(f"const bool t{i} = {e};")
                else:
                    out.append(self.stmt(f"t{i}", e))
        return out

    def reverse(self, outs, seeds):
        """Reverse sweep. outs: {name: [node or float]}, seeds: {name: array name of the cotangent}. Returns (statements,
        {(input array, index): adjoint name})."""
        t, L = self.t, self.lang
        n = len(t.ops)
        active = [False] * n
        for i, op in enumerate(t.ops):
            active[i] = (op[1] in DIFF) if op[0] == "in" else (op[0] not in ("const", "lt") and any(active[j] for j in (op[2:] if op[0] == "sel" else op[1:])))
        contrib = defaultdict(list)
        for name, vals in outs.items():
            for k, v in enumerate(vals):
                if isinstance(v, V) and active[v.i]:
                    contrib[v.i].append(f"{seeds[name]}[{k}{self.jsh}]" if L == "py" else f"p{seeds[name]}[{k}{self.jsh}]")
        st, grads = [], {}
        zero = "0.0" if L == "py" else "0.0f"
        half = "0.5" if L == "py" else "0.5f"
        for i in range(n - 1, -1, -1):
            if not active[i] or not contrib[i]:
                continue
            b = f"b{i}"
            st.append(self.stmt(b, "(" + " + ".join(contrib[i]) + ")"))
            op = t.ops[i]
            k = op[0]

            def push(j, e):  # e: a function, so a primal value is only marked as read when the operand has a gradient
                if active[j]:
                    contrib[j].append(e())

            if k == "in":
                grads[(op[1], op[2])] = b
            elif k == "add":
                push(op[1], lambda: b), push(op[2], lambda: b)
            elif k == "sub":
                push(op[1], lambda: b), push(op[2], lambda: f"(-{b})")
            elif k == "mul":
                push(op[1], lambda: f"{b} * {self.ref(op[2])}"), push(op[2], lambda: f"{b} * {self.ref(op[1])}")
            elif k == "div":
                st.append(self.stmt(f"e{i}", f"({b} / {self.ref(op[2])})"))
                push(op[1], lambda: f"e{i}"), push(op[2], lambda: f"(-e{i} * {self.ref(i)})")
            elif k == "neg":
                push(op[1], lambda: f"(-{b})")
            elif k == "sqrt":
                push(op[1], lambda: f"({half} * {b} / {self.ref(i)})")
            elif k == "sin":
                push(op[1], lambda: f"{b} * " + ("math.cos" if L == "py" else "cosf") + f"({self.ref(op[1])})")
            elif k == "cos":
                push(op[1], lambda: f"(-{b}) * " + ("math.sin" if L == "py" else "sinf") + f"({self.ref(op[1])})")
            elif k == "sel":
                c = self.ref(op[1])
                push(op[2], lambda: f"({b} if {c} else {zero})" if L == "py" else f"({c} ? {b} : {zero})")
                push(op[3], lambda: f"({zero} if {c} else {b})" if L == "py" else f"({c} ? {zero} : {b})")
        return st, grads


SEEDS = {"X1": "GX1", "O": "GO", "FT": "GFT"}
GOUT = {"X": "GX", "Y": "GY", "A": "GA"}
_S = lambda n, ks: {(n, k) for k in ks}  # noqa: E731
GROUPS = {
    "p1": _S("X1", range(0, 3)) | _S("FT", [0]), "R1": _S("X1", range(3, 12)), "v1": _S("X1", range(12, 15)), "w1": _S("X1", range(15, 18)),
    "RtwO": _S("O", range(2 * J, 2 * J + 3)), "gO": _S("O", range(2 * J + 3, 2 * J + 6)), "MO": _S("O", range(3 * J + 6, 3 * J + 12)),
    "T6": _S("FT", range(1, 7)), "Rtv": _S("FT", range(7, 10)), "RtwF": _S("FT", range(10, 13)),
}
for _i in range(3):  # finer groups: one column of R1 per lane
    GROUPS[f"MO{_i}"] = _S("O", [3 * J + 6 + 2 * _i, 3 * J + 7 + 2 * _i])
    GROUPS[f"T6{_i}"] = _S("FT", [1 + 2 * _i, 2 + 2 * _i])
    GROUPS[f"Rtv{_i}"] = _S("FT", [7 + _i])
    GROUPS[f"Rtw{_i}"] = _S("O", [2 * J + _i]) | _S("FT", [10 + _i])
    GROUPS[f"R1c{_i}"] = _S("X1", [3 + _i, 6 + _i, 9 + _i])
LAYOUTS = {
    "F1": ["p1+R1+v1+w1+RtwO+gO+MO+T6+Rtv+RtwF"],
    "F3": ["R1+gO+p1+v1+w1", "RtwO+RtwF+Rtv", "MO+T6"],
    "F6": ["R1+gO", "RtwO+RtwF+w1", "Rtv+v1", "MO", "T6", "p1"],
    "F12": ["R1c0+R1c1+gO", "R1c2+p1", "Rtw0+Rtw1+w1", "Rtw2+v1", "Rtv0+Rtv1", "Rtv2", "MO0", "MO1", "MO2", "T60", "T61", "T62"],
    "B1": ["p1+R1+v1+w1+RtwO+gO+MO+T6+Rtv+RtwF"],
    "B5": ["R1+gO", "RtwO+RtwF+w1", "Rtv+v1", "MO+T6", "p1"],
    "B8": ["R1", "gO+p1", "RtwO+w1", "RtwF", "Rtv+v1", "MO", "T6"],
}
JOINT0 = {("X1", 18), ("X1", 18 + J), ("O", 0), ("O", J), ("O", 2 * J + 6), ("FT", 13), ("FT", 13 + J)}
WM_JOINT0 = {("X1", 18), ("X1", 18 + J), ("FT", 13), ("FT", 13 + J)}
WM_FL = ["R1", "RtwF+w1", "Rtv+v1", "T6", "p1"]
WM_BL = ["R1", "RtwF+w1", "Rtv+v1", "T6", "p1"]
SD_FL = ["R1+gO+T6", "RtwO+RtwF+w1", "Rtv+v1", "MO", "p1"]
SD_BL = ["R1+gO+T6", "RtwO+RtwF+w1", "Rtv+v1", "MO", "p1"]
SD_WM_FL = ["R1+T6", "RtwF+w1", "Rtv+v1", "p1"]
SD_WM_BL = ["R1+T6", "RtwF+w1", "Rtv+v1", "p1"]


def layout(strapdown: bool = False):
    cfg = os.environ.get("XM_STEP_CFG", "F6B5-t64")
    f, b = cfg.split("-")[0][: cfg.index("B")], cfg.split("-")[0][cfg.index("B") :]
    mk = lambda names: [set().union(*[GROUPS[x] for x in nm.split("+")]) for nm in names]  # noqa: E731
    fl, bl = (mk(SD_FL), mk(SD_BL)) if strapdown else (mk(LAYOUTS[f]), mk(LAYOUTS[b]))
    core = set().union(*[GROUPS[x] for x in LAYOUTS["F1"][0].split("+")])
    for lanes in (fl, bl):  # every core output in exactly one lane
        assert set().union(*lanes) == core and sum(len(x) for x in lanes) == len(core), cfg
    assert len(core) + J * len(JOINT0) == NX + NO + NF
    return cfg, fl, bl


def fwd_lane(t, outs, sel, lang, jsh=False):
    e = Emit(t, lang, jsh)
    st = e.forward(need={outs[n][k].i for n, k in sel})
    return st, [(n, k, f"t{outs[n][k].i}") for n, k in sorted(sel)]


def bwd_lane(t, outs, sel, lang, jsh=False):
    e = Emit(t, lang, jsh)
    rev, grads = e.reverse({n: [(v if (n, k) in sel else 0.0) for k, v in enumerate(vals)] for n, vals in outs.items()}, SEEDS)
    pre = e.forward(need=e.used)
    assert {t.ops[i][1] for i in e.kept if t.ops[i][0] == "in"} <= {"X", "Y", "RR", "C"}  # the backward kernel reads only these primal arrays
    return pre + rev, grads


def canon(st):  # statements with temporaries renamed by first use and every index lowered to its text (for the joint check)
    names = {}
    return [re.sub(r"\b([tbe])(\d+)\b", lambda m: names.setdefault(m.group(0), f"{m.group(1)}_{len(names)}"), s) for s in st]


def gen(lang, strapdown: bool = False):
    t, outs = build(strapdown=strapdown)
    cfg, fl, bl = layout(strapdown=strapdown)
    F = [fwd_lane(t, outs, sel, lang) for sel in fl]
    Bk = [bwd_lane(t, outs, sel, lang) for sel in bl]
    FJ = fwd_lane(t, outs, JOINT0, lang, True)
    BJ = bwd_lane(t, outs, JOINT0, lang, True)
    # the joint program is one program: joint 1 must give the same statements with every index one higher
    j1 = {(n, k + 1) for n, k in JOINT0}
    sh = lambda st: canon([re.sub(r"\[(\d+)\]", lambda m: f"[{int(m.group(1)) - 1} + j]", s) for s in st])  # noqa: E731
    assert sh(fwd_lane(t, outs, j1, lang)[0]) == canon(FJ[0]) and sh(bwd_lane(t, outs, j1, lang)[0]) == canon(BJ[0]), "joint lanes differ"
    core_in = sorted({k for _, g in Bk for k in g})
    assert sorted(core_in + [(a, k + j) for a, k in BJ[1] for j in range(J)]) == sorted([("X", k) for k in range(NX)] + [("Y", k) for k in range(NY)] + [("A", k) for k in range(J)])
    return cfg, F, Bk, FJ, BJ, core_in, len(t.ops)


def gen_wm(lang, strapdown: bool = False):
    """Lightweight world-model step (X1 + FT only: zero O, RR, NZ, DQ0, A, GA)."""
    t, outs = build(strapdown=strapdown)
    mk = lambda names: [set().union(*[GROUPS[x] for x in nm.split("+")]) for nm in names]  # noqa: E731
    wfl, wbl = mk(SD_WM_FL if strapdown else WM_FL), mk(SD_WM_BL if strapdown else WM_BL)
    WF = [fwd_lane(t, outs, sel, lang) for sel in wfl]
    WB = [bwd_lane(t, outs, sel, lang) for sel in wbl]
    WFJ = fwd_lane(t, outs, WM_JOINT0, lang, True)
    WBJ = bwd_lane(t, outs, WM_JOINT0, lang, True)
    core_in = sorted({k for _, g in WB for k in g})
    assert sorted(core_in + [(a, k + j) for a, k in WBJ[1] for j in range(J)]) == sorted([("X", k) for k in range(NX)] + [("Y", k) for k in range(NY)])
    return WF, WB, WFJ, WBJ, core_in


def _emit_pair(L, suffix, macro, F, Bk, FJ, BJ, core_in, WF, WB, WFJ, WBJ, wm_core_in, ygrid, TB):
    LF, LB = len(F), len(Bk)
    ptr = lambda names, const=True: ", ".join(("const " if const else "") + f"float* __restrict__ {x}" for x in names)  # noqa: E731
    pin = lambda arrs: [f"  const float* p{nm} = {nm} + (size_t)row * {w};" for nm, w in arrs] + ["  const float* pC = C;"]  # noqa: E731
    pout = lambda arrs: [f"  float* q{nm} = {nm} + (size_t)row * {w};" for nm, w in arrs]  # noqa: E731
    ind = lambda lines: ["  " + x for x in lines]  # noqa: E731
    # ---- forward
    fin, fout = (("X", NX), ("Y", NY), ("A", J), ("RR", 9), ("NZ", NO), ("DQ0", J)), (("X1", NX), ("O", NO), ("FT", NF))
    L.append(f'extern "C" __global__ void xm_step{suffix}_fwd({ptr(["X", "Y", "A", "RR", "NZ", "DQ0", "C"])}, {ptr(["X1", "O", "FT"], False)}, int B) {{')
    if ygrid:
        L.append(f"  if (blockIdx.y >= {LF}) {{\n    const int row = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y - {LF};\n    if (row >= B) return;")
    else:
        L.append(f"  const int NCB = (B + blockDim.x - 1) / blockDim.x;\n  if (blockIdx.x >= {LF} * NCB) {{")
        L.append(f"    const int row = (blockIdx.x - {LF} * NCB) * (blockDim.x >> 5) + (threadIdx.x >> 5), j = threadIdx.x & 31;\n    if (row >= B || j >= {J}) return;")
    L += ind(pin(fin) + pout(fout)) + ["    " + s for s in FJ[0]] + [f"    q{nm}[{k} + j] = {v};" for nm, k, v in FJ[1]] + ["    return;\n  }"]
    L.append("  const int lane = blockIdx.y, row = blockIdx.x * blockDim.x + threadIdx.x;" if ygrid else "  const int lane = blockIdx.x / NCB, row = (blockIdx.x % NCB) * blockDim.x + threadIdx.x;")
    L += ["  if (row >= B) return;"] + pin(fin) + pout(fout) + ["  switch (lane) {"]
    for i, (st, stores) in enumerate(F):
        L += [f"  case {i}: {{"] + ["    " + s for s in st] + [f"    q{nm}[{k}] = {v};" for nm, k, v in stores] + ["  } break;"]
    L += ["  }", "}"]
    # ---- backward: core blocks = 32 rows, one warp per lane, the lanes' partial sums go through shared memory
    slots = {(l, key): i for i, (l, key) in enumerate((l, key) for l, (_, g) in enumerate(Bk) for key in sorted(g))}
    L.append(f'extern "C" __global__ void xm_step{suffix}_bwd({ptr(["X", "Y", "RR", "C", "GX1", "GO", "GFT"])}, {ptr(["GX", "GY", "GA"], False)}, int B) {{')
    bin_, bout = (("X", NX), ("Y", NY), ("RR", 9), ("GX1", NX), ("GO", NO), ("GFT", NF)), (("GX", NX), ("GY", NY), ("GA", J))
    if ygrid:
        L.append("  if (blockIdx.y > 0) {\n    const int row = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y - 1;\n    if (row >= B) return;")
    else:
        L.append("  const int NC = (B + 31) / 32;\n  if (blockIdx.x >= NC) {")
        L.append(f"    const int row = (blockIdx.x - NC) * (blockDim.x >> 5) + (threadIdx.x >> 5), j = threadIdx.x & 31;\n    if (row >= B || j >= {J}) return;")
    L += ind(pin(bin_) + pout(bout)) + ["    " + s for s in BJ[0]]
    L += [f"    q{GOUT[a]}[{k} + j] = {v};" for (a, k), v in sorted(BJ[1].items())] + ["    return;\n  }"]
    if LB > 1:
        L.append(f"  __shared__ float sh[{len(slots)} * 32];")
    L.append("  const int lane = threadIdx.x >> 5, slot = threadIdx.x & 31;\n  const int row = blockIdx.x * 32 + slot;\n  const bool ok = row < B;")
    L += pin(bin_) + pout(bout)
    L.append("  if (ok) switch (lane) {")
    for l, (st, g) in enumerate(Bk):
        L += [f"  case {l}: {{"] + ["    " + s for s in st]
        L += [(f"    sh[{slots[(l, key)]} * 32 + slot] = {g[key]};" if LB > 1 else f"    q{GOUT[key[0]]}[{key[1]}] = {g[key]};") for key in sorted(g)] + ["  } break;"]
    L.append("  }")
    if LB > 1:
        L.append("  __syncthreads();\n  if (!ok) return;\n  switch (lane) {")
        for l in range(LB):
            L.append(f"  case {l}: {{")
            for i, key in enumerate(core_in):
                if i % LB == l:
                    terms = [f"sh[{slots[(m, key)]} * 32 + slot]" for m in range(LB) if (m, key) in slots]
                    e = terms[0]
                    for x in terms[1:]:
                        e = f"({e} + {x})"
                    L.append(f"    q{GOUT[key[0]]}[{key[1]}] = {e};")
            L.append("  } break;")
        L.append("  }")
    L.append("}")
    # ---- lightweight WM-only kernels (X1 + FT only: zero O, RR, NZ, DQ0, A, GA)
    WLF, WLB = len(WF), len(WB)
    wfin, wfout = (("X", NX), ("Y", NY)), (("X1", NX), ("FT", NF))
    L.append(f'extern "C" __global__ void xm_step_wm{suffix}_fwd({ptr(["X", "Y", "C"])}, {ptr(["X1", "FT"], False)}, int B) {{')
    L.append(f"  const int NCB = (B + blockDim.x - 1) / blockDim.x;\n  if (blockIdx.x >= {WLF} * NCB) {{")
    L.append(f"    const int row = (blockIdx.x - {WLF} * NCB) * (blockDim.x >> 5) + (threadIdx.x >> 5), j = threadIdx.x & 31;\n    if (row >= B || j >= {J}) return;")
    L += ind(pin(wfin) + pout(wfout)) + ["    " + s for s in WFJ[0]] + [f"    q{nm}[{k} + j] = {v};" for nm, k, v in WFJ[1]] + ["    return;\n  }"]
    L.append("  const int lane = blockIdx.x / NCB, row = (blockIdx.x % NCB) * blockDim.x + threadIdx.x;")
    L += ["  if (row >= B) return;"] + pin(wfin) + pout(wfout) + ["  switch (lane) {"]
    for i, (st, stores) in enumerate(WF):
        L += [f"  case {i}: {{"] + ["    " + s for s in st] + [f"    q{nm}[{k}] = {v};" for nm, k, v in stores] + ["  } break;"]
    L += ["  }", "}"]
    wslots = {(l, key): i for i, (l, key) in enumerate((l, key) for l, (_, g) in enumerate(WB) for key in sorted(g))}
    wbin, wbout = (("X", NX), ("Y", NY), ("GX1", NX), ("GFT", NF)), (("GX", NX), ("GY", NY))
    L.append(f'extern "C" __global__ void xm_step_wm{suffix}_bwd({ptr(["X", "Y", "C", "GX1", "GFT"])}, {ptr(["GX", "GY"], False)}, int B) {{')
    L.append("  const int NC = (B + 31) / 32;\n  if (blockIdx.x >= NC) {")
    L.append(f"    const int row = (blockIdx.x - NC) * (blockDim.x >> 5) + (threadIdx.x >> 5), j = threadIdx.x & 31;\n    if (row >= B || j >= {J}) return;")
    L += ind(pin(wbin) + pout(wbout)) + ["    " + s for s in WBJ[0]]
    L += [f"    q{GOUT[a]}[{k} + j] = {v};" for (a, k), v in sorted(WBJ[1].items())] + ["    return;\n  }"]
    L.append(f"  __shared__ float sh[{len(wslots)} * 32];")
    L.append("  const int lane = threadIdx.x >> 5, slot = threadIdx.x & 31;\n  const int row = blockIdx.x * 32 + slot;\n  const bool ok = row < B;")
    L += pin(wbin) + pout(wbout)
    L.append("  if (ok) switch (lane) {")
    for l, (st, g) in enumerate(WB):
        L += [f"  case {l}: {{"] + ["    " + s for s in st]
        L += [f"    sh[{wslots[(l, key)]} * 32 + slot] = {g[key]};" for key in sorted(g)] + ["  } break;"]
    L.append("  }")
    L.append("  __syncthreads();\n  if (!ok) return;\n  switch (lane) {")
    for l in range(WLB):
        L.append(f"  case {l}: {{")
        for i, key in enumerate(wm_core_in):
            if i % WLB == l:
                terms = [f"sh[{wslots[(m, key)]} * 32 + slot]" for m in range(WLB) if (m, key) in wslots]
                e = terms[0]
                for x in terms[1:]:
                    e = f"({e} + {x})"
                L.append(f"    q{GOUT[key[0]]}[{key[1]}] = {e};")
        L.append("  } break;")
    L.append("  }")
    L.append("}")
    if ygrid:
        gf, gb = f"((B) + {TB - 1}) / {TB}, {LF + J}", f"((B) + 31) / 32, {1 + J}"
    else:
        gf, gb = f"{LF} * (((B) + {TB - 1}) / {TB}) + ((B) * 32 + {TB - 1}) / {TB}, 1", f"((B) + 31) / 32 + ((B) + {LB - 1}) / {LB}, 1"
    wgf = f"{WLF} * (((B) + {TB - 1}) / {TB}) + ((B) * 32 + {TB - 1}) / {TB}, 1"
    wgb = f"((B) + 31) / 32 + ((B) + {WLB - 1}) / {WLB}, 1"
    consts = (f"#define KSTEP{macro}_FWD_GRID(B) {gf}\n#define KSTEP{macro}_BWD_GRID(B) {gb}\nstatic const int KSTEP{macro}_FWD_TB = {TB}, KSTEP{macro}_BWD_TB = {32 * LB};\n"
              f"#define KSTEP{macro}_WM_FWD_GRID(B) {wgf}\n#define KSTEP{macro}_WM_BWD_GRID(B) {wgb}\nstatic const int KSTEP{macro}_WM_FWD_TB = {TB}, KSTEP{macro}_WM_BWD_TB = {32 * WLB};\n")
    return consts, len(slots)


def c_text():
    cfg, F, Bk, FJ, BJ, core_in, n = gen("c", strapdown=False)
    WF, WB, WFJ, WBJ, wm_core_in = gen_wm("c", strapdown=False)
    _, SF, SBk, SFJ, SBJ, sc_in, sn = gen("c", strapdown=True)
    WSF, WSB, WSFJ, WSBJ, wsc_in = gen_wm("c", strapdown=True)
    opts = cfg.split("-")[1:]
    ygrid = "y" in opts
    TB = ([int(o[1:]) for o in opts if o[0] == "t"] + [128])[0]
    L = ["// GENERATED by tools/gen_step_kernel.py (do not edit): step kernels (standard + strapdown), layout %s, nodes %d/%d." % (cfg, n, sn)]
    consts_std, slots_std = _emit_pair(L, "", "", F, Bk, FJ, BJ, core_in, WF, WB, WFJ, WBJ, wm_core_in, ygrid, TB)
    consts_sd, slots_sd = _emit_pair(L, "_sd", "_SD", SF, SBk, SFJ, SBJ, sc_in, WSF, WSB, WSFJ, WSBJ, wsc_in, ygrid, TB)
    stats = dict(cfg=cfg, nodes=(n, sn), fwd=[len(st) for st, _ in F], bwd=[len(st) for st, _ in Bk],
                 sd_fwd=[len(st) for st, _ in SF], sd_bwd=[len(st) for st, _ in SBk],
                 wm_fwd=[len(st) for st, _ in WF], wm_bwd=[len(st) for st, _ in WB],
                 sd_wm_fwd=[len(st) for st, _ in WSF], sd_wm_bwd=[len(st) for st, _ in WSB],
                 slots=(slots_std, slots_sd))
    return "\n".join(L) + "\n", consts_std + consts_sd, stats


def py_funcs(strapdown: bool = False):
    cfg, F, Bk, FJ, BJ, core_in, _ = gen("py", strapdown=strapdown)
    body = lambda st: "".join("    " + s + "\n" for s in st)  # noqa: E731
    src = ""
    for i, (st, stores) in enumerate(F + [FJ]):
        src += f"def f{i}(X, Y, A, RR, NZ, DQ0, C, X1, O, FT, j=0):\n" + body(st) + "".join(f"    {nm}[{k} + j] = {v}\n" for nm, k, v in stores)
    for i, (st, g) in enumerate(Bk + [BJ]):
        src += f"def b{i}(X, Y, RR, C, GX1, GO, GFT, G, j=0):\n" + body(st) + "".join(f"    G[('{a}', {k} + j)] = G.get(('{a}', {k} + j), 0.0) + {v}\n" for (a, k), v in sorted(g.items()))
    ns = {"math": math}
    exec(src, ns)  # noqa: S102  (our own generated statements)

    def fwd(*a):
        X1, O, FT = [None] * NX, [None] * NO, [None] * NF
        for i in range(len(F)):
            ns[f"f{i}"](*a, X1, O, FT)
        for j in range(J):
            ns[f"f{len(F)}"](*a, X1, O, FT, j)
        assert None not in X1 + O + FT
        return X1, O, FT

    def bwd(*a):
        G = {}
        for i in range(len(Bk)):
            ns[f"b{i}"](*a, G)
        for j in range(J):
            ns[f"b{len(Bk)}"](*a, G, j)
        return [G[("X", k)] for k in range(NX)], [G[("Y", k)] for k in range(NY)], [G[("A", k)] for k in range(J)]

    return fwd, bwd


def check():
    rnd = random.Random(1)
    g = lambda n, s=1.0: [rnd.gauss(0, s) for _ in range(n)]  # noqa: E731

    def rot():
        q = g(4)
        nq = math.sqrt(sum(x * x for x in q))
        w, x, y, z = (c / nq for c in q)
        return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]  # fmt: skip

    ok = True
    for sd in (False, True):
        tag = "strapdown" if sd else "std"
        fwd, bwd = py_funcs(strapdown=sd)
        ref = lambda *a, _sd=sd: step_math(*a, math.sqrt, math.sin, math.cos, lambda x, c: x < c, lambda c, x, y: x if c else y, strapdown=_sd)  # noqa: E731
        worst_f = worst_g = 0.0
        for case in range(6):
            X = g(3) + rot() + g(3) + g(3, 2.0) + g(J, 0.5) + g(J, 3.0)
            Y = g(NY, 0.0 if case == 5 else 1.0)  # case 5: a zero increment and zero velocities (the small-angle branch)
            if case == 5:
                X[15:18] = [0.0, 0.0, 0.0]
            A, RR, NZ, DQ0 = g(J), rot(), g(NO, 0.1), g(J, 0.05)
            C = [abs(x) * 0.05 + 0.01 for x in g(NY)] + ([0.0] * NY if case == 5 else g(NY, 0.01)) + g(J, 0.3) + g(NO) + [abs(x) + 0.5 for x in g(NO)] + g(NF) + [abs(x) + 0.5 for x in g(NF)]
            o1, o2 = fwd(X, Y, A, RR, NZ, DQ0, C), ref(X, Y, A, RR, NZ, DQ0, C)
            for a_, b_ in zip(o1, o2):
                worst_f = max(worst_f, max(abs(x - y) for x, y in zip(a_, b_)))
            G = (g(NX), g(NO), g(NF))
            gx, gy, ga = bwd(X, Y, RR, C, *G)
            loss = lambda X_, Y_, A_: sum(sum(c * v for c, v in zip(G[i], o)) for i, o in enumerate(ref(X_, Y_, A_, RR, NZ, DQ0, C)))  # noqa: E731
            for which, base, grad in ((0, X, gx), (1, Y, gy), (2, A, ga)):
                for k in range(len(base)):
                    h = 1e-6
                    args = [list(X), list(Y), list(A)]
                    args[which][k] += h
                    lp = loss(*args)
                    args[which][k] -= 2 * h
                    fd = (lp - loss(*args)) / (2 * h)
                    worst_g = max(worst_g, abs(fd - grad[k]) / (1.0 + abs(fd)))
            print(f"[{tag}] case {case}: forward max abs diff {worst_f:.3e}, gradient max rel diff against finite differences {worst_g:.3e}")
        ok = ok and worst_f < 1e-12 and worst_g < 1e-5
        # Verify lightweight WM-only step (X1 + FT only)
        WF, WB, WFJ, WBJ, _ = gen_wm("py", strapdown=sd)
        body = lambda st: "".join("    " + s + "\n" for s in st)
        wsrc = ""
        for i, (st, stores) in enumerate(WF + [WFJ]):
            wsrc += f"def wf{i}(X, Y, C, X1, FT, j=0):\n" + body(st) + "".join(f"    {nm}[{k} + j] = {v}\n" for nm, k, v in stores)
        for i, (st, gd) in enumerate(WB + [WBJ]):
            wsrc += f"def wb{i}(X, Y, C, GX1, GFT, G, j=0):\n" + body(st) + "".join(f"    G[('{a}', {k} + j)] = G.get(('{a}', {k} + j), 0.0) + {v}\n" for (a, k), v in sorted(gd.items()))
        wns = {"math": math}
        exec(wsrc, wns)
        worst_wf = worst_wg = 0.0
        for case in range(3):
            X = g(3) + rot() + g(3) + g(3, 2.0) + g(J, 0.5) + g(J, 3.0)
            Y = g(NY, 1.0)
            C = [abs(x) * 0.05 + 0.01 for x in g(NY)] + g(NY, 0.01) + g(J, 0.3) + g(NO) + [abs(x) + 0.5 for x in g(NO)] + g(NF) + [abs(x) + 0.5 for x in g(NF)]
            X1w, FTw = [None] * NX, [None] * NF
            for i in range(len(WF)):
                wns[f"wf{i}"](X, Y, C, X1w, FTw)
            for j in range(J):
                wns[f"wf{len(WF)}"](X, Y, C, X1w, FTw, j)
            rX1, _, rFT = ref(X, Y, [0.0] * J, rot(), [0.0] * NO, [0.0] * J, C)
            worst_wf = max(worst_wf, max(abs(a - b) for a, b in zip(X1w, rX1)), max(abs(a - b) for a, b in zip(FTw, rFT)))
            GX1, GFT = g(NX), g(NF)
            Gw = {}
            for i in range(len(WB)):
                wns[f"wb{i}"](X, Y, C, GX1, GFT, Gw)
            for j in range(J):
                wns[f"wb{len(WB)}"](X, Y, C, GX1, GFT, Gw, j)
            gxw, gyw = [Gw[("X", k)] for k in range(NX)], [Gw[("Y", k)] for k in range(NY)]
            wloss = lambda X_, Y_: (lambda o: sum(c * v for c, v in zip(GX1, o[0])) + sum(c * v for c, v in zip(GFT, o[2])))(ref(X_, Y_, [0.0] * J, rot(), [0.0] * NO, [0.0] * J, C))
            for which, base, grad in ((0, X, gxw), (1, Y, gyw)):
                for k in range(len(base)):
                    h = 1e-6
                    args = [list(X), list(Y)]
                    args[which][k] += h
                    lp = wloss(*args)
                    args[which][k] -= 2 * h
                    fd = (lp - wloss(*args)) / (2 * h)
                    worst_wg = max(worst_wg, abs(fd - grad[k]) / (1.0 + abs(fd)))
        print(f"[{tag}] wm_step: forward max abs diff {worst_wf:.3e}, gradient max rel diff {worst_wg:.3e}")
        ok = ok and worst_wf < 1e-12 and worst_wg < 1e-5
    print("GEN_CHECK", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text, consts, stats = c_text()
    path = os.path.join(root, "native", "xmk_step.inc")
    with open(path, "w") as f:
        f.write('static const char* KSRC_STEP = R"KS(\n' + text + ')KS";\n' + consts)
    print(f"wrote {path}: {stats}, {len(text)} bytes")
    if "--check" in sys.argv and not check():
        sys.exit(1)
