"""Time-parameterise the painting passes with an industrial-style speed profile.

The planner produces one joint configuration per spray waypoint (5 cm apart). Played back one per frame this gives a
constant 1 m/s with instant reversals at the ends of every raster row, which looks like vibration. Here every
painting run is re-timed: the nozzle accelerates/decelerates with a limited acceleration, slows down into the
turn-arounds at row ends and speeds up again on the straights. Joint configurations are interpolated linearly
between neighbouring waypoints (5 cm apart, collision-checked by verify.py afterwards).
"""
import numpy as np
import mujoco

V_MAX = 1.4        # nozzle speed on straights (m/s)
A_MAX = 5.0        # nozzle acceleration limit (m/s^2)


def _nozzle_positions(cell, Q):
    pts = np.zeros((len(Q), 3))
    for i, q in enumerate(Q):
        cell.set_full(q)
        mujoco.mj_kinematics(cell.m, cell.d)
        pts[i] = cell.d.site_xpos[cell.site]
    return pts


def retime(P, fps=20, v_max=V_MAX, a_max=A_MAX):
    Q = np.array(P.Q); spray = np.array(P.spray); dot = np.array(P.dot); blk = np.array(P.blk); mode = np.array(P.mode)
    n = len(Q)
    oQ, oS, oD, oB, oM = [], [], [], [], []
    i = 0
    while i < n:
        if mode[i] != 0:
            oQ.append(Q[i]); oS.append(spray[i]); oD.append(dot[i]); oB.append(blk[i]); oM.append(mode[i]); i += 1
            continue
        j = i
        while j < n and mode[j] == 0:
            j += 1
        run = np.arange(i, j)
        if len(run) < 3:
            for k in run:
                oQ.append(Q[k]); oS.append(spray[k]); oD.append(dot[k]); oB.append(blk[k]); oM.append(0)
            i = j
            continue
        X = _nozzle_positions(P.cell, Q[run])
        dq = np.abs(np.diff(Q[run][:, 3:], axis=0)).max(axis=1)
        d = np.maximum(np.linalg.norm(np.diff(X, axis=0), axis=1), 0.25 * dq)
        d = np.maximum(d, 1e-4)
        m = len(run)
        v = np.full(m, v_max)
        for k in range(1, m - 1):
            a, b = X[k] - X[k - 1], X[k + 1] - X[k]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 1e-3 and nb > 1e-3:
                c = float(np.dot(a, b) / (na * nb))
                v[k] = v_max * max(0.18, (1 + c) / 2)
        v[0] = v[-1] = 0.05
        for k in range(m - 1):
            v[k + 1] = min(v[k + 1], np.sqrt(v[k] ** 2 + 2 * a_max * d[k]))
        for k in range(m - 2, -1, -1):
            v[k] = min(v[k], np.sqrt(v[k + 1] ** 2 + 2 * a_max * d[k]))
        dt = 2 * d / (v[:-1] + v[1:])
        T = np.concatenate([[0.0], np.cumsum(dt)])
        nf = int(np.floor(T[-1] * fps + 1e-9))
        t_out = np.arange(nf + 1) / fps
        if T[-1] - t_out[-1] > 1e-6:
            t_out = np.append(t_out, T[-1])
        Qn = np.column_stack([np.interp(t_out, T, Q[run][:, c]) for c in range(Q.shape[1])])
        # light low-pass on the joint angles (binomial 1-4-6-4-1): rounds the row-end turns, removes IK noise
        if len(Qn) > 8:
            Kn = np.array([1, 4, 6, 4, 1], float) / 16
            Pd = np.pad(Qn[:, 3:], ((2, 2), (0, 0)), mode="edge")
            sm = sum(Kn[t] * Pd[t:t + len(Qn)] for t in range(5))
            sm[0], sm[-1] = Qn[0, 3:], Qn[-1, 3:]
            Qn[:, 3:] = sm
        node = np.clip(np.searchsorted(T, t_out, side="right") - 1, 0, m - 1)
        Sn = spray[run][node]
        Dn = np.full(len(t_out), -1)
        # a frame stores the highest patch index the nozzle has passed by that time (playback reveals all up to it)
        for k in range(m):
            dk = dot[run[k]]
            if dk < 0:
                continue
            f = min(int(np.searchsorted(t_out, T[k] - 1e-9)), len(t_out) - 1)
            Dn[f] = max(Dn[f], dk)
        for r in range(len(t_out)):
            oQ.append(Qn[r]); oS.append(bool(Sn[r])); oD.append(int(Dn[r])); oB.append(blk[run[0]]); oM.append(0)
        i = j
    P.Q, P.spray, P.dot, P.blk, P.mode = list(oQ), [bool(x) for x in oS], [int(x) for x in oD], [int(x) for x in oB], [int(x) for x in oM]
    return len(P.Q)
