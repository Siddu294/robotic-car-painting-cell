"""Painting trajectories: serpentine (boustrophedon) rasters over each car panel.

A *block* is one panel (or part of a long panel) that is painted from one base station. Each
waypoint carries the surface point, the surface normal and the row direction; the gun is later
placed at  point + normal*STANDOFF  pointing along -normal.
"""
import math
import numpy as np

from . import scene as S

DX = 0.05          # waypoint spacing along a row (m)
PITCH = 0.09       # row pitch; spray fan ~0.11 m wide -> ~20 % overlap
MARGIN = 0.05      # = half the paint patch: patches end flush with the panel edge
EDGE_W = 0.1217    # horizontal width of a 10 cm strip along the slanted cabin edge (0.10 / cos(34.7 deg))


def _lin(a, b, step):
    n = max(2, int(round(abs(b - a) / step)) + 1)
    return np.linspace(a, b, n)


def _serpentine(name, rows, row_pts, origin_fn, normal, row_dir, paint_fn=None):
    """rows: values of the cross-row coordinate; row_pts(r) -> values along the row."""
    wps = []
    for i, r in enumerate(rows):
        us = row_pts(r)
        if i % 2:
            us = us[::-1]
        for j, u in enumerate(us):
            p = np.array(origin_fn(u, r), float)
            ok = True if paint_fn is None else paint_fn(p)
            wps.append(dict(p=p, n=np.array(normal, float), t=np.array(row_dir, float),
                            paint=ok, new_row=(j == 0), row=i))
    return dict(name=name, wps=wps)


def _arch(p):
    """False inside the wheel circle (the wheel is drawn proud of the body, so it is not painted)."""
    return float(np.hypot(abs(p[0]) - S.WHEEL_X, p[2] - S.WHEEL_R)) > S.WHEEL_R + 0.005


def _glass(p):
    """False where the whole 10 cm patch would lie on the side window (glass is drawn in front of the paint, so
    patches may slightly overlap the glass edge - that is hidden - but no spray is wasted on the open glass)."""
    return not (abs(p[0]) < 0.62 - 0.05 and 1.07 + 0.05 < p[2] < 1.47 - 0.05)


def cabin_half_len(z):
    return S.CABIN_X_BOT - (z - S.BODY_Z1) / (S.CAR_H - S.BODY_Z1) * (S.CABIN_X_BOT - S.CABIN_X_TOP)


def build_blocks():
    B = {}
    yh = S.CAR_W / 2          # 0.95
    ch = S.CABIN_HALF_W       # 0.85
    zb = S.BODY_Z1
    zr = S.CAR_H
    for side, sg in (("L", 1), ("R", -1)):
        y_in = (0.02 + 0.0, 0.79)       # roof half
        # --- roof (horizontal, normal +z)
        ys = sg * np.array(_lin(0.03, S.CABIN_HALF_W - 0.05, PITCH))
        B[f"roof_{side}"] = _serpentine(
            f"roof_{side}", ys, lambda r: _lin(-(S.CABIN_X_TOP - 0.05), S.CABIN_X_TOP - 0.05, DX),
            lambda u, r: (u, r, zr), (0, 0, 1), (1, 0, 0))
        # --- hood and trunk (horizontal, normal +z at beltline height)
        ys = sg * np.array(_lin(0.03, yh - 0.05, PITCH))
        B[f"hood_{side}"] = _serpentine(
            f"hood_{side}", ys, lambda r: _lin(S.CABIN_X_BOT + 0.02, S.CAR_L / 2 - 0.05, DX),
            lambda u, r: (u, r, zb), (0, 0, 1), (1, 0, 0))
        B[f"trunk_{side}"] = _serpentine(
            f"trunk_{side}", ys, lambda r: _lin(-(S.CAR_L / 2 - 0.05), -(S.CABIN_X_BOT + 0.02), DX),
            lambda u, r: (u, r, zb), (0, 0, 1), (1, 0, 0))
        # --- cabin side (vertical, normal +-y)
        zs = _lin(1.00, zr - 0.05, PITCH)
        B[f"cabin_{side}"] = _serpentine(
            f"cabin_{side}", zs,
            lambda z: _lin(-(cabin_half_len(z - 0.05) - EDGE_W - 0.03), cabin_half_len(z - 0.05) - EDGE_W - 0.03, DX),
            lambda u, z: (u, sg * ch, z), (0, sg, 0), (1, 0, 0), paint_fn=_glass)
        # slanted A/C-pillar edges: a strip of tiles rotated to the edge direction, outer side flush with the edge
        wp_edge = []
        for sx in (1, -1):
            e = np.array([-sx * (S.CABIN_X_BOT - S.CABIN_X_TOP), 0.0, S.CAR_H - S.BODY_Z1]); Le = float(np.linalg.norm(e)); e /= Le
            inward = np.array([-sx * e[2], 0.0, -sx * abs(e[0]) * 0 - abs(e[0])])      # perpendicular, pointing into the panel
            inward = np.array([-sx * abs(e[2]), 0.0, -abs(e[0])]); inward /= np.linalg.norm(inward)
            A0 = np.array([sx * S.CABIN_X_BOT, sg * ch, S.BODY_Z1])
            hz = 0.05 * (abs(e[0]) + abs(e[2]))
            s_max = (S.CAR_H - hz - (A0 + 0.05 * inward)[2]) / e[2]
            for j, sv in enumerate(np.append(np.arange(0.0, s_max, DX), s_max)):
                pt = A0 + e * sv + 0.05 * inward
                wp_edge.append(dict(p=pt.copy(), n=np.array([0, sg, 0.0]), t=e.copy(), paint=True, new_row=(j == 0), row=900 + (0 if sx > 0 else 1)))
        for sx in (1, -1):      # tile in the roof-line corner of each pillar (inside the slanted edge, flush with the roof)
            wp_edge.append(dict(p=np.array([sx * (S.CABIN_X_TOP - 0.05), sg * ch, S.CAR_H - 0.05]), n=np.array([0, sg, 0.0]),
                                t=np.array([1.0, 0, 0]), paint=True, new_row=True, row=902 + (0 if sx > 0 else 1)))
        B[f"cabin_{side}"]["wps"] += wp_edge
        # --- body flank in three blocks along x (vertical, normal +-y), wheel arches skipped
        zs = _lin(0.30, zb - 0.05, PITCH)
        edges = [-(S.CAR_L / 2 - 0.05), -0.78, 0.78, S.CAR_L / 2 - 0.05]
        for k in range(3):
            x0, x1 = edges[k], edges[k + 1]
            B[f"flank_{side}_{k}"] = _serpentine(
                f"flank_{side}_{k}", zs, lambda z, x0=x0, x1=x1: _lin(x0, x1, DX),
                lambda u, z: (u, sg * yh, z), (0, sg, 0), (1, 0, 0), paint_fn=_arch)
            for xw in (-S.WHEEL_X, S.WHEEL_X):
                if not (x0 - 0.05 <= xw <= x1 + 0.05):
                    continue
                rho = S.WHEEL_R + 0.05 - 0.004
                nth = int(math.ceil(math.pi * rho / DX)) + 1
                arc = []
                for j, th in enumerate(np.linspace(math.pi, 0.0, nth)):
                    pt = np.array([xw + rho * math.cos(th), sg * yh, S.WHEEL_R + rho * math.sin(th)])
                    if pt[2] < 0.30 or pt[2] > zb - 0.05 or not (x0 <= pt[0] <= x1):
                        continue
                    tan = np.array([-math.sin(th), 0.0, math.cos(th)])
                    arc.append(dict(p=pt, n=np.array([0, sg, 0.0]), t=tan, paint=True, new_row=(len(arc) == 0), row=800 + (0 if xw < 0 else 1)))
                B[f"flank_{side}_{k}"]["wps"] += arc
        # --- sloped windshield / rear-window faces (glass opening masked), painted from the side stations
        for nm, sx, sgn in (("windshield", 1, 1), ("rearwin", -1, -1)):
            A = np.array([sx * S.CABIN_X_BOT, 0.0, zb]); Bp = np.array([sx * S.CABIN_X_TOP, 0.0, zr])
            L = float(np.linalg.norm(Bp - A)); u = (Bp - A) / L
            nrm = np.array([sx * u[2], 0.0, -sx * u[0] * sx * sx]) if False else np.array([sx * abs(u[2]), 0.0, abs(u[0])])
            nrm = nrm / np.linalg.norm(nrm)
            ss = _lin(0.04, L - 0.04, PITCH)
            def glass_ok(pt, A=A, u=u, L=L):
                s_ = float(np.dot(pt - A, u))
                return not (abs(pt[1]) < 0.70 - 0.05 and 0.065 + 0.05 < s_ < 0.725 - 0.05)
            ys_ = _lin(0.03, ch - 0.05, DX)
            B[f"{nm}_{side}"] = _serpentine(
                f"{nm}_{side}", ss, lambda s_, ys_=ys_, sg=sg: sg * (ys_ if True else ys_),
                lambda v, s_, A=A, u=u: tuple(A + u * s_ + np.array([0, v, 0])), tuple(nrm), (0, 1, 0), paint_fn=glass_ok)
    # --- front / rear faces (vertical, normal +-x)
    zs = _lin(0.30, zb - 0.05, PITCH)
    yf = yh - 0.05
    B["front"] = _serpentine("front", zs, lambda z: _lin(-yf, yf, DX),
                             lambda u, z: (S.CAR_L / 2, u, z), (1, 0, 0), (0, 1, 0))
    B["rear"] = _serpentine("rear", zs, lambda z: _lin(-yf, yf, DX),
                            lambda u, z: (-S.CAR_L / 2, u, z), (-1, 0, 0), (0, 1, 0))
    return B


# painting order: down the left side front->rear, rear face, up the right side rear->front, front face
ORDER = ["hood_L", "windshield_L", "flank_L_2", "roof_L", "cabin_L", "flank_L_1", "rearwin_L", "trunk_L", "flank_L_0",
         "rear",
         "trunk_R", "rearwin_R", "flank_R_0", "roof_R", "cabin_R", "flank_R_1", "windshield_R", "hood_R", "flank_R_2",
         "front"]


# ------------------------------------------------------------------ base stations around the car
# Stations are poses of the mobile base (x, y, yaw) from which a block is painted. They sit on three
# "lanes" at different distances from the car on every side; the base always faces the car.
# Travel between stations uses the outer ring (RING_X, RING_Y) so the base never cuts across the car.
RING_X, RING_Y = 4.0, 1.75       # floor rail ring the robot carriage runs on (rotary tables at the corners)
LANES_Y = (1.75,)
LANES_X = (4.0,)
SIDE_YAW = {"L": -np.pi / 2, "R": np.pi / 2, "F": np.pi, "B": 0.0}


def ring_stations(step=0.4):
    st = []
    xs = np.arange(-3.6, 3.6 + 1e-6, step)
    ys = np.arange(-1.2, 1.2 + 1e-6, step)
    for d in LANES_Y:
        for x in xs:
            st.append(dict(x=float(x), y=d, yaw=SIDE_YAW["L"], side="L", lane=d))
            st.append(dict(x=float(x), y=-d, yaw=SIDE_YAW["R"], side="R", lane=d))
    for d in LANES_X:
        for y in ys:
            st.append(dict(x=d, y=float(y), yaw=SIDE_YAW["F"], side="F", lane=d))
            st.append(dict(x=-d, y=float(y), yaw=SIDE_YAW["B"], side="B", lane=d))
    return st


def ring_out(st):
    """Projection of a station onto the outer travel ring (along its inward normal)."""
    if st["side"] == "L":
        return (st["x"], RING_Y)
    if st["side"] == "R":
        return (st["x"], -RING_Y)
    if st["side"] == "F":
        return (RING_X, st["y"])
    return (-RING_X, st["y"])


def _seg_side(s):
    a, b = RING_X, RING_Y
    s = s % RING_PERIM
    if s < 2 * a: return "R"
    s -= 2 * a
    if s < 2 * b: return "F"
    s -= 2 * b
    if s < 2 * a: return "L"
    return "B"


def ring_param(x, y):
    a, b = RING_X, RING_Y
    d = [(abs(y + b), 0), (abs(x - a), 1), (abs(y - b), 2), (abs(x + a), 3)]
    side = min(d)[1]
    if side == 0: return float(np.clip(x, -a, a) + a)
    if side == 1: return 2 * a + float(np.clip(y, -b, b) + b)
    if side == 2: return 2 * a + 2 * b + float(a - np.clip(x, -a, a))
    return 4 * a + 2 * b + float(b - np.clip(y, -b, b))


def ring_point(s):
    a, b = RING_X, RING_Y
    s = s % RING_PERIM
    if s < 2 * a: return (-a + s, -b)
    s -= 2 * a
    if s < 2 * b: return (a, -b + s)
    s -= 2 * b
    if s < 2 * a: return (a - s, b)
    s -= 2 * a
    return (-a, b - s)


RING_PERIM = 4 * RING_X + 4 * RING_Y


def ring_route(pa, sa, pb, sb):
    """Waypoints (x, y, side) from ring point pa to ring point pb, the short way round.
    At every corner two points are emitted (before/after) so the base turns on the spot."""
    a, b = RING_X, RING_Y
    P = RING_PERIM
    s0, s1 = ring_param(*pa), ring_param(*pb)
    fwd = (s1 - s0) % P
    corners = [2 * a, 2 * a + 2 * b, 4 * a + 2 * b, 0.0]
    out = [(pa[0], pa[1], sa)]
    if fwd <= P / 2:
        for c in sorted(corners, key=lambda c: (c - s0) % P):
            if 1e-9 < (c - s0) % P < fwd - 1e-9:
                cp = ring_point(c)
                out += [(cp[0], cp[1], _seg_side(c - 1e-6)), (cp[0], cp[1], _seg_side(c + 1e-6))]
    else:
        back = P - fwd
        for c in sorted(corners, key=lambda c: (s0 - c) % P):
            if 1e-9 < (s0 - c) % P < back - 1e-9:
                cp = ring_point(c)
                out += [(cp[0], cp[1], _seg_side(c + 1e-6)), (cp[0], cp[1], _seg_side(c - 1e-6))]
    out.append((pb[0], pb[1], sb))
    return out
