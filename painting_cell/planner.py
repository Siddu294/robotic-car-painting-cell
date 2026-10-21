"""Task + motion planner for the painting cell (station-first coverage planner).

1. SCREEN   For every candidate base station find which sample waypoints are reachable (IK) and collision free.
2. COVER    Greedy set cover picks a small set of stations that together reach every waypoint.
3. PAINT    Visit the chosen stations once each (in a loop around the car). At every station paint everything
            assigned to it, panel after panel, with the lift held smooth (it only moves when reach needs it).
4. REPAIR   Any waypoint not painted by the station pass is handled by a per-panel fallback planner.
Between stations: retract -> fold arm -> drive (straight line if clear, otherwise around the booth) -> unfold -> approach.
Output is a dense list of joint-space frames (20 fps) that the renderer replays.
"""
import json
import math
import time

import numpy as np

from . import paths, scene as S
from .kin import Cell, Q_READY, Q_STOW

FPS = 20
BASE_SPEED = 1.3          # m/s while travelling
TURN_SPEED = 1.6          # rad/s
ARM_FRAMES = 22           # fold / unfold duration
RETRACT = 0.35            # extra stand-off used for approach / retract (m)
MODE = {"paint": 0, "retract": 1, "fold": 2, "drive": 3, "unfold": 4, "approach": 5}
LIFT_GAIN, LIFT_ZERO = 0.55, 0.55      # lift schedule: lift = 0.55 * (nozzle height - 0.55), clipped


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def smooth(t):
    return t * t * (3 - 2 * t)


class Planner:
    def __init__(self, log=print):
        self.log = log
        self.blocks = paths.build_blocks()
        n_dots = sum(1 for k in paths.ORDER for w in self.blocks[k]["wps"] if w["paint"])
        self.cell = Cell(0)      # planning model has no paint patches (faster collision queries)
        self.stations = [s for s in paths.ring_stations(0.4)
                         if abs((s["x"] if s["side"] in "LR" else s["y"]) / 0.8 - round((s["x"] if s["side"] in "LR" else s["y"]) / 0.8)) < 0.26
                         and s["lane"] in (1.75, 2.55, 3.2, 4.0)]
        rng = np.random.default_rng(0)
        seeds = [Q_READY.copy()]
        for _ in range(40):
            seeds.append(np.array([rng.uniform(0, S.LIFT_MAX), rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 1.9),
                                   rng.uniform(-2.6, 2.6), rng.uniform(-0.5, 0.5), rng.uniform(-2.1, 2.1), 0.0]))
        self.seeds = seeds
        self.Q, self.spray, self.dot, self.blk, self.mode = [], [], [], [], []
        self.dots_pos, self.dots_R = [], []
        self.events = []
        self.banned = set()
        self.skipped = []
        self.cur_base = None
        self.cur_arm = None
        self._last_w = None
        self._why = ""
        self.stats = dict(ik_calls=0, collisions_rejected=0, station_visits=0, ring_moves=0, arm_via=0,
                          leftover_waypoints=0)

    # ------------------------------------------------------------------ IK helpers
    def _target(self, w, extra=0.0):
        return w["p"] + w["n"] * (S.STANDOFF + extra), -w["n"]

    def _lift_cands(self, z, center, quick=False):
        base = float(np.clip(LIFT_GAIN * (z - LIFT_ZERO), 0, S.LIFT_MAX))
        c0 = base if center is None else float(center)
        offs = [0, 0.2, -0.2] if quick else [0, 0.03, -0.03, 0.08, -0.08, 0.16, -0.16, 0.3, -0.3]
        out = []
        for o in offs:
            v = float(np.clip(c0 + o, 0, S.LIFT_MAX))
            if all(abs(v - u) > 1e-3 for u in out):
                out.append(v)
        return out

    def _ik_seeded(self, base, p, d, seed=None, global_ok=True, quick=False, nseeds=24):
        """IK with base fixed and lift LOCKED (smooth). Warm seed first, then optionally the global seed bank.
        Collision-free solutions only."""
        c = self.cell
        c.set_base(*base)
        center = None if seed is None else seed[0]
        tries = []
        if seed is not None:
            tries.append((seed, seed))
        if global_ok:
            tries += [(s, Q_READY) for s in self.seeds[:nseeds]]
        for lf in self._lift_cands(p[2], center, quick):
            for s0, pref in tries:
                self.stats["ik_calls"] += 1
                q, ok = c.solve_ik(p, d, s0, lift=lf, q_pref=pref)
                if ok:
                    if c.in_collision():
                        self.stats["collisions_rejected"] += 1
                        continue
                    return q
        return None

    def _track(self, base, p, d, q, salt=0, retries=6):
        """Warm-started IK for the next waypoint; on failure retry from slightly perturbed seeds."""
        q2 = self._ik_seeded(base, p, d, seed=q, global_ok=False)
        if q2 is None:
            rng = np.random.default_rng(salt)
            for _ in range(retries):
                s = q + np.concatenate([[0.0], rng.normal(0, 0.2, 6)])
                q2 = self._ik_seeded(base, p, d, seed=s, global_ok=False)
                if q2 is not None:
                    break
        if q2 is not None and np.max(np.abs(q2[1:] - q[1:])) > 0.9:
            self._why = "joint jump"
            return None
        if q2 is None:
            self._why = "ik/collision"
        return q2

    # ------------------------------------------------------------------ trajectory buffer
    def _push(self, base, arm, spray, block, mode, dot=-1):
        self.Q.append(np.concatenate([[base[0], base[1], base[2]], arm]))
        self.spray.append(bool(spray)); self.dot.append(dot); self.blk.append(block); self.mode.append(MODE[mode])

    def _seg_clear(self, base, a0, a1, n=None):
        c = self.cell
        if n is None:
            n = max(20, int(np.max(np.abs(a1 - a0)) / 0.03))
        for k in range(n + 1):
            c.set_full(np.concatenate([[base[0], base[1], base[2]], a0 + (a1 - a0) * (k / n)]))
            if c.in_collision():
                return False
        return True

    def _plan_arm(self, base, a0, a1):
        """Joint-space path a0 -> a1: straight line if collision free, else via one intermediate configuration."""
        if self._seg_clear(base, a0, a1):
            return [a0, a1], "direct"
        rng = np.random.default_rng(7)
        cands = [np.array(Q_STOW), np.array(Q_READY)] + [s.copy() for s in self.seeds]
        for _ in range(150):
            cands.append(np.concatenate([[rng.uniform(0, S.LIFT_MAX)], rng.uniform(self.cell.lo[1:], self.cell.hi[1:])]))
        best = None
        for v in cands:
            L = np.abs(v - a0).sum() + np.abs(v - a1).sum()
            if best is not None and L >= best[0]:
                continue
            if self._seg_clear(base, a0, v) and self._seg_clear(base, v, a1):
                best = (L, v)
        if best is not None:
            return [a0, best[1], a1], "via"
        return [a0, a1], "FAILED"

    def _interp_arm(self, base, a0, a1, block, mode, frames, check=True, strict=False):
        pts, how = self._plan_arm(base, a0, a1) if check else ([a0, a1], "direct")
        ok = how != "FAILED"
        if strict and not ok:
            self.stats["arm_plan_failed"] = self.stats.get("arm_plan_failed", 0) + 1
            return False
        if not ok:
            self.stats["arm_plan_failed"] = self.stats.get("arm_plan_failed", 0) + 1
        if how == "via":
            self.stats["arm_via"] += 1
        for s0, s1 in zip(pts[:-1], pts[1:]):
            for k in range(1, frames + 1):
                self._push(base, s0 + (s1 - s0) * smooth(k / frames), False, block, mode)
        return ok

    def _move_through(self, base, qs, block, legs):
        """Plan every leg first; only if all are collision free emit the frames. legs = [(mode, frames), ...]"""
        plans = [self._plan_arm(base, a, b) for a, b in zip(qs[:-1], qs[1:])]
        if any(h == "FAILED" for _, h in plans):
            self.stats["arm_plan_failed"] = self.stats.get("arm_plan_failed", 0) + 1
            return False
        for (pts, how), (mode, fr) in zip(plans, legs):
            if how == "via":
                self.stats["arm_via"] += 1
            for s0, s1 in zip(pts[:-1], pts[1:]):
                for k in range(1, fr + 1):
                    self._push(base, s0 + (s1 - s0) * smooth(k / fr), False, block, mode)
        return True

    def _hop(self, base, q_prev, q2, w_new, bi, diff):
        """Spray-off move between two non-adjacent waypoints: direct if clear, else retract - traverse - approach."""
        fr = int(np.clip(diff / 0.2, 2, 10))
        if self._move_through(base, [q_prev, q2], bi, [("approach", fr)]):
            return True
        if self._last_w is None:
            return False
        qa = self._ik_seeded(base, *self._target(self._last_w, RETRACT), seed=q_prev, global_ok=False)
        if qa is None:
            return False
        qb = self._ik_seeded(base, *self._target(w_new, RETRACT), seed=qa, global_ok=True)
        if qb is None:
            return False
        if self._move_through(base, [q_prev, qa, qb, q2], bi, [("retract", 6), ("approach", 8), ("approach", 6)]):
            return True
        stow = np.array(Q_STOW)
        return self._move_through(base, [q_prev, qa, stow, qb, q2], bi,
                                  [("retract", 6), ("fold", 14), ("unfold", 14), ("approach", 6)])

    # ------------------------------------------------------------------ 1. screening
    @staticmethod
    def _compat(st, w):
        n, p, side = w["n"], w["p"], st["side"]
        if abs(n[1]) > 0.5:
            return side == ("L" if n[1] > 0 else "R") and abs(st["x"] - p[0]) <= 1.8
        if abs(n[0]) > 0.9:
            return side == ("F" if n[0] > 0 else "B") and abs(st["y"] - p[1]) <= 1.3
        return side == ("L" if p[1] >= 0 else "R") and abs(st["x"] - p[0]) <= 1.8

    def _screen(self, st):
        base = (st["x"], st["y"], st["yaw"])
        reach = set()
        for name in paths.ORDER:
            wps = self.blocks[name]["wps"]
            q, fails = None, 0
            for i in range(0, len(wps), 3):
                w = wps[i]
                if not self._compat(st, w):
                    q = None
                    continue
                p, d = self._target(w)
                q2 = None
                if q is not None:
                    q2 = self._ik_seeded(base, p, d, seed=q, global_ok=False)
                    if q2 is not None and np.max(np.abs(q2[1:] - q[1:])) > 0.9:
                        q2 = None
                if q2 is None and (q is not None or fails % 6 == 0):
                    q2 = self._ik_seeded(base, p, d, seed=None, global_ok=True, quick=True, nseeds=8)
                if q2 is None:
                    q = None; fails += 1
                else:
                    q = q2; fails = 0; reach.add((name, i))
        return reach

    # ------------------------------------------------------------------ 2. cover
    def choose_stations(self):
        """Screen all candidate stations (cached), then pick per side of the car the smallest set of stations whose
        strips (nearest-station assignment along the car) cover every reachable waypoint, preferring centred ones."""
        import itertools, os, pickle
        cache = "out/screen_cache.pkl"
        t0 = time.time()
        if os.path.exists(cache):
            R = pickle.load(open(cache, "rb"))
        else:
            R = {k: self._screen(st) for k, st in enumerate(self.stations)}
            pickle.dump(R, open(cache, "wb"))
        self.log(f"screened {len(self.stations)} stations in {time.time()-t0:.0f}s")
        coord = {}
        for name in paths.ORDER:
            for i in range(0, len(self.blocks[name]["wps"]), 3):
                coord[(name, i)] = self.blocks[name]["wps"][i]["p"]
        chosen = []
        for side in "LRFB":
            ks = [k for k, st in enumerate(self.stations) if st["side"] == side]
            ax = (lambda st: st["x"]) if side in "LR" else (lambda st: st["y"])
            pa = (lambda pt: pt[0]) if side in "LR" else (lambda pt: pt[1])
            pos = sorted({round(ax(self.stations[k]), 3) for k in ks})
            uni = set().union(*[R[k] for k in ks])
            best = None
            for m in range(1, 8):
                for sub in itertools.combinations(pos, m):
                    opts = [[k for k in ks if abs(ax(self.stations[k]) - v) < 1e-6 and R[k]] for v in sub]
                    for combo in itertools.product(*opts):
                        cov = set().union(*[R[k] for k in combo])
                        if cov != uni:
                            continue
                        cost = 0.0
                        for t in uni:
                            cost += min(abs(ax(self.stations[k]) - pa(coord[t])) for k in combo if t in R[k])
                        if best is None or cost < best[0]:
                            best = (cost, combo)
                if best is not None:
                    break
            m0, c0 = len(best[1]), best[0]
            alt = None
            for sub in itertools.combinations(pos, m0 + 1):
                opts = [[k for k in ks if abs(ax(self.stations[k]) - v) < 1e-6 and R[k]] for v in sub]
                for combo in itertools.product(*opts):
                    if set().union(*[R[k] for k in combo]) != uni:
                        continue
                    cost = sum(min(abs(ax(self.stations[k]) - pa(coord[t])) for k in combo if t in R[k]) for t in uni)
                    if alt is None or cost < alt[0]:
                        alt = (cost, combo)
            self.log(f"side {side}: {m0} stations cost {c0:.0f}; {m0+1} stations cost {alt[0] if alt else float('nan'):.0f}")
            if alt is not None and alt[0] < 0.7 * c0:
                best = alt
            chosen += list(best[1])
            self.log(f"side {side}: {len(best[1])} stations at " + ", ".join(
                f"{ax(self.stations[k]):.1f}@{self.stations[k]['lane']}" for k in best[1]))
        self.R = R
        self.chosen = chosen
        return chosen

    def _assign(self, chosen):
        """waypoint (name, i) -> station index: among chosen stations that reach its sample, the most centred one."""
        asg = {}
        for name in paths.ORDER:
            wps = self.blocks[name]["wps"]
            n = len(wps)
            for i in range(n):
                s = int(round(i / 3.0)) * 3
                if s >= n:
                    s -= 3
                best = None
                for k in chosen:
                    if (name, s) in self.R[k]:
                        st = self.stations[k]
                        along = abs(st["x"] - wps[i]["p"][0]) if st["side"] in "LR" else abs(st["y"] - wps[i]["p"][1])
                        if best is None or along < best[0]:
                            best = (along, k)
                asg[(name, i)] = None if best is None else best[1]
        return asg

    # ------------------------------------------------------------------ base travel
    def _base_path(self, A, B):
        c = self.cell
        pa, pb = (A["x"], A["y"]), (B["x"], B["y"])

        def collides(pts):
            for (x, y, yaw) in pts:
                c.set_full(np.concatenate([[x, y, yaw], Q_STOW]))
                if c.in_collision():
                    return (x, y, yaw), [g for g in c.collisions()][:1]
            return None

        def dense(poly):
            """Rail-carriage motion: the carriage slides along the rail (heading fixed, robot faces the car); at the
            corner rotary tables it rotates on the spot. Speed is eased in/out for every leg."""
            out = []
            cx, cy, cyaw = poly[0]
            for (x1, y1, w1) in poly[1:]:
                dist = math.hypot(x1 - cx, y1 - cy)
                dyaw = wrap(w1 - cyaw)
                if dist > 1e-3:
                    n = max(2, int(math.ceil(dist / BASE_SPEED * FPS)))
                    x0, y0 = cx, cy
                    for k in range(1, n + 1):
                        t = smooth(k / n)
                        out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, cyaw))
                    cx, cy = x1, y1
                if abs(dyaw) > 1e-4:
                    n = max(2, int(math.ceil(abs(dyaw) / TURN_SPEED * FPS)))
                    for k in range(1, n + 1):
                        out.append((cx, cy, cyaw + dyaw * smooth(k / n)))
                    cyaw = cyaw + dyaw
            return out

        direct = dense([(A["x"], A["y"], A["yaw"]), (B["x"], B["y"], B["yaw"])])
        hit = collides(direct)
        if A["side"] != B["side"]:
            hit = ((A["x"], A["y"], A["yaw"]), [("rail", "ring")])      # a rail only runs around the car: use the ring
        tag = f"{A['side']}({A['x']:.1f},{A['y']:.1f}) -> {B['side']}({B['x']:.1f},{B['y']:.1f})"
        if hit is None:
            self.events.append(f"drive {tag}: along the rail")
            return direct, "direct"
        self.stats["ring_moves"] += 1
        self.events.append(f"drive {tag}: around the rail ring (rotary tables at the corners)")
        oa, ob = paths.ring_out(A), paths.ring_out(B)
        route = paths.ring_route(oa, A["side"], ob, B["side"])
        poly = [(A["x"], A["y"], A["yaw"]), (oa[0], oa[1], A["yaw"])]
        poly += [(x, y, paths.SIDE_YAW[sd]) for x, y, sd in route[1:-1]]
        poly += [(ob[0], ob[1], B["yaw"]), (B["x"], B["y"], B["yaw"])]
        pts = dense(poly)
        hit2 = collides(pts)
        if hit2 is not None:
            self.events.append(f"  WARNING ring route collides at {hit2[0]}")
        return pts, "ring"

    def _go_to_station(self, st, w_first, bi):
        base = (st["x"], st["y"], st["yaw"])
        p_ap, d_ap = self._target(w_first, RETRACT)
        if self.cur_base is None:
            self.cur_base = st
            self.cur_arm = np.array(Q_STOW)
            self._push(base, self.cur_arm, False, bi, "unfold")
        same = (abs(self.cur_base["x"] - st["x"]) < 1e-6 and abs(self.cur_base["y"] - st["y"]) < 1e-6)
        if not same:
            ba = (self.cur_base["x"], self.cur_base["y"], self.cur_base["yaw"])
            if self._last_w is not None:
                q_ret = self._ik_seeded(ba, *self._target(self._last_w, RETRACT), seed=self.cur_arm, global_ok=False)
                if q_ret is not None:
                    self._interp_arm(ba, self.cur_arm, q_ret, bi, "retract", 8)
                    self.cur_arm = q_ret
            if not self._interp_arm(ba, self.cur_arm, np.array(Q_STOW), bi, "fold", ARM_FRAMES):
                self.events.append(f"  WARNING fold collided near {self.cur_base['side']}")
            self.cur_arm = np.array(Q_STOW)
            pts, kind = self._base_path(self.cur_base, st)
            for (x, y, yaw) in pts:
                self._push((x, y, yaw), self.cur_arm, False, bi, "drive")
            self.cur_base = st
            self.stats["station_visits"] += 1
        q_ap = self._ik_seeded(base, p_ap, d_ap, seed=self.cur_arm, global_ok=True)
        if q_ap is None:
            q_ap = self._ik_seeded(base, *self._target(w_first), seed=None, global_ok=True)
        if q_ap is None:
            raise RuntimeError("cannot unfold at station")
        if not self._interp_arm(base, self.cur_arm, q_ap, bi, "unfold", ARM_FRAMES):
            self.events.append(f"  WARNING unfold collided at station {st['side']} ({st['x']:.2f},{st['y']:.2f})")
        self.cur_arm = q_ap
        self.cur_base = st

    # ------------------------------------------------------------------ painting at one station
    def _paint_wp(self, base, name, i, w, bi, q_prev, consecutive):
        """Solve + emit one painted waypoint. Returns the new arm configuration or None."""
        p, d = self._target(w)
        if consecutive and q_prev is not None:
            q2 = self._track(base, p, d, q_prev, salt=i)
            if q2 is not None and abs(q2[0] - q_prev[0]) > 0.025 and self._seg_clear(base, q_prev, q2):
                # the lift had to change: ramp it over several frames instead of jumping (smooth slider motion)
                nstep = int(math.ceil(abs(q2[0] - q_prev[0]) / 0.02))
                for k in range(1, nstep):
                    self._push(base, q_prev + (q2 - q_prev) * (k / nstep), w["paint"], bi, "paint", -1)
        else:
            q2 = self._ik_seeded(base, p, d, seed=q_prev, global_ok=True)
            if q2 is not None and q_prev is not None:
                diff = float(np.max(np.abs(q2 - q_prev)))
                if diff > 0.03:
                    if not self._hop(base, q_prev, q2, w, bi, diff):
                        return None
        if q2 is None:
            return None
        dot = -1
        if w["paint"]:
            dot = len(self.dots_pos)
            self.dots_pos.append(w["p"] + w["n"] * 0.003)
            t1 = w["t"] / np.linalg.norm(w["t"])
            t2 = np.cross(w["n"], t1)
            self.dots_R.append(np.column_stack([t1, t2, w["n"]]).reshape(-1))
        self._push(base, q2, w["paint"], bi, "paint", dot)
        self._last_w = w
        return q2

    def paint_station(self, k, asg):
        todo = []
        for bi, name in enumerate(paths.ORDER):
            idx = [i for i in range(len(self.blocks[name]["wps"])) if asg.get((name, i)) == k]
            if idx:
                todo.append((bi, name, idx))
        return self._paint_items(k, todo)

    def _paint_items(self, k, todo):
        st = self.stations[k]
        base = (st["x"], st["y"], st["yaw"])
        if not todo:
            return []
        bi0, n0, idx0 = todo[0]
        self._go_to_station(st, self.blocks[n0]["wps"][idx0[0]], bi0)
        q = self.cur_arm
        left = []
        n_done = 0
        for bi, name, idx in todo:
            wps = self.blocks[name]["wps"]
            prev_i = None
            for i in idx:
                consecutive = prev_i is not None and float(np.linalg.norm(wps[i]["p"] - wps[prev_i]["p"])) < 0.16
                q2 = self._paint_wp(base, name, i, wps[i], bi, q, consecutive)
                if q2 is None and consecutive:
                    q2 = self._paint_wp(base, name, i, wps[i], bi, q, False)
                if q2 is None:
                    left.append((name, i)); prev_i = None
                    continue
                q = q2; self.cur_arm = q; prev_i = i; n_done += 1
        cnt = {}
        for nm, _ in left:
            cnt[nm] = cnt.get(nm, 0) + 1
        self.events.append(f"station {st['side']} ({st['x']:.2f}, {st['y']:.2f}): painted {n_done} waypoints"
                           + (f", {len(left)} left over {cnt}" if left else ""))
        return left

    # ------------------------------------------------------------------ repair pass (per-panel fallback)
    def _candidates(self, w):
        n, p = w["n"], w["p"]
        if abs(n[1]) > 0.5:
            sides = {"L"} if n[1] > 0 else {"R"}
        elif abs(n[0]) > 0.9:
            sides = {"F"} if n[0] > 0 else {"B"}
        else:
            sides = {"L"} if p[1] >= 0 else {"R"}
        return [s for s in self.stations if s["side"] in sides and
                ((abs(s["x"] - p[0]) < 1.6) if s["side"] in "LR" else (abs(s["y"] - p[1]) < 1.4))]

    def _find_station(self, w, sides=None, exclude=()):
        p, d = self._target(w)
        cands = sorted([s for s in self._candidates(w) if (sides is None or s["side"] in sides)
                        and self.stations.index(s) not in exclude],
                       key=lambda s: abs(s["x"] - w["p"][0]) + abs(s["y"] - w["p"][1]))
        for st in cands[:10]:
            if self._ik_seeded((st["x"], st["y"], st["yaw"]), p, d, seed=None, global_ok=True, quick=True, nseeds=12) is not None:
                return self.stations.index(st)
        return None

    def repair(self, left, sides=None):
        """Leftover waypoints: find any station (global IK) that reaches each, then visit each such station once."""
        if not left:
            return
        self.stats["leftover_waypoints"] = len(left)
        self.log(f"repair pass for {len(left)} leftover waypoints")
        groups = {}
        for name, i in left:
            w = self.blocks[name]["wps"][i]
            p, d = self._target(w)
            hit = None
            cands = sorted([s for s in self._candidates(w) if sides is None or s["side"] in sides], key=lambda s: abs(s["x"] - w["p"][0]) + abs(s["y"] - w["p"][1]) +
                           (0 if self.stations.index(s) in self.chosen else 1.0))
            for st in cands[:6]:
                if self._ik_seeded((st["x"], st["y"], st["yaw"]), p, d, seed=None, global_ok=True, quick=True, nseeds=12) is not None:
                    hit = self.stations.index(st)
                    break
            if hit is None:
                self.events.append(f"  SKIPPED unreachable waypoint {i} of {name} at {np.round(w['p'], 2).tolist()}")
                self.skipped.append((name, i))
            else:
                groups.setdefault(hit, {}).setdefault(name, []).append(i)
        for k in sorted(groups, key=lambda k: -paths.ring_param(*paths.ring_out(self.stations[k])) % paths.RING_PERIM):
            todo = [(paths.ORDER.index(nm), nm, sorted(ix)) for nm, ix in sorted(groups[k].items(), key=lambda t: paths.ORDER.index(t[0]))]
            rest = self._paint_items(k, todo)
            for nm, i in rest:
                self.events.append(f"  SKIPPED waypoint {i} of {nm} (IK/collision failed at repair station)")
                self.skipped.append((nm, i))

    @staticmethod
    def _panel_rank(nm):
        """Order of panels inside one station: low to high, so the arm sweeps up the car without jumping around."""
        for r, key in enumerate(("flank", "cabin", "roof", "windshield", "rearwin", "hood", "trunk", "front", "rear")):
            if nm.startswith(key):
                return r
        return 9

    # ------------------------------------------------------------------ whole programme
    def _reset(self):
        self.Q, self.spray, self.dot, self.blk, self.mode = [], [], [], [], []
        self.dots_pos, self.dots_R = [], []
        self.events, self.skipped = [], []
        self.cur_base = None; self.cur_arm = None; self._last_w = None
        self.stats = dict(ik_calls=0, collisions_rejected=0, station_visits=0, ring_moves=0, arm_via=0,
                          leftover_waypoints=0)

    def _execute(self, order, lists, final):
        """Paint all stations in order. final=False: dry run that only reports (name, i, station) failures."""
        fails = []
        left = []
        side_left = []
        for pos, k in enumerate(order):
            todo = [(paths.ORDER.index(nm), nm, sorted(lists[k][nm])) for nm in sorted(lists[k], key=self._panel_rank)]
            rest = self._paint_items(k, todo)
            if not final:
                fails += [(nm, i, k) for nm, i in rest]
                continue
            later = [j for j in order[pos + 1:]]
            for name, i in rest:
                n = len(self.blocks[name]["wps"]); s = int(round(i / 3.0)) * 3
                s = s - 3 if s >= n else s
                cand = [k2 for k2 in later if (name, s) in self.R[k2]]
                if cand:
                    k2 = min(cand, key=lambda j: abs(self.stations[j]["x"] - self.blocks[name]["wps"][i]["p"][0]))
                    lists[k2].setdefault(name, []).append(i)
                else:
                    side_left.append((name, i))
            nxt = order[pos + 1] if pos + 1 < len(order) else None
            if nxt is None or self.stations[nxt]["side"] != self.stations[k]["side"]:
                self.repair(side_left, sides={self.stations[k]["side"]})
                side_left = []
        return fails

    def run(self):
        t0 = time.time()
        chosen = self.choose_stations()
        asg = self._assign(chosen)
        un = [k for k, v in asg.items() if v is None]
        self.log(f"unassigned waypoints after cover: {len(un)}")
        order = sorted(chosen, key=lambda k: -paths.ring_param(*paths.ring_out(self.stations[k])) % paths.RING_PERIM)
        lists = {k: {} for k in chosen}
        for (name, i), k in asg.items():
            if k is not None:
                lists[k].setdefault(name, []).append(i)
        banned = {}
        for it in range(8):
            self._reset()
            fails = self._execute(order, {k: {n: list(v) for n, v in d.items()} for k, d in lists.items()}, final=False)
            self.log(f"dry run {it}: {len(fails)} waypoints failed ({time.time()-t0:.0f}s)")
            if not fails:
                break
            for name, i, k in fails:
                banned.setdefault((name, i), set()).add(k)
                lists[k][name].remove(i)
                n = len(self.blocks[name]["wps"]); sm = int(round(i / 3.0)) * 3
                sm = sm - 3 if sm >= n else sm
                w = self.blocks[name]["wps"][i]["p"]
                side = self.stations[k]["side"]
                cand = [j for j in chosen if self.stations[j]["side"] == side and (name, sm) in self.R[j]
                        and j not in banned[(name, i)]]
                if cand:
                    coordf = (lambda j: abs(self.stations[j]["x"] - w[0])) if side in "LR" else (lambda j: abs(self.stations[j]["y"] - w[1]))
                    j = min(cand, key=coordf)
                    lists[j].setdefault(name, []).append(i)
                else:
                    st_new = self._find_station(self.blocks[name]["wps"][i], {side}, banned[(name, i)])
                    if st_new is None:
                        un.append((name, i))
                    else:
                        if st_new not in chosen:
                            chosen.append(st_new); lists[st_new] = {}
                        lists[st_new].setdefault(name, []).append(i)
            order = sorted(chosen, key=lambda k: -paths.ring_param(*paths.ring_out(self.stations[k])) % paths.RING_PERIM)
        self._reset()
        left = [t for t in un]
        self._execute(order, lists, final=True)
        self.repair(left)
        base = (self.cur_base["x"], self.cur_base["y"], self.cur_base["yaw"])
        nb = len(paths.ORDER) - 1
        q_ret = self._ik_seeded(base, *self._target(self._last_w, RETRACT), seed=self.cur_arm, global_ok=False)
        if q_ret is not None:
            self._interp_arm(base, self.cur_arm, q_ret, nb, "retract", 8)
            self.cur_arm = q_ret
        self._interp_arm(base, self.cur_arm, np.array(Q_STOW), nb, "fold", ARM_FRAMES)
        for _ in range(FPS):
            self._push(base, np.array(Q_STOW), False, nb, "fold")
        self.log(f"planned {len(self.Q)} frames ({len(self.Q)/FPS:.0f} s), {len(self.dots_pos)} paint patches "
                 f"in {time.time()-t0:.0f}s; stats={self.stats}")

    def save(self, path):
        np.savez_compressed(
            path, Q=np.array(self.Q), spray=np.array(self.spray), dot=np.array(self.dot), blk=np.array(self.blk),
            mode=np.array(self.mode), dots_pos=np.array(self.dots_pos), dots_R=np.array(self.dots_R),
            blocks=np.array(paths.ORDER), fps=FPS)
        with open(str(path).replace(".npz", "_events.json"), "w") as f:
            json.dump(dict(events=self.events, stats=self.stats), f, indent=1)
