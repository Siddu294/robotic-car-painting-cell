"""Kinematics, IK and collision checking on top of the MuJoCo model."""
import numpy as np
import mujoco

from . import scene

Q_NAMES = scene.ALL_JOINTS            # jx jy jyaw jlift j1..j6   (10 DOF)
ARM_SLICE = slice(3, 10)              # lift + 6 arm joints are solved by IK; base pose is the 'station'

# Stowed travel pose: lift down, arm folded close to the mast (verified collision-free in tests)
Q_STOW = np.array([0.0, 0.0, 0.02, 0.02, 0.18, -1.64, -0.25])  # lift,j1..j6: arm upright, gun tucked sideways
Q_READY = np.array([0.45, 0.0, 0.9, -1.5, 0.0, -0.9, 0.0])   # lift, j1..j6 generic painting posture


class Cell:
    def __init__(self, n_dots=0):
        self.n_dots = n_dots
        self.m = mujoco.MjModel.from_xml_string(scene.build_xml(n_dots))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in Q_NAMES])
        self.dadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in Q_NAMES])
        self.site = self.m.site("nozzle").id
        self.spray_gid = self.m.geom("spray").id
        lo, hi = [], []
        for n in Q_NAMES[3:]:
            j = self.m.joint(n)
            lo.append(self.m.jnt_range[j.id][0]); hi.append(self.m.jnt_range[j.id][1])
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.dot_gid0 = self.m.geom("dot0").id if n_dots else None
        self.dot_mid0 = int(self.m.body("dotb0").mocapid[0]) if n_dots else None
        # geoms that belong to the robot (for readable collision reports)
        self._robot_geoms = {self.m.geom(i).name for i in range(self.m.ngeom)
                             if self.m.body(self.m.geom_bodyid[i]).name in
                             ("base", "lift", "shoulder", "upper", "fore", "wrist1", "wrist2", "tool")}

    # ------------------------------------------------------------------ state helpers
    def set_q(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def set_base(self, x, y, yaw):
        self.d.qpos[self.qadr[0]] = x - self.m.body("base_x").pos[0]
        self.d.qpos[self.qadr[1]] = y - self.m.body("base_x").pos[1]
        self.d.qpos[self.qadr[2]] = yaw

    def set_wheels(self, a_left, a_right):
        return None      # rail carriage: no wheels to animate

    def set_arm(self, qa):
        self.d.qpos[self.qadr[ARM_SLICE]] = qa

    def get_q(self):
        q = self.d.qpos[self.qadr].copy()
        q[0] += self.m.body("base_x").pos[0]
        q[1] += self.m.body("base_x").pos[1]
        return q

    def set_full(self, q):
        """q = [x, y, yaw, lift, j1..j6] in world metres/radians."""
        self.set_base(q[0], q[1], q[2])
        self.set_arm(q[3:])

    def fk(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        p = self.d.site_xpos[self.site].copy()
        z = self.d.site_xmat[self.site].reshape(3, 3)[:, 2].copy()
        return p, z

    # ------------------------------------------------------------------ collision
    def collisions(self):
        """List of (geomA, geomB) currently in contact (within the 2 cm safety margin)."""
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        out = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            out.append((self.m.geom(c.geom1).name, self.m.geom(c.geom2).name))
        return out

    def in_collision(self, q=None):
        if q is not None:
            self.set_full(q)
        return len(self.collisions()) > 0

    # ------------------------------------------------------------------ IK
    def solve_ik(self, p_t, d_t, q0, iters=80, tol_p=1.5e-3, tol_r=2e-2, w_rot=0.6, lam=0.05,
                 lift=None, q_pref=None):
        """Damped-least-squares IK with the BASE FIXED.

        Goal: nozzle position == p_t and tool z-axis == d_t (spray direction). Roll about the spray axis is
        free. If `lift` is given the lift is locked to that value (6 joints solve the 5-DOF task, 1 redundant
        DOF = roll); otherwise lift + 6 joints are used. The null-space pull goes toward `q_pref`
        (default: the seed itself -> minimum joint motion, which keeps consecutive solutions smooth).
        Returns (q_arm[7], ok)."""
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        if lift is not None:
            q[0] = np.clip(lift, self.lo[0], self.hi[0])
        pref = q.copy() if q_pref is None else np.array(q_pref, float)
        act = np.arange(1, 7) if lift is not None else np.arange(7)
        m, d = self.m, self.d
        dofs = self.dadr[ARM_SLICE]
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        ok = False
        for _ in range(iters):
            self.set_arm(q)
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site]
            z = d.site_xmat[self.site].reshape(3, 3)[:, 2]
            ep = p_t - p
            er = np.cross(z, d_t)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                ok = True
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp[:, dofs], w_rot * jr[:, dofs]])[:, act]
            e = np.concatenate([ep, w_rot * er])
            JJt = J @ J.T + (lam ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            N = np.eye(len(act)) - J.T @ np.linalg.solve(JJt, J)
            dq += 0.05 * N @ (pref[act] - q[act])
            step = np.max(np.abs(dq))
            if step > 0.25:
                dq *= 0.25 / step
            q[act] = np.clip(q[act] + dq, self.lo[act], self.hi[act])
        self.set_arm(q)
        return q, ok

    # ------------------------------------------------------------------ paint helpers
    def show_dot(self, idx, pos, R, rgba=None):
        """Reveal paint patch `idx` (a mocap body) at `pos`, oriented by rotation matrix R (z = surface normal)."""
        mid = self.dot_mid0 + idx
        self.d.mocap_pos[mid] = pos
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(R, float).reshape(-1))
        self.d.mocap_quat[mid] = quat
        g = self.dot_gid0 + idx
        self.m.geom_rgba[g, 3] = 1.0
        if rgba is not None:
            self.m.geom_rgba[g, :3] = rgba

    def hide_dots(self):
        if self.n_dots:
            sl = slice(self.dot_gid0, self.dot_gid0 + self.n_dots)
            self.m.geom_rgba[sl, 3] = 0.0

    def set_spray(self, on):
        self.m.geom_rgba[self.spray_gid, 3] = 0.30 if on else 0.0
