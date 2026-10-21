"""Replay a planned trajectory in the MuJoCo scene and render a demo video / screenshots.

  python3 render.py --traj out/trajectory.npz --out out/demo.mp4
  python3 render.py --traj out/trajectory.npz --shots out/shots          # screenshots only
  python3 render.py --traj out/trajectory.npz --viewer                   # interactive window (needs a display)
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

from painting_cell.kin import Cell
from painting_cell import scene as S

MODE_NAMES = ["PAINTING", "RETRACT", "FOLD ARM", "DRIVING", "UNFOLD ARM", "APPROACH"]
MODE_COL = [(255, 90, 90), (255, 200, 80), (255, 200, 80), (120, 200, 255), (255, 200, 80), (255, 200, 80)]


def load(traj):
    z = np.load(traj, allow_pickle=True)
    return {k: z[k] for k in z.files}


class Player:
    def __init__(self, T, width=1280, height=720):
        self.T = T
        self.n_dots = len(T["dots_pos"])
        self.cell = Cell(self.n_dots)
        self.cell.hide_dots()
        self.cell.m.light_castshadow[:] = 0      # shadows cost ~0.8 s/frame with 3k paint patches
        self.W, self.H = width, height
        self.r_main = mujoco.Renderer(self.cell.m, height, width)
        self.r_pip = mujoco.Renderer(self.cell.m, 216, 384)
        self.cam = mujoco.MjvCamera()
        self.cam_pip = mujoco.MjvCamera()
        self.font = ImageFont.load_default(size=22)
        self.font_s = ImageFont.load_default(size=17)
        self.lookat = np.array([0.0, 0.0, 0.8])
        self.k_done = -1
        self.painted = 0
        self.blocks = [str(b) for b in T["blocks"]]
        self.total_dots = self.n_dots
        Q = T["Q"]
        yaw = Q[:, 2]
        dx, dy = np.diff(Q[:, 0], prepend=Q[0, 0]), np.diff(Q[:, 1], prepend=Q[0, 1])
        dyaw = np.diff(yaw, prepend=yaw[0])
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
        ym = yaw - 0.5 * dyaw
        fwd = dx * np.cos(ym) + dy * np.sin(ym)
        track, rw = 0.38, 0.10
        self.wl = np.cumsum((fwd - dyaw * track) / rw)      # left wheels (y=+0.38) roll angle
        self.wr = np.cumsum((fwd + dyaw * track) / rw)

    def goto(self, k):
        """Advance the scene state to frame k (frames are replayed in order)."""
        T, c = self.T, self.cell
        while self.k_done < k:
            self.k_done += 1
            j = self.k_done
            d = int(T["dot"][j])
            while d >= 0 and self.painted <= d:          # a frame may reveal several patches (fast passes)
                e = self.painted
                c.show_dot(e, T["dots_pos"][e], T["dots_R"][e].reshape(3, 3))
                self.painted = e + 1
        c.set_full(T["Q"][k])
        c.set_wheels(self.wl[k], self.wr[k])
        c.set_spray(bool(T["spray"][k]))
        mujoco.mj_forward(c.m, c.d)

    def frame(self, k, azim=None, dist=None, hud=True):
        self.goto(k)
        c, T = self.cell, self.T
        nozzle = c.d.site_xpos[c.site].copy()
        mode = int(T["mode"][k])
        painting = mode == 0
        # camera: smooth follow, closer while painting
        target = 0.55 * np.array([0, 0, 0.8]) + 0.45 * nozzle if painting else np.array([0, 0, 0.8])
        self.lookat += 0.08 * (target - self.lookat)
        self.cam.lookat[:] = self.lookat
        self.cam.distance = dist if dist else (7.0 if painting else 9.0)
        if azim is None:
            lo, hi = max(0, k - 40), min(len(T["Q"]), k + 41)
            bx, by = float(np.mean(T["Q"][lo:hi, 0])), float(np.mean(T["Q"][lo:hi, 1]))
            cx, cy = 0.5 * bx / 4.0 + 0.45, by / 2.5          # camera on the robot's side of the car, slightly to the front
            azim = np.degrees(np.arctan2(-cy, -cx))
        self.cam.azimuth = azim
        self.cam.elevation = -24
        self.r_main.update_scene(c.d, self.cam)
        img = Image.fromarray(self.r_main.render())
        # picture-in-picture: gun close-up
        if mode in (0, 1, 5):
            dvec = c.d.site_xmat[c.site].reshape(3, 3)[:, 2]            # spray direction (tool z axis)
            self.cam_pip.lookat[:] = nozzle + 0.12 * dvec
            self.cam_pip.distance = 0.75
            self.cam_pip.azimuth = np.degrees(np.arctan2(dvec[1], dvec[0])) + 40
            self.cam_pip.elevation = np.degrees(np.arcsin(np.clip(dvec[2], -1, 1))) + 12
            pip_label = "spray-gun camera"
        else:
            self.cam_pip.lookat[:] = [0, 0, 0.5]
            self.cam_pip.distance = 11.5
            self.cam_pip.azimuth = 90
            self.cam_pip.elevation = -88
            pip_label = "plan view"
        self.r_pip.update_scene(c.d, self.cam_pip)
        pip = Image.fromarray(self.r_pip.render())
        img.paste(pip, (self.W - 384 - 16, 16))
        dr = ImageDraw.Draw(img)
        dr.rectangle((self.W - 384 - 16, 16, self.W - 16, 232), outline=(255, 255, 255), width=2)
        dr.text((self.W - 384 - 10, 236), pip_label, fill=(255, 255, 255), font=self.font_s)
        if hud:
            dr.rectangle((0, 0, 560, 118), fill=(0, 0, 0))
            blk = self.blocks[int(T["blk"][k])]
            dr.text((14, 8), "YUKTII ASSESSMENT  -  ROBOTIC CAR PAINTING CELL", fill=(255, 255, 255), font=self.font_s)
            dr.text((14, 34), f"Panel: {blk}", fill=(255, 255, 255), font=self.font)
            dr.text((14, 62), MODE_NAMES[mode], fill=MODE_COL[mode], font=self.font)
            pct = 100.0 * self.painted / max(1, self.total_dots)
            dr.rectangle((14, 96, 14 + 520, 108), outline=(255, 255, 255))
            dr.rectangle((14, 96, 14 + int(520 * pct / 100), 108), fill=(220, 40, 40))
            dr.text((250, 62), f"coverage {pct:4.1f} %", fill=(255, 255, 255), font=self.font)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="out/trajectory.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shots", default=None, help="folder for screenshots")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only render the first N frames (test)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--frame", type=int, default=-1, help="save a single PNG of this frame to --out")
    a = ap.parse_args()
    T = load(a.traj)
    N = len(T["Q"])
    fps = int(T["fps"])

    if a.viewer:
        import mujoco.viewer, time
        P = Player(T, 320, 180)
        with mujoco.viewer.launch_passive(P.cell.m, P.cell.d) as v:
            k = 0
            while v.is_running() and k < N:
                P.goto(k); v.sync(); time.sleep(1.0 / fps); k += 1
        return

    P = Player(T, a.w, a.h)
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        # one screenshot at the end of each block + a few overview shots
        ends = [int(np.where(T["blk"] == b)[0][-1]) for b in range(len(P.blocks))]
        marks = {f"block_{P.blocks[b]}": ends[b] for b in range(len(ends))}
        k_prev = 0
        for name, k in sorted(marks.items(), key=lambda kv: kv[1]):
            img = P.frame(k)
            img.save(os.path.join(a.shots, f"{name}.png"))
        img = P.frame(N - 1, azim=135, dist=11)
        img.save(os.path.join(a.shots, "final_overview.png"))
        return

    if a.frame >= 0:
        P.frame(a.frame).save(a.out)
        return

    import imageio.v2 as imageio
    w = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=7, macro_block_size=1)
    last = a.end if a.end else (N if not a.limit else min(N, a.limit))
    for k in range(a.start, last):
        img = P.frame(k)
        if k % a.stride == 0:
            w.append_data(np.asarray(img))
        if k % 200 == 0:
            print(f"frame {k}/{last}", flush=True)
    w.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
