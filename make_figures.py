"""Figures for the report (layout, tool paths, mode timeline) from out/trajectory.npz"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from painting_cell.kin import Cell
from painting_cell import scene as S, paths

T = np.load("out/trajectory.npz", allow_pickle=True)
Q, mode, blk, spray = T["Q"], T["mode"], T["blk"], T["spray"]
blocks = [str(b) for b in T["blocks"]]
c = Cell(0)
noz = np.zeros((len(Q), 3))
for k, q in enumerate(Q):
    c.set_full(q); noz[k] = c.fk()[0]
cm = plt.get_cmap("tab20")

# 1 - plan view: booth, car, painting stations, base route
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.add_patch(Rectangle((-S.BOOTH_X, -S.BOOTH_Y), 2 * S.BOOTH_X, 2 * S.BOOTH_Y, fill=False, lw=2, ec="#445"))
ax.add_patch(Rectangle((-S.CAR_L / 2, -S.CAR_W / 2), S.CAR_L, S.CAR_W, fc="#ddd", ec="k"))
ax.add_patch(Rectangle((-1.2, -0.85), 2.4, 1.7, fc="#bbb", ec="k"))
drive = mode == 3
ax.plot(Q[drive, 0], Q[drive, 1], ".", ms=1.5, color="#1f77b4", label="base route (driving)")
st = {}
for k in np.where(mode == 0)[0]:
    st[(round(Q[k, 0], 2), round(Q[k, 1], 2))] = st.get((round(Q[k, 0], 2), round(Q[k, 1], 2)), 0) + 1
for (x, y), n in st.items():
    ax.plot(x, y, "s", color="#d62728", ms=6)
ax.plot([], [], "s", color="#d62728", label=f"painting stations ({len(st)})")
ax.set_aspect("equal"); ax.set_xlim(-S.BOOTH_X - .3, S.BOOTH_X + .3); ax.set_ylim(-S.BOOTH_Y - .3, S.BOOTH_Y + .3)
ax.set_title("Cell layout (plan view): booth 10.4 x 7.6 m, car 4.8 x 1.9 m"); ax.legend(loc="upper right", fontsize=8)
ax.set_xlabel("x [m] (car front +)"); ax.set_ylabel("y [m]")
fig.tight_layout(); fig.savefig("docs/fig_layout.png", dpi=170); plt.close(fig)

# 2 - 3D tool path coloured per panel
fig = plt.figure(figsize=(9, 5.6)); ax = fig.add_subplot(111, projection="3d")
for b in range(len(blocks)):
    m = (blk == b) & (mode == 0) & spray
    ax.plot(noz[m, 0], noz[m, 1], noz[m, 2], ".", ms=0.8, color=cm(b % 20), label=blocks[b])
ax.set_box_aspect((4.8, 1.9 + 1.5, 2.0)); ax.view_init(24, -58)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Spray-gun nozzle path (25 cm stand-off), coloured per panel")
ax.legend(fontsize=6, ncol=2, loc="upper left")
fig.tight_layout(); fig.savefig("docs/fig_toolpath.png", dpi=170); plt.close(fig)

# 3 - timeline of modes
names = ["paint", "retract", "fold", "drive", "unfold", "approach"]
fig, ax = plt.subplots(figsize=(9, 2.2))
t = np.arange(len(Q)) / 20.0
for m, col in zip(range(6), ["#d62728", "#ff7f0e", "#bcbd22", "#1f77b4", "#2ca02c", "#9467bd"]):
    ax.fill_between(t, 0, 1, where=(mode == m), color=col, step="mid", label=names[m], lw=0)
ax.set_yticks([]); ax.set_xlabel("time [s]"); ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.35))
fig.tight_layout(); fig.savefig("docs/fig_timeline.png", dpi=170); plt.close(fig)

# 4 - joint trajectories while painting (shows limits are respected)
fig, axs = plt.subplots(2, 4, figsize=(10, 4.2))
labs = ["lift [m]", "j1", "j2", "j3", "j4", "j5", "j6"]
lim = [(0, S.LIFT_MAX)] + [S.JOINT_RANGES[j] for j in S.ARM_JOINTS]
for i, ax in enumerate(axs.flat[:7]):
    ax.plot(t, Q[:, 3 + i], lw=0.5)
    ax.axhline(lim[i][0], color="r", lw=0.6, ls="--"); ax.axhline(lim[i][1], color="r", lw=0.6, ls="--")
    ax.set_title(labs[i], fontsize=8); ax.tick_params(labelsize=6)
axs.flat[7].axis("off")
fig.suptitle("Joint trajectories over the whole programme (dashed = joint limits)", fontsize=9)
fig.tight_layout(); fig.savefig("docs/fig_joints.png", dpi=170); plt.close(fig)

# numbers for the report
stats = json.load(open("out/trajectory_events.json"))["stats"]
nm = {n: int((mode == i).sum()) for i, n in enumerate(names)}
base_dist = float(np.sum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1)))
pl = float(np.sum(np.linalg.norm(np.diff(noz[(mode == 0) & spray], axis=0), axis=1)))
res = dict(frames=len(Q), seconds=len(Q) / 20, stations=len(st), base_distance_m=base_dist, spray_frames=int(spray.sum()),
           frames_by_mode=nm, planner_stats=stats)
json.dump(res, open("docs/numbers.json", "w"), indent=1); print(json.dumps(res, indent=1))
