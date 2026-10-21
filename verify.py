"""Independent re-check of a saved trajectory: every frame is replayed through the collision checker."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from painting_cell.kin import Cell

def main(path="out/trajectory.npz"):
    T = np.load(path, allow_pickle=True)
    c = Cell(0)
    Q, mode, blk, blocks = T["Q"], T["mode"], T["blk"], [str(b) for b in T["blocks"]]
    bad = []
    pairs = {}
    for k, q in enumerate(Q):
        c.set_full(q)
        col = c.collisions()
        if col:
            bad.append(k)
            for p in col:
                pairs[tuple(sorted(p))] = pairs.get(tuple(sorted(p)), 0) + 1
    # joint-limit check (arm joints + lift)
    lo, hi = c.lo, c.hi
    viol = int(np.sum((Q[:, 3:] < lo - 1e-6) | (Q[:, 3:] > hi + 1e-6)))
    res = dict(frames=len(Q), colliding_frames=len(bad), contact_pairs={f"{a}|{b}": n for (a, b), n in pairs.items()},
               joint_limit_violations=viol)
    print(json.dumps(res, indent=1))
    if bad:
        print("first colliding frames:", bad[:10], [blocks[int(blk[k])] + "/" + str(int(mode[k])) for k in bad[:10]])
    return res

if __name__ == "__main__":
    main(*sys.argv[1:])
