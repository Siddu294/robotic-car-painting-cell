"""Plan the whole painting programme and save it to out/trajectory.npz"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from painting_cell.planner import Planner

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    P = Planner(log=lambda s: print(s, flush=True))
    P.run()
    from painting_cell.retime import retime
    n0 = len(P.Q)
    retime(P)
    print(f'retimed painting passes: {n0} -> {len(P.Q)} frames', flush=True)
    P.save("out/trajectory.npz")
    print("saved out/trajectory.npz", flush=True)
    for e in P.events:
        print(e)
