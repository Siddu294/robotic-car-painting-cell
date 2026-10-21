#!/bin/bash
# usage: render_chunks.sh <worker 0|1>   renders 6 chunks, worker w takes chunks w, w+2, w+4
cd "$(dirname "$0")"
N=8276; C=6; S=$(( (N + C - 1) / C ))
for i in 0 1 2 3 4 5; do
  if [ $(( i % 2 )) -ne "$1" ]; then continue; fi
  a=$(( i * S )); b=$(( a + S )); [ $b -gt $N ] && b=$N
  [ -s out/chunk$i.done ] && continue
  python3 render.py --traj out/trajectory.npz --out out/chunk$i.mp4 --start $a --end $b > out/chunk$i.log 2>&1 && echo ok > out/chunk$i.done
done
