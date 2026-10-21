# Robotic Car Painting Cell – Simulation

**Name:** Sidramayya
**Software used:** MuJoCo 3 (physics / collision engine + offscreen renderer), Python 3 (NumPy, Pillow, imageio-ffmpeg)
**Robot selected:** Rail-mounted painting robot – carriage on a floor rail ring + vertical riser + 6-axis (6R) painting arm with rotary-bell atomizer
(arm reach ≈ 2.3 m to the wrist / 2.6 m to the nozzle, lift stroke 0.9 m). Sized for a 4.8 m car; styled like an industrial paint robot (white link covers with orange bands, joint housings, paint hose, riser column with guide rails, rail carriage) and modelled on the kind of
large-reach 6R robots used in automotive paint shops.

Assessment: *Robotics Simulation Intern – Robotic Car Painting Cell* (Yuktii AI Labs).

## What the simulation does
* Car body 4800 × 1900 × 1600 mm (primer grey, turns red as it is painted) inside a paint booth with walls, ceiling, conveyor skid and supply tank.
* One painting robot runs on a floor rail ring around the car (rotary tables at the corners), raises its arm on a riser, and paints
  **20 panels**: hood, roof, trunk, both cabin sides, three flank sections per side, windshield and rear-window
  frames, front and rear face (wheels and glass openings are skipped).
* Painting path = serpentine (boustrophedon) raster on every panel, 5 cm waypoint spacing, 9 cm row pitch
  (10 cm spray patch, ≈10 % overlap), spray gun held **normal to the surface at 25 cm stand-off**.
* 5,132 waypoints, 4,420 of them spraying (spray is off over wheels and glass). Every waypoint is solved with inverse kinematics.
* **Collision checking** (MuJoCo contact engine, 2 cm safety margin) on every IK solution, every arm motion and
  every base motion: robot ↔ car, robot ↔ booth, and robot ↔ itself.
* Between panels: retract → fold arm to travel pose → move along the rail (to another side of the car: around the rail ring via the corner rotary tables) → unfold → approach.

## Run it
```bash
pip install mujoco numpy pillow imageio imageio-ffmpeg
python3 run_plan.py                                   # plans everything -> out/trajectory.npz  (~10 min on first run: station screening is cached in out/screen_cache.pkl)
python3 verify.py                                     # re-checks every frame for collisions / joint limits
python3 render.py --out out/demo.mp4                  # demo video (headless, MUJOCO_GL=egl)
python3 render.py --shots out/shots                   # screenshot at the end of every panel
python3 render.py --viewer                            # interactive MuJoCo window (needs a display)
```
### Cameras in the interactive viewer
The model has named cameras: `gun_cam` (mounted on the spray gun, looks along the spray axis), `follow_robot`,
`overview`, `overview_front`, `side_view`, `top_view`. In the viewer open the **Rendering** panel (press **Tab** if the side
panels are hidden), choose **Camera** and pick one - or press **[** / **]** to cycle through cameras.
The rendered demo video additionally shows the gun camera as a picture-in-picture inset.

A pre-planned `out/trajectory.npz` is included, so `render.py` / `--viewer` work without re-planning.

## Layout
```
painting_cell/scene.py    MJCF generator: car, booth, robot (single source of all dimensions)
painting_cell/paths.py    panel rasters, painting order, base stations around the car, ring route
painting_cell/kin.py      forward kinematics, damped-least-squares IK, collision queries
painting_cell/planner.py  station selection, trajectory generation, arm/base motion planning
painting_cell/retime.py   industrial-style speed profile for the painting passes (smooth, no vibration)
run_plan.py  verify.py  render.py
docs/                     report + screenshots
```

## Method in one paragraph
Candidate carriage positions on the rail ring (1.75 m from the car side, 4.0 m at the ends) are screened with IK + collision checks. For each side
of the car the smallest set of stations that reaches every waypoint is found exhaustively, and each waypoint goes to the nearest station along the
car, so every station paints one contiguous vertical **strip** (flank, cabin, roof, windshield/rear window, hood/trunk, low to high) and finishes
it before the carriage moves on. A dry-run pass moves waypoints that fail at their station to a neighbouring one, so there are no return visits.
Slanted pillar edges and wheel arches are painted with tiles rotated to follow the edge (no saw-tooth, no gaps). The lift follows nozzle height on
a smooth schedule and the 6R arm tracks each raster with warm-started damped-least-squares IK (5-DOF task: position + spray axis).
Painting passes are then re-timed (`painting_cell/retime.py`): up to 1.4 m/s on straights, 5 m/s² acceleration limit, slow into the row-end
turn-arounds, plus a light joint low-pass - this removes the vibration of a constant-speed replay. Arm hops are checked densely; the
carriage moves along the rail (translation only) and turns only on the corner rotary tables.
Result: 100 % of ~19,800 surface sample points covered, 0 colliding frames.

## Honest limitations
* The simulation is **kinematic** (planned joint trajectories replayed with collision checking), not a dynamic
  controller simulation; there is no paint-flow physics – paint patches are revealed where the spray axis meets the panel.
* The car is a simplified box-and-greenhouse body, not a styled mesh. A real car mesh can be dropped in by replacing
  the `car_body` / `car_cabin` geoms and re-generating the panel rasters.
* The robot is a representative model, not a specific commercial robot.
