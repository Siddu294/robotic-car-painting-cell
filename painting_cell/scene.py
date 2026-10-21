"""MJCF generator for the robotic car-painting cell.

Frame convention (world == car frame):  +x car front, +y car left, +z up, car centred on x=y=0.

Everything geometric lives here so that the report numbers (car size, booth size, robot link
lengths) come from ONE place.
"""
import math

# ------------------------------------------------------------------ car (assessment: 4800 x 1900 x 1600 mm)
CAR_L, CAR_W, CAR_H = 4.8, 1.9, 1.6
BODY_Z0, BODY_Z1 = 0.25, 0.95          # underbody / beltline height
CABIN_X_BOT, CABIN_X_TOP = 1.2, 0.75   # half-length of greenhouse at beltline / at roof
CABIN_HALF_W = 0.95          # greenhouse is as wide as the body (no ledge to paint)
WHEEL_R, WHEEL_HL = 0.33, 0.10
WHEEL_X, WHEEL_Y = 1.5, 0.87

# ------------------------------------------------------------------ booth
BOOTH_X, BOOTH_Y, BOOTH_H = 5.2, 3.8, 4.2

# ------------------------------------------------------------------ robot (mobile painting manipulator)
L_UPPER, L_FORE = 1.10, 1.00           # upper arm / forearm
L_W1, L_W2, L_GUN = 0.12, 0.10, 0.25   # wrist segments, spray gun (nozzle at the end)
LIFT_MAX = 0.90
STANDOFF = 0.25                        # nozzle -> surface distance while spraying (m)
BASE_HALF = (0.45, 0.35)               # chassis half length (x, fwd) / half width

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]
ALL_JOINTS = ["jx", "jy", "jyaw", "jlift"] + ARM_JOINTS
JOINT_RANGES = {            # arm joint limits (rad) - realistic 6R painting robot limits
    "j1": (-2.9, 2.9), "j2": (-1.9, 1.9), "j3": (-2.6, 2.6),
    "j4": (-3.0, 3.0), "j5": (-2.1, 2.1), "j6": (-3.1, 3.1),
}

ROBOT_RGBA = "0.95 0.45 0.08 1"
PRIMER_RGBA = "0.72 0.72 0.75 1"
PAINT_RGBA = (0.62, 0.03, 0.06, 1.0)
DOT_HALF = 0.05
FAR = "0 0 -0.3"


def _cabin_vertices():
    pts = []
    for sx, hx, z in ((1, CABIN_X_BOT, BODY_Z1), (1, CABIN_X_TOP, CAR_H)):
        for xs in (-1, 1):
            for ys in (-1, 1):
                pts.append((xs * hx, ys * CABIN_HALF_W, z))
    return " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in pts)


def _cone_vertices(r=0.08, h=STANDOFF, n=14):
    v = ["0 0 0"]
    for i in range(n):
        a = 2 * math.pi * i / n
        v.append(f"{r*math.cos(a):.4f} {r*math.sin(a):.4f} {h:.4f}")
    return " ".join(v)


def _rail_xml(rx=4.0, ry=1.75, half_w=0.28):
    """Floor rail ring the robot carriage runs on: slab + two rails + sleepers on every side, rotary tables at corners."""
    g = []
    def box(name, pos, size, rgba):
        g.append(f'    <geom name="{name}" type="box" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" size="{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
    n = 0
    for sgn in (1, -1):
        # runs along x at y = sgn*ry
        box(f"rail_slab_x{n}", (0, sgn * ry, 0.004), (rx, half_w + 0.09, 0.004), "0.26 0.28 0.31 1")
        for off in (-half_w, half_w):
            box(f"rail_x{n}_{off}", (0, sgn * ry + off, 0.016), (rx, 0.022, 0.012), "0.80 0.81 0.84 1")
        for i, x in enumerate([-rx + 0.4 + 0.5 * k for k in range(int(2 * rx / 0.5))]):
            box(f"sleeper_x{n}_{i}", (x, sgn * ry, 0.010), (0.035, half_w + 0.05, 0.006), "0.42 0.43 0.46 1")
        # runs along y at x = sgn*rx
        box(f"rail_slab_y{n}", (sgn * rx, 0, 0.004), (half_w + 0.09, ry, 0.004), "0.26 0.28 0.31 1")
        for off in (-half_w, half_w):
            box(f"rail_y{n}_{off}", (sgn * rx + off, 0, 0.016), (0.022, ry, 0.012), "0.80 0.81 0.84 1")
        for i, y in enumerate([-ry + 0.3 + 0.5 * k for k in range(int(2 * ry / 0.5))]):
            box(f"sleeper_y{n}_{i}", (sgn * rx, y, 0.010), (half_w + 0.05, 0.035, 0.006), "0.42 0.43 0.46 1")
        n += 1
    for i, (cx, cy) in enumerate(((rx, ry), (rx, -ry), (-rx, ry), (-rx, -ry))):
        g.append(f'    <geom name="turntable{i}" type="cylinder" pos="{cx} {cy} 0.012" size="0.62 0.012" rgba="0.33 0.35 0.39 1" contype="0" conaffinity="0"/>')
        g.append(f'    <geom name="turntable_ring{i}" type="cylinder" pos="{cx} {cy} 0.025" size="0.60 0.002" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>')
    return "\n".join(g)


def build_xml(n_dots: int) -> str:
    dots = "\n".join(
        f'    <body name="dotb{i}" mocap="true" pos="{FAR}"><geom name="dot{i}" type="box" '
        f'size="{DOT_HALF} {DOT_HALF} 0.0015" '
        f'rgba="{PAINT_RGBA[0]} {PAINT_RGBA[1]} {PAINT_RGBA[2]} 0" contype="0" conaffinity="0"/></body>'
        for i in range(n_dots))
    jr = JOINT_RANGES
    wall_t = 0.05
    rail_xml = _rail_xml()
    return f"""
<mujoco model="car_painting_cell">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 0" timestep="0.01"/>
  <size memory="400M"/>
  <statistic extent="8" center="0 0 1"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.65 0.65 0.65" specular="0.15 0.15 0.15"/>
    <map znear="0.004" zfar="5"/>
  </visual>
  <asset>
    <texture name="floortex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.30 0.33 0.36" rgb2="0.36 0.39 0.42"/>
    <material name="floor" texture="floortex" texrepeat="10 8" reflectance="0.08"/>
    <mesh name="cabin" vertex="{_cabin_vertices()}"/>
    <mesh name="cone" vertex="{_cone_vertices()}"/>
  </asset>
  <default>
    <default class="robot">
      <geom contype="1" conaffinity="1" margin="0.02" rgba="{ROBOT_RGBA}"/>
    </default>
    <default class="static">
      <geom contype="2" conaffinity="1"/>
    </default>
  </default>

  <contact>
    <exclude body1="base" body2="shoulder"/>
    <exclude body1="lift" body2="upper"/>
    <exclude body1="shoulder" body2="fore"/>
    <exclude body1="upper" body2="wrist1"/>
    <exclude body1="fore" body2="wrist2"/>
    <exclude body1="wrist1" body2="tool"/>
    <exclude body1="fore" body2="tool"/>
    <exclude body1="upper" body2="wrist2"/>
  </contact>

  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <light pos="4 -3 4" dir="-0.6 0.5 -0.7" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <light pos="-4 3 4" dir="0.6 -0.5 -0.7" diffuse="0.30 0.30 0.30" castshadow="false"/>

    <body name="look_target" pos="0 0 0.8"/>
    <camera name="overview" mode="targetbody" target="look_target" pos="7.5 -8.0 5.5"/>
    <camera name="overview_front" mode="targetbody" target="look_target" pos="9.0 5.0 4.5"/>
    <camera name="top_view" mode="targetbody" target="look_target" pos="0.01 0 11"/>
    <camera name="side_view" mode="targetbody" target="look_target" pos="0.01 -9 1.8"/>

    <!-- ===== booth ===== -->
    <geom name="floor" type="plane" size="{BOOTH_X} {BOOTH_Y} 0.1" material="floor" contype="2" conaffinity="0"/>
    <geom name="wall_n" class="static" type="box" pos="0 {BOOTH_Y} {BOOTH_H/2}" size="{BOOTH_X} {wall_t} {BOOTH_H/2}" rgba="0.6 0.75 0.9 0.10"/>
    <geom name="wall_s" class="static" type="box" pos="0 {-BOOTH_Y} {BOOTH_H/2}" size="{BOOTH_X} {wall_t} {BOOTH_H/2}" rgba="0.6 0.75 0.9 0.10"/>
    <geom name="wall_e" class="static" type="box" pos="{BOOTH_X} 0 {BOOTH_H/2}" size="{wall_t} {BOOTH_Y} {BOOTH_H/2}" rgba="0.6 0.75 0.9 0.10"/>
    <geom name="wall_w" class="static" type="box" pos="{-BOOTH_X} 0 {BOOTH_H/2}" size="{wall_t} {BOOTH_Y} {BOOTH_H/2}" rgba="0.6 0.75 0.9 0.10"/>
    <geom name="ceiling" class="static" type="box" pos="0 0 {BOOTH_H}" size="{BOOTH_X} {BOOTH_Y} {wall_t}" rgba="0.9 0.9 0.9 0.06"/>
    <!-- steel frame posts / rails (visual) -->
    <geom type="box" pos="{BOOTH_X} {BOOTH_Y} {BOOTH_H/2}" size="0.06 0.06 {BOOTH_H/2}" rgba="0.25 0.28 0.32 0.35" contype="0" conaffinity="0"/>
    <geom type="box" pos="{-BOOTH_X} {BOOTH_Y} {BOOTH_H/2}" size="0.06 0.06 {BOOTH_H/2}" rgba="0.25 0.28 0.32 0.35" contype="0" conaffinity="0"/>
    <geom type="box" pos="{BOOTH_X} {-BOOTH_Y} {BOOTH_H/2}" size="0.06 0.06 {BOOTH_H/2}" rgba="0.25 0.28 0.32 0.35" contype="0" conaffinity="0"/>
    <geom type="box" pos="{-BOOTH_X} {-BOOTH_Y} {BOOTH_H/2}" size="0.06 0.06 {BOOTH_H/2}" rgba="0.25 0.28 0.32 0.35" contype="0" conaffinity="0"/>
    <!-- conveyor skid under the car + paint supply tank (visual) -->
    <geom type="box" pos="0 0.55 0.02" size="3.4 0.08 0.02" rgba="0.9 0.8 0.1 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0 -0.55 0.02" size="3.4 0.08 0.02" rgba="0.9 0.8 0.1 1" contype="0" conaffinity="0"/>
    <geom type="cylinder" pos="{-BOOTH_X+0.7} {BOOTH_Y-0.7} 0.5" size="0.35 0.5" rgba="0.75 0.1 0.12 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="{BOOTH_X-0.6} {BOOTH_Y-0.5} 0.9" size="0.35 0.25 0.9" rgba="0.2 0.35 0.55 1" contype="0" conaffinity="0"/>

    <!-- ===== car body (primer grey until painted) ===== -->
    <geom name="car_body" class="static" type="box" pos="0 0 {(BODY_Z0+BODY_Z1)/2}"
          size="{CAR_L/2} {CAR_W/2} {(BODY_Z1-BODY_Z0)/2}" rgba="{PRIMER_RGBA}"/>
    <geom name="car_cabin" class="static" type="mesh" mesh="cabin" rgba="{PRIMER_RGBA}"/>
    <geom name="car_wheel_fl" class="static" type="cylinder" euler="1.5708 0 0" pos="{WHEEL_X} {WHEEL_Y} {WHEEL_R}" size="{WHEEL_R} {WHEEL_HL}" rgba="0.08 0.08 0.08 1"/>
    <geom name="car_wheel_fr" class="static" type="cylinder" euler="1.5708 0 0" pos="{WHEEL_X} {-WHEEL_Y} {WHEEL_R}" size="{WHEEL_R} {WHEEL_HL}" rgba="0.08 0.08 0.08 1"/>
    <geom name="car_wheel_rl" class="static" type="cylinder" euler="1.5708 0 0" pos="{-WHEEL_X} {WHEEL_Y} {WHEEL_R}" size="{WHEEL_R} {WHEEL_HL}" rgba="0.08 0.08 0.08 1"/>
    <geom name="car_wheel_rr" class="static" type="cylinder" euler="1.5708 0 0" pos="{-WHEEL_X} {-WHEEL_Y} {WHEEL_R}" size="{WHEEL_R} {WHEEL_HL}" rgba="0.08 0.08 0.08 1"/>
    <!-- windows (visual only, slightly proud of the greenhouse) -->
    <geom type="box" pos="0 {CABIN_HALF_W+0.008} 1.27" size="0.62 0.002 0.2" rgba="0.1 0.15 0.2 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0 {-CABIN_HALF_W-0.008} 1.27" size="0.62 0.002 0.2" rgba="0.1 0.15 0.2 1" contype="0" conaffinity="0"/>

    <geom type="box" pos="0.9799 0 1.2784" euler="0 -0.606 0" size="0.002 0.70 0.33" rgba="0.1 0.15 0.2 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="-0.9799 0 1.2784" euler="0 0.606 0" size="0.002 0.70 0.33" rgba="0.1 0.15 0.2 1" contype="0" conaffinity="0"/>

    <!-- ===== paint patches (allocated up-front, revealed as the gun passes) ===== -->
{dots}

{rail_xml}
    <!-- ===== mobile painting robot: planar base (x,y,yaw) + lift + 6R arm + spray gun ===== -->
    <body name="base_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <joint name="jx" type="slide" axis="1 0 0" range="-4.6 4.6"/>
      <body name="base_y">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="jy" type="slide" axis="0 1 0" range="-3.4 3.4"/>
        <body name="base">
          <joint name="jyaw" type="hinge" axis="0 0 1" limited="false"/>
          <camera name="follow_robot" mode="trackcom" pos="-2.2 -2.2 2.2" xyaxes="0.707 -0.707 0 0.35 0.35 0.87"/>
          <geom class="robot" name="chassis" type="box" pos="0 0 0.20" size="{BASE_HALF[0]} {BASE_HALF[1]} 0.10" rgba="0.25 0.27 0.30 1" group="3"/>
          <geom class="robot" name="mast" type="box" pos="-0.25 0 1.0" size="0.07 0.10 0.70" rgba="0.55 0.57 0.60 1" group="3"/>
          <geom name="v_truck" type="box" pos="0 0 0.20" size="0.40 0.50 0.095" rgba="0.30 0.32 0.35 1" contype="0" conaffinity="0"/>
          <geom name="v_truck_top" type="box" pos="0 0 0.298" size="0.43 0.53 0.010" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
          <geom name="v_trim_l" type="box" pos="0 0.506 0.20" size="0.40 0.006 0.07" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_trim_r" type="box" pos="0 -0.506 0.20" size="0.40 0.006 0.07" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_a" type="box" pos="0.28 0.4 0.05" size="0.12 0.10 0.05" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_cap_a" type="box" pos="0.28 0.4 0.105" size="0.10 0.085 0.012" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_b" type="box" pos="0.28 -0.4 0.05" size="0.12 0.10 0.05" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_cap_b" type="box" pos="0.28 -0.4 0.105" size="0.10 0.085 0.012" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_c" type="box" pos="-0.28 0.4 0.05" size="0.12 0.10 0.05" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_cap_c" type="box" pos="-0.28 0.4 0.105" size="0.10 0.085 0.012" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_d" type="box" pos="-0.28 -0.4 0.05" size="0.12 0.10 0.05" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_shoe_cap_d" type="box" pos="-0.28 -0.4 0.105" size="0.10 0.085 0.012" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
          <geom name="v_plinth" type="box" pos="-0.25 0 0.345" size="0.17 0.21 0.04" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_plinth_b" type="box" pos="-0.25 0 0.390" size="0.13 0.17 0.008" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
          <geom name="v_mast" type="box" pos="-0.25 0 1.0" size="0.072 0.105 0.70" rgba="0.93 0.93 0.91 1" contype="0" conaffinity="0"/>
          <geom name="v_mast_stripe" type="box" pos="-0.25 0 1.0" size="0.074 0.022 0.70" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
          <geom name="v_rail_l" type="box" pos="-0.172 0.07 1.0" size="0.008 0.012 0.68" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
          <geom name="v_rail_r" type="box" pos="-0.172 -0.07 1.0" size="0.008 0.012 0.68" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
          <geom name="v_mast_cap" type="box" pos="-0.25 0 1.715" size="0.08 0.11 0.012" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <geom name="v_beacon" type="cylinder" pos="0.30 0.42 0.37" size="0.028 0.05" rgba="0.10 0.45 0.95 1" contype="0" conaffinity="0"/>
          <geom name="v_beacon_cap" type="cylinder" pos="0.30 0.42 0.425" size="0.032 0.007" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
          <body name="lift" pos="-0.10 0 0.55">
            <joint name="jlift" type="slide" axis="0 0 1" range="0 {LIFT_MAX}"/>
            <geom class="robot" name="carriage" type="box" size="0.10 0.14 0.10" rgba="0.55 0.57 0.60 1" group="3"/>
            <geom name="v_carriage" type="box" size="0.10 0.14 0.10" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
            <geom name="v_car_plate" type="box" pos="0.07 0 0.12" size="0.09 0.11 0.09" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
            <body name="shoulder" pos="0.22 0 0.18">
              <joint name="j1" type="hinge" axis="0 0 1" range="{jr['j1'][0]} {jr['j1'][1]}"/>
              <geom class="robot" name="g_shoulder" type="cylinder" size="0.13 0.07" pos="0 0 0.02" group="3"/>
              <geom name="v_j1" type="cylinder" size="0.13 0.07" pos="0 0 0.02" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
              <geom name="v_j1ring" type="cylinder" size="0.135 0.012" pos="0 0 0.088" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
              <body name="upper" pos="0 0 0.12">
                <joint name="j2" type="hinge" axis="0 1 0" range="{jr['j2'][0]} {jr['j2'][1]}"/>
                <geom class="robot" name="g_upper" type="capsule" fromto="0 0 0 0 0 {L_UPPER}" size="0.085" group="3"/>
                <geom name="v_j2" type="cylinder" euler="1.5708 0 0" size="0.125 0.115" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                <geom name="v_j2cap" type="cylinder" euler="1.5708 0 0" pos="0 0.118 0" size="0.07 0.01" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                <geom name="v_j2cap2" type="cylinder" euler="1.5708 0 0" pos="0 -0.118 0" size="0.07 0.01" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                <geom name="v_upper" type="capsule" fromto="0 0 0.05 0 0 1.06" size="0.092" rgba="0.93 0.93 0.91 1" contype="0" conaffinity="0"/>
                <geom name="v_upper_band" type="cylinder" pos="0 0 0.55" size="0.097 0.016" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
                <geom name="v_upper_motor" type="box" pos="-0.13 0 0.10" size="0.075 0.075 0.10" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                <geom name="v_upper_hose" type="capsule" fromto="0.02 0.097 0.20 0.02 0.097 1.00" size="0.011" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>
                <body name="fore" pos="0 0 {L_UPPER}">
                  <joint name="j3" type="hinge" axis="0 1 0" range="{jr['j3'][0]} {jr['j3'][1]}"/>
                  <geom class="robot" name="g_elbow" type="sphere" size="0.10" group="3"/>
                  <geom class="robot" name="g_fore" type="capsule" fromto="0 0 0 0 0 {L_FORE}" size="0.07" group="3"/>
                  <geom name="v_j3" type="cylinder" euler="1.5708 0 0" size="0.105 0.105" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                  <geom name="v_j3cap" type="cylinder" euler="1.5708 0 0" pos="0 0.108 0" size="0.06 0.01" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                  <geom name="v_j3cap2" type="cylinder" euler="1.5708 0 0" pos="0 -0.108 0" size="0.06 0.01" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                  <geom name="v_fore" type="capsule" fromto="0 0 0.05 0 0 0.96" size="0.072" rgba="0.93 0.93 0.91 1" contype="0" conaffinity="0"/>
                  <geom name="v_fore_band" type="cylinder" pos="0 0 0.50" size="0.077 0.014" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
                  <geom name="v_fore_motor" type="box" pos="-0.11 0 0.02" size="0.06 0.06 0.08" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                  <geom name="v_fore_hose" type="capsule" fromto="0.02 0.085 0.12 0.02 0.085 0.98" size="0.010" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>
                  <body name="wrist1" pos="0 0 {L_FORE}">
                    <joint name="j4" type="hinge" axis="0 0 1" range="{jr['j4'][0]} {jr['j4'][1]}"/>
                    <geom class="robot" name="g_w1" type="capsule" fromto="0 0 0 0 0 {L_W1}" size="0.055" group="3"/>
                    <geom name="v_j4" type="cylinder" size="0.062 0.045" pos="0 0 0.03" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                    <geom name="v_j4ring" type="cylinder" size="0.064 0.008" pos="0 0 0.075" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
                    <geom name="v_w1" type="capsule" fromto="0 0 0.0 0 0 0.12" size="0.050" rgba="0.93 0.93 0.91 1" contype="0" conaffinity="0"/>
                    <body name="wrist2" pos="0 0 {L_W1}">
                      <joint name="j5" type="hinge" axis="0 1 0" range="{jr['j5'][0]} {jr['j5'][1]}"/>
                      <geom class="robot" name="g_w2" type="capsule" fromto="0 0 0 0 0 {L_W2}" size="0.05" group="3"/>
                      <geom name="v_j5" type="cylinder" euler="1.5708 0 0" size="0.058 0.062" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                      <geom name="v_j5cap" type="cylinder" euler="1.5708 0 0" pos="0 0.064 0" size="0.04 0.008" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                      <geom name="v_j5cap2" type="cylinder" euler="1.5708 0 0" pos="0 -0.064 0" size="0.04 0.008" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                      <geom name="v_w2" type="capsule" fromto="0 0 0.0 0 0 0.10" size="0.046" rgba="0.93 0.93 0.91 1" contype="0" conaffinity="0"/>
                      <body name="tool" pos="0 0 {L_W2}">
                        <joint name="j6" type="hinge" axis="0 0 1" range="{jr['j6'][0]} {jr['j6'][1]}"/>
                        <geom class="robot" name="g_gun" type="cylinder" fromto="0 0 0 0 0 {L_GUN}" size="0.03" rgba="0.15 0.15 0.17 1" group="3"/>
                        <geom class="robot" name="g_gunbody" type="box" pos="0 0 0.06" size="0.05 0.03 0.06" rgba="0.15 0.15 0.17 1" group="3"/>
                        <geom name="v_j6" type="cylinder" size="0.05 0.012" pos="0 0 0.008" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                        <geom name="v_atom_body" type="cylinder" fromto="0 0 0.02 0 0 0.17" size="0.042" rgba="0.90 0.90 0.88 1" contype="0" conaffinity="0"/>
                        <geom name="v_atom_ring" type="cylinder" pos="0 0 0.10" size="0.046 0.012" rgba="0.95 0.42 0.05 1" contype="0" conaffinity="0"/>
                        <geom name="v_atom_neck" type="cylinder" fromto="0 0 0.17 0 0 0.225" size="0.026" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
                        <geom name="v_bell" type="ellipsoid" pos="0 0 0.235" size="0.068 0.068 0.017" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>
                        <geom name="v_bell_core" type="cylinder" pos="0 0 0.2505" size="0.024 0.0035" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>
                        <geom name="v_paint_line" type="capsule" fromto="0.044 0 0.03 0.044 0 0.17" size="0.007" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>
                        <camera name="gun_cam" mode="fixed" pos="0.13 0 0.10" euler="3.14159 0 0" fovy="70"/>
                        <site name="nozzle" pos="0 0 {L_GUN}" size="0.012" rgba="1 1 0 0"/>
                        <geom name="spray" type="mesh" mesh="cone" pos="0 0 {L_GUN}" rgba="{PAINT_RGBA[0]} {PAINT_RGBA[1]} {PAINT_RGBA[2]} 0" contype="0" conaffinity="0"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
