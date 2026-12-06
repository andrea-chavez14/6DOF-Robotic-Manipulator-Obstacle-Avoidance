# UR5e Robot — 6-DOF Obstacle Avoidance (MECH 5390)

**Final project | Modern Robotics | UTEP | Fall 2026**

This project compares two velocity controllers for a simplified **six-joint UR5e kinematic model**. Both controllers try to follow the **same desired straight-line 3D tool trajectory**, from point A to point B. A sphere is placed near the robot arm.

- **Basic controller:** tracks the tool position with a Jacobian pseudoinverse, but does not check collisions.
- **Designed controller:** uses the same trajectory and adds an avoidance motion in the **null space** of a 3×6 position Jacobian. This allows the arm to change its posture while tracking tool position.

The robot's forward kinematics, Jacobian, collision-distance calculations, pseudoinverse controller, and null-space controller are **implemented using NumPy**. No ROS/ROS2 and no robotics-control library functions are used. **Matplotlib is the 3D kinematic visualization/simulation**, not a full physics engine. The code should be run in Ubuntu / WSL2.

> This is a numerical demonstration of the selected scenario. It does not prove universal obstacle avoidance, physical robot safety, or exact dynamics.

## Results from the included example

| Measurement | Basic | Designed |
|---|---:|---:|
| Minimum link clearance (dense sampled) | **−10.1 mm** (collision) | **+36.9 mm** (clear) |
| Maximum tool-position tracking error | 0.5 mm | 2.2 mm |
| Final tool-position tracking error | 0.2 mm | 0.4 mm |

The simplified links are capsules of 20 mm radius and the obstacle is a sphere of 75 mm radius. The target safety clearance is **15 mm**. The full path is sampled at 0.025 s steps, with 5 additional clearance checks between consecutive stored configurations. Continuous-time clearance is **not** mathematically guaranteed.

![3D robot comparison](results/trajectory_comparison.png)

![Clearance comparison](results/clearance_comparison.png)

[Watch the side-by-side animation (MP4)](results/robot_comparison.mp4) · [Open GIF](results/robot_comparison.gif)

### Where the basic controller collides

The end-effector does NOT intersect the sphere. The collision is between the simplified **robot link capsule and the sphere**. At `t = 2.90 s`, link 5 (and the adjacent sixth segment at their shared closest point) reaches a signed clearance of about **−10.1 mm** for Basic and **+51.3 mm** for Designed. Note: **+36.9 mm** is the minimum clearance for the designed controller over the entire simulation, at another instant.

![Close-up of modeled collision at 2.90 seconds](results/collision_explained.png)

[Watch the close-up GIF](results/collision_closeup.gif). The lower panels are cross-sections of the precise closest-point distance test used by the model; the orange circle represents the 75 mm obstacle, and the smaller circle the 20 mm link capsule radius. Negative clearance means the two simplified geometries overlap.

Generate this additional explanatory graphic with `python explain_collision.py` after installing the Python dependencies; it **does not modify the controllers**.


## Quick installation: Windows with WSL2 + Ubuntu

1. Install WSL2 with Ubuntu, if needed. From Windows PowerShell: `wsl --install -d Ubuntu` (the current Ubuntu distro name may vary). Restart when prompted.
2. Download/unzip this repository into your Ubuntu home folder, or clone it using Git.
3. Open **Ubuntu** and go to the folder with `main.py`:

   ```bash
   cd ~/ur5_6dof_project
   ```

   (Change this folder name if you put it somewhere else.)

4. Create and activate a Python environment:

   ```bash
   sudo apt update
   sudo apt install -y python3 python3-venv python3-pip
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   To create MP4 in addition to GIF, optionally run `sudo apt install -y ffmpeg`.

5. Verify the Jacobian and run the project:

   ```bash
   python verify.py
   python main.py
   ```

6. The plots, results.json, GIF and (if FFmpeg is installed) MP4 will appear in `results/`. Open the folder from Ubuntu on Windows with:

   ```bash
   explorer.exe results
   ```

**For repeat runs**: `cd ~/ur5_6dof_project`, `source .venv/bin/activate`, `python main.py`.

## Project files

| File | What it does |
|---|---|
| `robot.py` | UR5e DH transforms, forward kinematics, position Jacobian, link clearance, clearance gradient |
| `controllers.py` | Shared straight-line trajectory, basic control, null-space avoidance, simulation loop |
| `main.py` | Runs both controllers, writes results, calls visualization |
| `visualization.py` | 3D plots, tracking error, clearance plot, animated GIF/optional MP4 |
| `verify.py` | Checks the analytical Jacobian numerically at 30 random configurations |
| `requirements.txt` | Python packages |
| `results/` | Ready-to-view media and numerical results |
| `index.html` | Static GitHub Pages homepage |

## Mathematics and connection to class

### 1. Forward kinematics

The ideal UR5e uses six standard Denavit–Hartenberg transformations:

\[
T_0^6(q) = A_1(q_1) A_2(q_2) \cdots A_6(q_6).
\]

Each `A_i` is a 4×4 homogeneous transform using joint angle `q_i`, link length `a_i`, offset `d_i`, and twist `alpha_i`. The tool position is the last column of `T_0^6`. We use the nominal **UR5e** DH dimensions from the Universal Robots manufacturer page (not calibrated per-robot values): https://www.universal-robots.com/developer/hardware-and-motion/robot-motion-dh-parameters/

| Joint | a (m) | d (m) | alpha (rad) |
|---|---:|---:|---:|
| 1 | 0 | 0.1625 | π/2 |
| 2 | −0.425 | 0 | 0 |
| 3 | −0.3922 | 0 | 0 |
| 4 | 0 | 0.1333 | π/2 |
| 5 | 0 | 0.0997 | −π/2 |
| 6 | 0 | 0.0996 | 0 |

### 2. Position Jacobian (3 × 6)

For a revolute joint, the velocity column for the tool point is:

\[
J_i = z_{i-1} \times (p_e - p_{i-1}).
\]

Here `z` is a joint axis and `p_e` is the end-effector position. The Jacobian connects joint angular velocity to Cartesian tool velocity:

\[
\dot p = J(q)\dot q.
\]

We control the tool's **three position coordinates only**. We do not constrain its orientation, leaving up to three redundant joint directions (when `J` is full rank).

### 3. Same desired trajectory for both controllers

We interpolate from A to B using cubic scaling, which starts and ends with zero desired velocity:

\[
s=t/T,\qquad h(s)=3s^2-2s^3, \qquad p_d(t)=A+h(s)(B-A).
\]

The desired velocity is the time derivative of that equation, and the position error is `e = p_d - p`.

### 4. Basic controller

\[
\dot q_{basic}=J^+ (\dot p_d + K_p e),\quad
J^+ = J^T(JJ^T+\lambda^2 I)^{-1}.
\]

We calculate the damped pseudoinverse with NumPy. It maps desired tool velocity into joint velocities. There is no obstacle term, so a robot link can intersect the sphere even when tool-position tracking is good.

### 5. Designed null-space controller

\[
\dot q_{designed}=J^+(\dot p_d+K_p e)
+ (I-J^+J)\,b.
\]

If clearance `c` is smaller than the influence distance, the secondary task is:

\[
b=k_a\max(0,d_{influence}-c)\,\nabla_q c.
\]

The term `I - J+ J` approximately projects the avoidance direction into joint motion that does not affect end-effector position. Because we use **damping** and a discrete velocity limit, this is an *approximate* null-space projector; the designed controller can have a slightly larger tracking error.

### 6. Collision model

Every link is represented as a line segment with an assumed 20 mm radius (capsule); the obstacle is a sphere. Find the nearest point on each segment to the sphere center, and compute:

\[
c=\min_i(\text{distance(center, link }i)) - r_{sphere} - r_{link}.
\]

Negative clearance indicates collision in this simplified model. The gradient `∇q c` is estimated with central finite differences (basic numerical derivatives). Joint angles are updated with forward Euler: `q_next = q + dt*q_dot`.

## Verification

Run `python verify.py`. It compares the analytical 3×6 position Jacobian against a central finite difference of forward kinematics at 30 random configurations. In the included test environment, the worst absolute difference was about `1.0e-10`. The test also checks that the clearance calculation returns a finite number.

## Limitations (important)

- Matplotlib provides a **kinematic 3D simulation**, not MuJoCo or a physics/dynamics simulation; we do not include torques, inertia, force control or contacts.
- The UR5e is an ideal DH approximation; the illustrated links are **segments between DH frame origins**, not exact CAD geometry. The model ignores joints' physical geometry, self-collision, ground collision, and calibrated link dimensions.
- The model does not enforce physical joint position limits, acceleration limits, or real hardware safety. We only clip speeds.
- The avoidance result is verified for a **selected single sphere and start/end configurations**; alternate settings may cause collision or fail tracking.
- Only tool XYZ position is controlled, not orientation. Damped null-space projection does not preserve tracking exactly.
- Clearance is checked at many discrete configurations, including interpolated samples, but **not continuously in time**.

## Project conclusion

The basic controller tracked the end-effector path accurately but allowed an arm link to intersect the obstacle. The designed controller improved link clearance by using redundant joint motion while following the same desired tool trajectory, with a small increase in tracking error. The example shows how forward kinematics, Jacobians, feedback, damping, and null-space projection connect in a practical numerical simulation.

**Reference:** Dr. Kim's MECH 5390 lecture topics include velocity kinematics / Jacobians, inverse kinematics and singularity avoidance, and trajectory design. Null-space collision avoidance and capsule distance calculations are added implementation methods motivated by these concepts. They are not claimed as exact lecture equations.
