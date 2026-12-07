# 6-DOF Robotic Manipulator | Trajectory Tracking & Obstacle Avoidance

**MECH 5390 — Modern Robotics · Final Project · Fall 2026**

A Python simulation of a six-joint robotic manipulator based on an ideal UR5e kinematic model. The goal is to move the end-effector from **Point A to Point B** along the same desired 3D trajectory, while comparing two different controllers:

- **Basic controller:** follows the desired end-effector position without checking for obstacles.
- **Designed controller:** uses an additional null-space motion to keep the robot links away from a sphere.

**[View the project homepage and demonstrations](https://andrea-chavez14.github.io/6DOF-Robotic-Manipulator-Obstacle-Avoidance/)**

---

## 1. Robot demonstration

The GIF below shows **both controllers running the same task**. The basic controller can collide with the sphere, while the designed controller changes the arm's configuration to maintain clearance.

![Side-by-side 3D animation comparing basic and designed controllers](robot_comparison.gif)

[Open the animation (GIF)](robot_comparison.gif) · [Open the video (MP4)](robot_comparison.mp4)

> **Important:** The collision measured here is between a *robot link* and the sphere, not necessarily between the end-effector and the sphere. The robot is modeled with simplified link geometry.

## 2. Simulation results

| Measurement | Basic controller | Designed controller |
|:--|--:|--:|
| **Minimum link clearance** | **−10.1 mm** — collision | **+36.9 mm** — clear |
| Maximum tracking error | 0.51 mm | 2.22 mm |
| Final tracking error | 0.23 mm | 0.42 mm |

The selected safety margin is **15 mm**. For this scenario, the designed controller stays above that margin at the configurations we checked. The basic controller follows the position trajectory closely but allows a link to intersect the sphere.

### Same desired path: basic vs. designed

![3D comparison of desired and actual end-effector trajectories](trajectory_comparison.png)

### Distance to the obstacle over time

![Minimum link clearance for the basic and designed controllers](clearance_comparison.png)

### Tracking error over time

![End-effector tracking error comparison](tracking_error.png)

### Where the basic controller collides

This close-up illustrates the collision detected in the **simplified capsule-to-sphere model**.

![Collision explanation showing link and sphere intersection](collision_explained.png)

[Watch the collision close-up animation](collision_closeup.gif)

---

## 3. How the controllers work

### Forward kinematics and Jacobian

The robot has six revolute joints. We use **Denavit–Hartenberg (DH) transformations** to calculate the location of the arm and end-effector from the joint angles:

$$
T(q) = A_1(q_1) A_2(q_2) \cdots A_6(q_6)
$$

The position Jacobian converts joint angular velocities into end-effector linear velocity:

$$
\dot{p} = J(q)\dot{q}
$$

Only the **X, Y, Z position** is controlled; end-effector orientation is not constrained. This gives the six-joint arm redundant joint directions to use for obstacle avoidance, when the position Jacobian has full rank.

### Same desired trajectory

Both controllers use the same straight line from A to B, with cubic time scaling to start and stop smoothly:

$$
 s = \frac{t}{T}, \qquad h(s)=3s^2-2s^3, \qquad p_d(t)=A+h(s)(B-A)
$$

### Basic controller

The basic controller uses position error and a **damped Jacobian pseudoinverse** to calculate joint speeds:

$$
\dot{q}_{\mathrm{basic}} = J^+\left(\dot{p}_d+K_p(p_d-p)\right)
$$

$$
J^+ = J^T\left(JJ^T+\lambda^2 I\right)^{-1}
$$

It can follow the end-effector path accurately, but **it does not consider collisions**.

### Designed controller

The designed controller starts with the same tracking equation and adds a secondary motion to increase the distance from the obstacle:

$$
\dot{q}_{\mathrm{designed}}
= J^+\left(\dot{p}_d+K_p(p_d-p)\right)
+\left(I-J^+J\right)b
$$

$$
b=k_a\max(0,d_{\mathrm{influence}}-c)\,\nabla_q c
$$

Here, **c** is the minimum clearance, and the gradient tells us how changing joint angles affects that clearance. The term **I − J⁺J** approximately projects avoidance motion into redundant joint directions. It is only approximate because this implementation uses damping.

### Collision detection

Every robot link is represented as a line segment with a small radius (a simplified capsule), and the obstacle is a sphere. The minimum surface-to-surface clearance is:

$$
c = \min_i(d_i) - r_s - r_l
$$

Where:
- **c** = Minimum clearance between the robot and obstacle.
- **d_i** = Shortest distance from the sphere center to robot link i.
- **r_s** = Sphere radius.
- **r_l** = Robot link radius.

- **Positive clearance:** the simplified shapes do not overlap.
- **Negative clearance:** the simplified shapes overlap (modeled collision).

The program also checks extra interpolated configurations between saved frames; this improves numerical detection but does not guarantee safety at every instant.

---

## 4. Project files

| File | Purpose |
|:--|:--|
| `robot.py` | Robot geometry, DH transformations, forward kinematics, Jacobian, and clearance |
| `controllers.py` | Desired trajectory, basic controller, null-space avoidance, and simulation loop |
| `main.py` | Runs both simulations, compares results, and saves outputs |
| `visualization.py` | Creates plots, GIF, and optional MP4 |
| `verify.py` | Checks the Jacobian numerically |
| `explain_collision.py` | Generates the collision explanation graphic |
| `requirements.txt` | Python packages |
| `index.html` | GitHub Pages homepage |
| `*.png`, `*.gif`, `*.mp4`, `results.json` | Example results included in the repository |

## 5. How to run in Ubuntu / WSL2

The project uses **NumPy and Matplotlib** for the calculations and visualization. It does not use ROS/ROS2 or a specialized robotics controller library.

Open Ubuntu in the folder that contains `main.py`. If you cloned the GitHub repository, you can use:

```bash
git clone https://github.com/andrea-chavez14/6DOF-Robotic-Manipulator-Obstacle-Avoidance.git
cd 6DOF-Robotic-Manipulator-Obstacle-Avoidance
```

Install the required packages and create a Python virtual environment:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the model checks and simulations:

```bash
python verify.py
python main.py
```

The generated plots, animation, and numerical results are saved under `results/` when you run the scripts. To also generate MP4 output, install FFmpeg:

```bash
sudo apt install -y ffmpeg
```

## 6. Limitations and conclusion

This is a **kinematic and geometric demonstration**, not a complete physics simulation or a model validated for real robot safety. The links have simplified geometry, the model does not handle self-collision or real joint dynamics, and clearance is checked at discrete configurations rather than continuously.

For the tested scenario, the **basic controller** achieves accurate position tracking but collides with the obstacle. The **designed controller** keeps positive clearance and reaches the goal with a small tracking error. This shows how Jacobians, feedback, and redundant joint motion can be used together for trajectory tracking and obstacle avoidance.

**DH parameter reference:** [Universal Robots — Robot motion DH parameters](https://www.universal-robots.com/developer/hardware-and-motion/robot-motion-dh-parameters/)
