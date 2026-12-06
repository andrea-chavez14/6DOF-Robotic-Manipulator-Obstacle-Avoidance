"""Two controllers for the same A-to-B position task.

The basic controller knows only about trajectory error. The designed controller
adds joint motion in the (approximately) redundant directions of the Jacobian
so that the arm can change shape while tracking the same desired tool path.
"""
import numpy as np
from robot import forward, jacobian, clearance, clearance_gradient

# Scenario: six revolute joints, end-effector position (x, y, z) tracked.
# End-effector orientation is deliberately NOT controlled: 6 joints - 3 position
# coordinates = 3 redundant degrees of freedom at full rank.
Q_START = np.deg2rad([20, -85, 115, -80, -75, 25])
Q_GOAL = np.deg2rad([85, -75, 120, -35, -40, 80])
OBSTACLE = np.array([-0.164, -0.403, 0.333])  # sphere center, meters
OBSTACLE_RADIUS = 0.075
LINK_RADIUS = 0.020  # simplified capsule thickness
MIN_SAFE_CLEARANCE = 0.015

# Same trajectory definition and tracking gains for both controllers.
TOTAL_TIME = 6.0
DT = 0.025
KP = 3.0
DAMPING = 0.03  # avoids unstable matrix inverse near singularity
MAX_JOINT_SPEED = 1.5  # rad/s
AVOIDANCE_DISTANCE = 0.13  # begin reshaping arm this close to the sphere
AVOIDANCE_GAIN = 70.0

POINT_A = forward(Q_START)[0][-1]
POINT_B = forward(Q_GOAL)[0][-1]


def desired_trajectory(t):
    """Smooth straight-line motion, with zero desired velocity at each end."""
    s = np.clip(t / TOTAL_TIME, 0, 1)
    h = 3 * s**2 - 2 * s**3  # cubic time scaling from class trajectory ideas
    h_dot = (6 * s - 6 * s**2) / TOTAL_TIME
    return POINT_A + h * (POINT_B - POINT_A), h_dot * (POINT_B - POINT_A)


def simulate(avoid=False):
    """Run one velocity controller and record information for the plots."""
    q = Q_START.copy()
    times = np.arange(0, TOTAL_TIME + DT / 2, DT)
    q_history, actual, desired, clearances, errors = [], [], [], [], []

    for t in times:
        # Desired position x_d and feed-forward velocity xdot_d.
        x_d, v_d = desired_trajectory(t)
        x = forward(q)[0][-1]
        error = x_d - x
        J = jacobian(q)  # 3x6 because we track only position

        # Damped pseudoinverse: J+ = J.T (J J.T + lambda^2 I)^(-1)
        J_plus = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(3), np.eye(3))

        # Primary task (both controllers): follow the same trajectory.
        q_dot = J_plus @ (v_d + KP * error)

        if avoid:
            # Secondary task: move the robot links away from the obstacle.
            c = clearance(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS)
            if c < AVOIDANCE_DISTANCE:
                gradient = clearance_gradient(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS)
                null_projector = np.eye(6) - J_plus @ J
                repulsive = AVOIDANCE_GAIN * (AVOIDANCE_DISTANCE - c) * gradient
                q_dot = q_dot + null_projector @ repulsive

        # Keep joint velocities bounded, then integrate by forward Euler.
        q_dot = np.clip(q_dot, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)
        q_history.append(q.copy())
        actual.append(x.copy())
        desired.append(x_d.copy())
        clearances.append(clearance(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS))
        errors.append(np.linalg.norm(error))
        q = q + DT * q_dot

    q_history = np.array(q_history)
    return dict(time=times, q=q_history, actual=np.array(actual),
                desired=np.array(desired), clearance=np.array(clearances),
                error=np.array(errors))


def dense_min_clearance(history, substeps=5):
    """Check additional angles BETWEEN saved frames, not just frame endpoints.

    This provides denser numerical evidence. It is not a continuous-time
    mathematical guarantee or a complete dynamics / self-collision check.
    """
    q_values = history['q']
    minimum = float('inf')
    for i in range(len(q_values) - 1):
        for fraction in np.linspace(0, 1, substeps, endpoint=False):
            q = (1 - fraction) * q_values[i] + fraction * q_values[i+1]
            c = clearance(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS)
            minimum = min(minimum, c)
    minimum = min(minimum, clearance(q_values[-1], OBSTACLE,
                                    OBSTACLE_RADIUS, LINK_RADIUS))
    return minimum
