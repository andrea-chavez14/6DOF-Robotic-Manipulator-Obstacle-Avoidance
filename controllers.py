
"""Basic controller and obstacle avoidance controller.

Both controllers move the robot from point A to point B.
The basic one only follows the desired trajectory.
The designed one also tries to avoid the obstacle.
"""

import numpy as np
from robot import forward, jacobian, clearance, clearance_gradient


# ROBOT AND OBSTACLE SETUP

# Our robot has 6 joints, but we only control its XYZ position.
# This gives us extra joint motion to avoid the obstacle.
# We are not controlling the orientation of the robot.

# Initial and final joint angles in degrees, converted to radians.
Q_START = np.deg2rad([20, -85, 115, -80, -75, 25])
Q_GOAL = np.deg2rad([85, -75, 120, -35, -40, 80])

# Position and size of the spherical obstacle in meters.
OBSTACLE = np.array([-0.164, -0.403, 0.333])
OBSTACLE_RADIUS = 0.075

# We use a simple thickness for the robot links.
# The safety clearance is the minimum distance we want to keep.
LINK_RADIUS = 0.020
MIN_SAFE_CLEARANCE = 0.015


# SIMULATION PARAMETERS

# Both controllers use the same simulation time and tracking gain.
TOTAL_TIME = 6.0
DT = 0.025
KP = 3.0

# Damping helps with the Jacobian calculation near singularities.
DAMPING = 0.03

# Maximum speed allowed for each robot joint in rad/s.
MAX_JOINT_SPEED = 1.5

# These values control when and how strongly the robot avoids the sphere.
AVOIDANCE_DISTANCE = 0.13
AVOIDANCE_GAIN = 70.0

# Calculate the initial and final end-effector positions.
# We use forward kinematics to find points A and B.
POINT_A = forward(Q_START)[0][-1]
POINT_B = forward(Q_GOAL)[0][-1]


# DESIRED TRAJECTORY

def desired_trajectory(t):
    """Calculate the position and velocity we want at time t."""

    # Convert the current time into a value between 0 and 1.
    s = np.clip(t / TOTAL_TIME, 0, 1)

    # Cubic time scaling makes the motion start and end smoothly.
    # The robot follows a straight line from A to B.
    h = 3 * s**2 - 2 * s**3
    h_dot = (6 * s - 6 * s**2) / TOTAL_TIME

    # Return desired position and desired velocity.
    return POINT_A + h * (POINT_B - POINT_A), h_dot * (POINT_B - POINT_A)


# CONTROLLER SIMULATION

def simulate(avoid=False):
    """Run the controller and save the simulation information."""

    # Start the robot at its initial joint configuration.
    q = Q_START.copy()

    # Create all the time steps for our simulation.
    times = np.arange(0, TOTAL_TIME + DT / 2, DT)

    # Lists to save positions, joint angles, clearances, and errors.
    q_history, actual, desired, clearances, errors = [], [], [], [], []

    for t in times:

        # Find where the end-effector should be at this time.
        x_d, v_d = desired_trajectory(t)

        # Calculate the actual position using forward kinematics.
        x = forward(q)[0][-1]

        # Tracking error is the difference between desired and actual position.
        error = x_d - x

        # The Jacobian relates joint velocities to end-effector velocity.
        # It is a 3x6 matrix because we only control XYZ position.
        J = jacobian(q)

        # Calculate the damped Jacobian pseudoinverse.
        # Damping helps avoid problems when the Jacobian is near singular.
        J_plus = J.T @ np.linalg.solve(
            J @ J.T + DAMPING**2 * np.eye(3),
            np.eye(3)
        )

        # BASIC CONTROLLER
        # Calculate joint velocities to follow the desired trajectory.
        # This controller does not consider the obstacle.
        q_dot = J_plus @ (v_d + KP * error)

        # DESIGNED CONTROLLER
        # When avoid=True, we add obstacle avoidance to the basic controller.
        if avoid:

            # Calculate the closest distance between robot links and the sphere.
            c = clearance(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS)

            # Only activate avoidance when the robot is close to the obstacle.
            if c < AVOIDANCE_DISTANCE:

                # The gradient tells us how joint motion changes the clearance.
                gradient = clearance_gradient(
                    q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS
                )

                # Project the avoidance motion into the robot's null space.
                # This helps change the arm position without moving the tool much.
                # With damping, this projection is only approximate.
                null_projector = np.eye(6) - J_plus @ J

                # Calculate how strongly the robot should move away.
                # The correction becomes stronger when clearance is smaller.
                repulsive = AVOIDANCE_GAIN * (
                    AVOIDANCE_DISTANCE - c
                ) * gradient

                # Add obstacle avoidance to the tracking controller.
                q_dot = q_dot + null_projector @ repulsive

        # JOINT VELOCITY LIMITS

        # Keep joint velocities within the allowed speed range.
        q_dot = np.clip(q_dot, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)

        # SAVE SIMULATION DATA

        # Save these values to compare both controllers later.
        q_history.append(q.copy())
        actual.append(x.copy())
        desired.append(x_d.copy())

        # Save the distance to the obstacle and the tracking error.
        clearances.append(
            clearance(q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS)
        )
        errors.append(np.linalg.norm(error))

        # Update the joint angles using Euler integration.
        # New angle = current angle + velocity * time step.
        q = q + DT * q_dot

    # Convert saved joint positions into a NumPy array.
    q_history = np.array(q_history)

    # Return the data needed for graphs and animations.
    return dict(
        time=times,
        q=q_history,
        actual=np.array(actual),
        desired=np.array(desired),
        clearance=np.array(clearances),
        error=np.array(errors)
    )


# COLLISION CHECK

def dense_min_clearance(history, substeps=5):
    """Check the minimum clearance between simulation frames.

    We check extra positions between saved frames because a collision
    could happen between two time steps.

    This makes our collision check better, but it does not guarantee
    that the robot is always safe in real life.
    """

    # Get the joint angles saved during the simulation.
    q_values = history['q']

    # Start with a very large minimum distance.
    minimum = float('inf')

    # Check the robot configurations between every two saved frames.
    for i in range(len(q_values) - 1):

        # Add extra checks between the two joint configurations.
        for fraction in np.linspace(0, 1, substeps, endpoint=False):

            # Calculate an intermediate joint configuration.
            q = (1 - fraction) * q_values[i] + fraction * q_values[i+1]

            # Calculate how close the robot is to the obstacle.
            c = clearance(
                q, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS
            )

            # Save the smallest clearance found.
            minimum = min(minimum, c)

    # Also check the final robot configuration.
    minimum = min(
        minimum,
        clearance(
            q_values[-1], OBSTACLE,
            OBSTACLE_RADIUS, LINK_RADIUS
        )
    )

    # Return the minimum clearance for this simulation.
    return minimum
