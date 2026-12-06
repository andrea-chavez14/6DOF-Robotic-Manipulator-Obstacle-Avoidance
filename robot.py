
"""UR5e robot model using forward kinematics.

This file calculates the robot positions, Jacobian matrix,
and distances between the robot links and the obstacle.

We use a simplified geometric model, not a real robot simulation.
"""

import numpy as np


# ROBOT DIMENSIONS

# These are the Denavit-Hartenberg (DH) parameters of the UR5e.
# They describe the geometry of the six robot joints.
# A and D are in meters, and ALPHA is in radians.

A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])

D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])

ALPHA = np.array([
    np.pi / 2, 0.0, 0.0,
    np.pi / 2, -np.pi / 2, 0.0
])


# DENAVIT-HARTENBERG TRANSFORMATION

def dh(theta, a, d, alpha):
    """Calculate the transformation matrix for one joint."""

    # Calculate the sine and cosine values of the joint angles.
    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    # This is the standard 4x4 DH transformation matrix.
    # It describes the rotation and position between two frames.
    return np.array([
        [c, -s * ca, s * sa, a * c],
        [s, c * ca, -c * sa, a * s],
        [0, sa, ca, d],
        [0, 0, 0, 1],
    ])


# FORWARD KINEMATICS

def forward(q):
    """Find the positions and joint axes of the robot."""

    # Start with an identity matrix at the robot base.
    T = np.eye(4)

    # Save the base position.
    points = [T[:3, 3].copy()]

    # This list will store the rotation axes of the six joints.
    axes = []

    # Calculate the transformation for each of the six joints.
    for i in range(6):

        # Save the current joint rotation axis (z axis).
        axes.append(T[:3, 2].copy())

        # Multiply by the transformation of the next joint.
        # This gives us its position relative to the robot base.
        T = T @ dh(q[i], A[i], D[i], ALPHA[i])

        # Save the new joint position in XYZ coordinates.
        points.append(T[:3, 3].copy())

    # Return all joint positions and rotation axes.
    return np.array(points), np.array(axes)


# JACOBIAN MATRIX

def jacobian(q):
    """Calculate the Jacobian for end-effector XYZ motion."""

    # Get the current joint positions and axes.
    points, axes = forward(q)

    # The last position is the end-effector.
    end = points[-1]

    # Calculate how each joint affects end-effector velocity.
    # For revolute joints, we use the cross product:
    # J_i = z_i x (p_end - p_i)
    cols = [
        np.cross(axes[i], end - points[i])
        for i in range(6)
    ]

    # Combine the six columns into a 3x6 Jacobian matrix.
    return np.column_stack(cols)


# DISTANCE BETWEEN A POINT AND A ROBOT LINK

def point_segment_distance(point, first, last):
    """Find the shortest distance from a point to a line segment."""

    # Calculate the vector along the robot link.
    line = last - first

    # Calculate its squared length.
    length2 = np.dot(line, line)

    # If the link is almost zero length, use its first point.
    if length2 < 1e-12:
        nearest = first

    else:
        # Find the closest location on the link.
        # Clip keeps this location between the link endpoints.
        fraction = np.clip(
            np.dot(point - first, line) / length2,
            0, 1
        )

        # Calculate the closest point on the robot link.
        nearest = first + fraction * line

    # Return the distance to that closest point.
    return float(np.linalg.norm(point - nearest))


# OBSTACLE CLEARANCE

def clearance(q, obstacle, radius, link_radius=0.025):
    """Calculate the minimum clearance between robot and obstacle.

    Positive clearance means the robot is outside the sphere.
    Negative clearance means there is a collision in our model.
    """

    # Find all the joint positions using forward kinematics.
    points, _ = forward(q)

    # Calculate the distance from the sphere center to each link.
    distances = [
        point_segment_distance(
            obstacle, points[i], points[i+1]
        )
        for i in range(6)
    ]

    # Subtract both radii to calculate surface-to-surface clearance.
    # We use the smallest distance because it is the closest link.
    return min(distances) - radius - link_radius


# CLEARANCE GRADIENT

def clearance_gradient(q, obstacle, radius, link_radius=0.025):
    """Find how changes in joint angles affect obstacle clearance."""

    # Small angle change used for the numerical approximation.
    eps = 1e-4

    # Create a vector to store the gradient for all six joints.
    grad = np.zeros(6)

    # Calculate the gradient for each joint separately.
    for i in range(6):

        # Change only one joint angle at a time.
        direction = np.zeros(6)
        direction[i] = eps

        # Use central finite differences to estimate the gradient.
        # Compare the clearance with a slightly larger and
        # a slightly smaller joint angle.
        grad[i] = (
            clearance(
                q + direction, obstacle, radius, link_radius
            )
            - clearance(
                q - direction, obstacle, radius, link_radius
            )
        ) / (2 * eps)

    # The designed controller uses this gradient to find
    # joint motions that increase the distance from the obstacle.
    return grad
