"""Small UR5e kinematics model. Coordinates in meters and radians.

Uses standard Denavit-Hartenberg parameters published by Universal Robots.
This is an ideal geometric model, not a dynamics or calibrated UR5e model.
"""
import numpy as np

# Each row describes one revolute joint: [a, d, alpha] in meters/radians.
A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])


def dh(theta, a, d, alpha):
    """One 4x4 homogeneous transformation, using standard DH convention."""
    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [c, -s * ca, s * sa, a * c],
        [s, c * ca, -c * sa, a * s],
        [0, sa, ca, d],
        [0, 0, 0, 1],
    ])


def forward(q):
    """Return seven frame origins and six joint axes in world coordinates."""
    T = np.eye(4)
    points = [T[:3, 3].copy()]
    axes = []
    for i in range(6):
        # Every revolute joint turns around its incoming frame's z axis.
        axes.append(T[:3, 2].copy())
        T = T @ dh(q[i], A[i], D[i], ALPHA[i])
        points.append(T[:3, 3].copy())
    return np.array(points), np.array(axes)


def jacobian(q):
    """3x6 position Jacobian; no special robotics library is needed."""
    points, axes = forward(q)
    end = points[-1]
    cols = [np.cross(axes[i], end - points[i]) for i in range(6)]
    return np.column_stack(cols)


def point_segment_distance(point, first, last):
    """Distance from a sphere center to one finite robot link segment."""
    line = last - first
    length2 = np.dot(line, line)
    if length2 < 1e-12:
        nearest = first
    else:
        fraction = np.clip(np.dot(point - first, line) / length2, 0, 1)
        nearest = first + fraction * line
    return float(np.linalg.norm(point - nearest))


def clearance(q, obstacle, radius, link_radius=0.025):
    """Minimum surface-to-surface clearance from sphere to any robot link.

    The robot links are represented by simple capsules of constant radius.
    Positive = separated; negative = intersection of the simplified shapes.
    """
    points, _ = forward(q)
    distances = [point_segment_distance(obstacle, points[i], points[i+1])
                 for i in range(6)]
    return min(distances) - radius - link_radius


def clearance_gradient(q, obstacle, radius, link_radius=0.025):
    """Compute a numerical gradient of clearance w.r.t. joint angles."""
    eps = 1e-4
    grad = np.zeros(6)
    for i in range(6):
        direction = np.zeros(6)
        direction[i] = eps
        grad[i] = (clearance(q + direction, obstacle, radius, link_radius)
                   - clearance(q - direction, obstacle, radius, link_radius)) / (2 * eps)
    return grad
