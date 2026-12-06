"""Quick numerical checks independent of the visualization."""
import numpy as np
from robot import forward, jacobian, clearance
from controllers import Q_START, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS


def run_tests():
    rng = np.random.default_rng(7)
    worst_error = 0.0
    for _ in range(30):
        q = Q_START + rng.uniform(-0.5,0.5,6)
        J = jacobian(q)
        J_numerical = np.zeros((3,6))
        epsilon = 1e-6
        for i in range(6):
            step = np.zeros(6);step[i] = epsilon
            x_plus = forward(q+step)[0][-1]
            x_minus = forward(q-step)[0][-1]
            J_numerical[:,i] = (x_plus-x_minus)/(2*epsilon)
        worst_error = max(worst_error, float(np.max(np.abs(J-J_numerical))))
    print('30 random Jacobian checks: worst absolute error:',f'{worst_error:.3e}')
    assert worst_error < 1e-5
    assert np.isfinite(clearance(Q_START, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS))
    print('PASS: forward kinematics and Jacobian are numerically consistent.')

if __name__=='__main__':run_tests()
