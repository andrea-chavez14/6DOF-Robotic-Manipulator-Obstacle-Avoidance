"""Run a six-joint UR5e-style robot scenario and save results for GitHub Pages.

From the project directory: python main.py
"""
import json
from pathlib import Path
import numpy as np
from controllers import (simulate, dense_min_clearance, MIN_SAFE_CLEARANCE,
                         OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS, POINT_A, POINT_B,
                         Q_START, Q_GOAL, TOTAL_TIME, DT, KP, AVOIDANCE_GAIN,
                         AVOIDANCE_DISTANCE)
from visualization import make_plots, make_animation, OUT


def summarize(history):
    return {'min_clearance_m':round(dense_min_clearance(history),5),
            'max_tracking_error_m':round(float(np.max(history['error'])),5),
            'final_error_m':round(float(history['error'][-1]),5)}


def main():
    basic=simulate(avoid=False)
    designed=simulate(avoid=True)
    basic_results=summarize(basic)
    designed_results=summarize(designed)
    report={'model':'Ideal UR5e kinematic approximation, 6 revolute joints',
            'task':'Same 3D Cartesian straight-line position trajectory; orientation unconstrained',
            'simulation_time_s':TOTAL_TIME,'time_step_s':DT,
            'q_start_degrees':np.rad2deg(Q_START).tolist(),
            'q_goal_degrees':np.rad2deg(Q_GOAL).tolist(),
            'A_m':POINT_A.tolist(),'B_m':POINT_B.tolist(),
            'obstacle_center_m':OBSTACLE.tolist(),
            'sphere_radius_m':OBSTACLE_RADIUS,'link_radius_m':LINK_RADIUS,
            'safety_clearance_m':MIN_SAFE_CLEARANCE,
            'basic':basic_results,'designed':designed_results}
    (OUT/'results.json').write_text(json.dumps(report,indent=2))
    make_plots(basic,designed)
    make_animation(basic,designed)
    print('\nSIMULATION RESULTS (dense sampled clearance):')
    for name,values in [('Basic',basic_results),('Designed',designed_results)]:
        print(f'{name:9} min clearance: {values["min_clearance_m"]:+.4f} m'
              f' | max error: {values["max_tracking_error_m"]:.4f} m'
              f' | final error: {values["final_error_m"]:.4f} m')
    print('Designed safety margin met:',designed_results['min_clearance_m']>MIN_SAFE_CLEARANCE)
    print('Generated plots, GIF and optional MP4 in results/')
    if not (basic_results['min_clearance_m']<0 and
            designed_results['min_clearance_m']>MIN_SAFE_CLEARANCE and
            designed_results['final_error_m']<.01):
        print('WARNING: Scenario has not met all comparison targets.')

if __name__=='__main__': main()
