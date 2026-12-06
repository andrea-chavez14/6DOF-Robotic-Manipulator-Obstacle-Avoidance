
"""Main file for the 6-DOF robot obstacle avoidance project.

This file runs both controllers and compares their results.
It also saves the simulation data, plots, and animations.

To run the project: python main.py
"""

import json
from pathlib import Path
import numpy as np

# Import the controllers and simulation parameters.
from controllers import (
    simulate, dense_min_clearance, MIN_SAFE_CLEARANCE,
    OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS, POINT_A, POINT_B,
    Q_START, Q_GOAL, TOTAL_TIME, DT, KP, AVOIDANCE_GAIN,
    AVOIDANCE_DISTANCE
)

# Import the functions used to generate plots and animations.
from visualization import make_plots, make_animation, OUT


# SIMULATION RESULTS

def summarize(history):
    """Calculate the main results from one simulation."""

    # Find the minimum clearance between the robot and the obstacle.
    # We also check positions between simulation frames.
    min_clearance = round(dense_min_clearance(history), 5)

    # Find the largest tracking error during the simulation.
    max_error = round(float(np.max(history['error'])), 5)

    # Find the tracking error at the end of the simulation.
    final_error = round(float(history['error'][-1]), 5)

    # Return the three values to compare both controllers.
    return {
        'min_clearance_m': min_clearance,
        'max_tracking_error_m': max_error,
        'final_error_m': final_error
    }


# MAIN SIMULATION

def main():
    """Run the controllers and save the results."""

    # Run the basic controller without obstacle avoidance.
    basic = simulate(avoid=False)

    # Run the designed controller with obstacle avoidance.
    # Both controllers use the same robot, points A and B, and obstacle.
    designed = simulate(avoid=True)

    # Calculate the results for each controller.
    basic_results = summarize(basic)
    designed_results = summarize(designed)


    # SAVE SIMULATION INFORMATION

    # Create a report with the robot parameters and simulation results.
    # This information will be saved in a JSON file.
    report = {
        'model': 'Ideal UR5e kinematic approximation, 6 revolute joints',

        'task': 'Same 3D Cartesian straight-line position trajectory; orientation unconstrained',

        # Simulation time and time step.
        'simulation_time_s': TOTAL_TIME,
        'time_step_s': DT,

        # Initial and final joint angles in degrees.
        'q_start_degrees': np.rad2deg(Q_START).tolist(),
        'q_goal_degrees': np.rad2deg(Q_GOAL).tolist(),

        # Initial and final end-effector positions in meters.
        'A_m': POINT_A.tolist(),
        'B_m': POINT_B.tolist(),

        # Obstacle position and dimensions.
        'obstacle_center_m': OBSTACLE.tolist(),
        'sphere_radius_m': OBSTACLE_RADIUS,
        'link_radius_m': LINK_RADIUS,

        # Minimum clearance that we want the robot to maintain.
        'safety_clearance_m': MIN_SAFE_CLEARANCE,

        # Results from both controllers.
        'basic': basic_results,
        'designed': designed_results
    }

    # Save all the information in results.json.
    # We use JSON because it is easy to read and organize.
    (OUT / 'results.json').write_text(
        json.dumps(report, indent=2)
    )


    # GENERATE PLOTS AND ANIMATIONS

    # Create the graphs to compare trajectories, errors, and clearance.
    make_plots(basic, designed)

    # Create the animation showing both robot controllers.
    make_animation(basic, designed)


    # PRINT SIMULATION RESULTS

    # Display the results in the Ubuntu terminal.
    print('\nSIMULATION RESULTS (dense sampled clearance):')

    # Print the minimum clearance and tracking errors for both controllers.
    for name, values in [
        ('Basic', basic_results),
        ('Designed', designed_results)
    ]:
        print(
            f'{name:9} min clearance: {values["min_clearance_m"]:+.4f} m'
            f' | max error: {values["max_tracking_error_m"]:.4f} m'
            f' | final error: {values["final_error_m"]:.4f} m'
        )

    # Check if the designed controller maintained our safety margin.
    print(
        'Designed safety margin met:',
        designed_results['min_clearance_m'] > MIN_SAFE_CLEARANCE
    )

    # Tell the user where the plots and animations were saved.
    print('Generated plots, GIF and optional MP4 in results/')


    # CHECK IF THE PROJECT MEETS OUR OBJECTIVES

    # The basic controller should collide with the obstacle.
    # The designed controller should avoid it and reach the goal
    # with a small final tracking error.

    if not (
        basic_results['min_clearance_m'] < 0
        and designed_results['min_clearance_m'] > MIN_SAFE_CLEARANCE
        and designed_results['final_error_m'] < 0.01
    ):
        # Display a warning if one of the conditions is not satisfied.
        print('WARNING: Scenario has not met all comparison targets.')


# Run the main function when this file is executed.
if __name__ == '__main__':
    main()
