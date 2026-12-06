"""Save comparison plots and a 3D side-by-side animation with Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # save plots without needing an Ubuntu display window
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D  # imported to ensure 3D axes are registered
from robot import forward
from controllers import (OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS,
                         MIN_SAFE_CLEARANCE, TOTAL_TIME)

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
BLUE = '#2563eb'
TEAL = '#0d9488'
RED = '#dc2626'
ORANGE = '#f97316'


def draw_sphere(ax):
    # A sphere, not just a 2D dot on a 3D plot.
    theta = np.linspace(0, 2*np.pi, 22)
    phi = np.linspace(0, np.pi, 12)
    x = OBSTACLE[0] + OBSTACLE_RADIUS*np.outer(np.cos(theta), np.sin(phi))
    y = OBSTACLE[1] + OBSTACLE_RADIUS*np.outer(np.sin(theta), np.sin(phi))
    z = OBSTACLE[2] + OBSTACLE_RADIUS*np.outer(np.ones_like(theta), np.cos(phi))
    ax.plot_surface(x, y, z, color=ORANGE, alpha=0.57, edgecolor='none', shade=True)


def setup_3d(ax, title):
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlim(-0.64, 0.43)
    ax.set_ylim(-0.8, 0.24)
    ax.set_zlim(0.0, 0.88)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.view_init(elev=25, azim=-65)
    ax.set_box_aspect([1.1, 1.1, 0.85])
    ax.grid(True, alpha=0.25)
    draw_sphere(ax)


def make_plots(basic, designed):
    time = basic['time']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), subplot_kw={'projection': '3d'})
    for ax, h, name, color in zip(axes, [basic, designed],
                                   ['BASIC CONTROLLER', 'DESIGNED NULL-SPACE CONTROLLER'],
                                   [BLUE, TEAL]):
        setup_3d(ax, name)
        line = h['actual']
        desired = h['desired']
        ax.plot(desired[:,0], desired[:,1], desired[:,2], '--', color='#334155', lw=2,
                label='Same desired tool path')
        ax.plot(line[:,0], line[:,1], line[:,2], '-', color=color, lw=2.6,
                label='Actual tool path')
        points, _ = forward(h['q'][len(h['q'])//2])
        ax.plot(points[:,0], points[:,1], points[:,2], 'o-', color=color, lw=3,
                alpha=.35, markersize=4)
        ax.scatter(*h['desired'][0], s=55, color='#16a34a', label='A')
        ax.scatter(*h['desired'][-1], s=55, color='#a855f7', label='B')
        ax.legend(fontsize=7, loc='upper left')
    fig.suptitle('UR5e position tracking — same task, different controllers', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT/'trajectory_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.6))
    ax.plot(time, basic['clearance']*1000, lw=2.2, color=BLUE, label='Basic')
    ax.plot(time, designed['clearance']*1000, lw=2.2, color=TEAL, label='Designed (null space)')
    ax.axhline(0, lw=1.5, ls='--', color=RED, label='Collision threshold')
    ax.axhline(MIN_SAFE_CLEARANCE*1000, lw=1.4, ls=':', color='#6b7280', label='Safety margin')
    ax.set(xlabel='Time (s)', ylabel='Minimum link clearance (mm)',
           title='Sphere clearance for all six simplified robot links')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'clearance_comparison.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.6))
    ax.plot(time, basic['error']*1000, lw=2.2, color=BLUE, label='Basic')
    ax.plot(time, designed['error']*1000, lw=2.2, color=TEAL, label='Designed (null space)')
    ax.set(xlabel='Time (s)', ylabel='Position tracking error (mm)',
           title='End-effector position error vs. desired straight path')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'tracking_error.png', dpi=150); plt.close(fig)


def make_animation(basic, designed):
    fig = plt.figure(figsize=(12, 5.8))
    axes = [fig.add_subplot(121, projection='3d'), fig.add_subplot(122, projection='3d')]
    arm_lines, paths, labels = [], [], []
    for ax, h, title, color in zip(axes, [basic,designed],
        ['BASIC — no collision handling', 'DESIGNED — null-space avoidance'], [BLUE,TEAL]):
        setup_3d(ax, title)
        d = h['desired']
        ax.plot(d[:,0],d[:,1],d[:,2], '--',color='#64748b',lw=1.7)
        ax.scatter(*d[0],s=44,color='#16a34a')
        ax.scatter(*d[-1],s=44,color='#a855f7')
        arm, = ax.plot([],[],[], '-o',color=color,lw=6,markersize=7,
                       markerfacecolor='#e2e8f0',markeredgecolor='#334155')
        trace, = ax.plot([],[],[],color=color,lw=2)
        status=ax.text2D(0.02,0.92,'',transform=ax.transAxes,fontsize=10,fontweight='bold')
        arm_lines.append(arm); paths.append(trace); labels.append(status)
    fig.suptitle('UR5e obstacle avoidance | 6-DOF | same desired A → B',fontsize=15,fontweight='bold')
    fig.subplots_adjust(left=.01,right=.99,bottom=.06,top=.86,wspace=.04)

    frames=list(range(0,len(basic['time']),3))
    if frames[-1]!=len(basic['time'])-1: frames.append(len(basic['time'])-1)
    def update(index):
        for i,h in enumerate([basic,designed]):
            p,_=forward(h['q'][index])
            arm_lines[i].set_data(p[:,0],p[:,1]); arm_lines[i].set_3d_properties(p[:,2])
            path=h['actual'][:index+1]
            paths[i].set_data(path[:,0],path[:,1]); paths[i].set_3d_properties(path[:,2])
            c=h['clearance'][index]
            labels[i].set_text(f't = {h["time"][index]:.1f} s  |  clearance: {c*1000:+.1f} mm\n'+
                               ('COLLISION' if c<0 else 'CLEAR'))
            labels[i].set_color(RED if c<0 else '#047857')
        return arm_lines+paths+labels
    ani=FuncAnimation(fig,update,frames=frames,interval=80,blit=False)
    ani.save(OUT/'robot_comparison.gif',writer=PillowWriter(fps=12),dpi=100)
    try:
        ani.save(OUT/'robot_comparison.mp4',writer=FFMpegWriter(fps=12,bitrate=1400),dpi=100)
    except (OSError,FileNotFoundError,RuntimeError) as exc:
        print('MP4 optional: ffmpeg not available; GIF was saved.',str(exc))
    plt.close(fig)
