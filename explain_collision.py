"""Explain the 6-DOF collision with a link-to-sphere geometry close-up.

Run: python explain_collision.py
This does not change either controller or the original numeric experiment.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, PillowWriter
from controllers import simulate, OBSTACLE, OBSTACLE_RADIUS, LINK_RADIUS, MIN_SAFE_CLEARANCE
from robot import forward

RESULTS = Path(__file__).resolve().parent / 'results'
RESULTS.mkdir(exist_ok=True)
COLORS = {'Basic': '#2563eb', 'Designed': '#0f8f80'}


def nearest_link(q):
    """Closest sphere-to-link centerline point and signed capsule clearance."""
    points, _ = forward(q)
    candidates = []
    for i in range(6):
        start, end = points[i], points[i + 1]
        segment = end - start
        denom = np.dot(segment, segment)
        fraction = np.clip(np.dot(OBSTACLE - start, segment) / denom, 0, 1) if denom > 1e-12 else 0.0
        nearest = start + fraction * segment
        distance = np.linalg.norm(nearest - OBSTACLE)
        candidates.append((distance - OBSTACLE_RADIUS - LINK_RADIUS, i, nearest))
    return min(candidates, key=lambda x:x[0]), points, candidates


def cross_section(ax, q, name, seconds):
    """Draw exact 2D closest-distance test, measured perpendicular to link."""
    (c, link_id, nearest), points, all_links = nearest_link(q)
    center_to_center = (c + OBSTACLE_RADIUS + LINK_RADIUS) * 1000
    obstacle_r = OBSTACLE_RADIUS * 1000
    link_r = LINK_RADIUS * 1000
    ax.add_patch(Circle((0, 0), obstacle_r, color='#f5a05c', alpha=.77, ec='#b45309', lw=2))
    ax.add_patch(Circle((center_to_center, 0), link_r, facecolor=('#fee2e2' if c < 0 else '#d1fae5'),
                        edgecolor=('#b91c1c' if c < 0 else '#047857'), linewidth=2.5))
    ax.plot([0, center_to_center], [0, 0], '--', color='#64748b', linewidth=1.6)
    ax.plot([0], [0], 'o', ms=3, color='#78350f')
    ax.plot([center_to_center], [0], 'o', ms=3, color='#155e75')
    ax.axvline(obstacle_r, color='#b45309', ls=':', alpha=.7)
    ax.set_xlim(-90, 205)
    ax.set_ylim(-95, 95)
    ax.set_aspect('equal')
    ax.set_xticks([-75,0,75,150]); ax.set_yticks([])
    ax.set_title(f'{name} | {"COLLISION" if c < 0 else "CLEAR"}',
                 color=('#be123c' if c < 0 else '#047857'), fontweight='bold', fontsize=12)
    ax.text(.04,.92,f'Link {link_id+1} | signed clearance: {c*1000:+.1f} mm', transform=ax.transAxes,
            fontsize=10, color='#1f2937',fontweight='bold', va='top',
            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=3))
    ax.text(.03, .06, 'Orange: obstacle 75 mm radius  |  Link: 20 mm radius',
            transform=ax.transAxes, fontsize=8, color='#475569')
    ax.grid(axis='x',alpha=.15)
    return c


def make_static(basic, designed, idx):
    t=basic['time'][idx]
    fig=plt.figure(figsize=(14.5,10.0),facecolor='#f8fafc')
    gs=fig.add_gridspec(2,2,height_ratios=[1.16,.84],hspace=.30,wspace=.13,
                       left=.055,right=.96,top=.88,bottom=.15)
    for j, (name,h) in enumerate([('Basic',basic),('Designed',designed)]):
        ax=fig.add_subplot(gs[0,j],projection='3d')
        (c,nearest_link_id,nearest),p,links=nearest_link(h['q'][idx])
        armcolor=COLORS[name]
        for k in range(6):
            shade='#dc2626' if (name=='Basic' and links[k][0]<0) else armcolor
            ax.plot(p[k:k+2,0],p[k:k+2,1],p[k:k+2,2],'-o',color=shade,
                    lw=6,ms=6,markerfacecolor='#e2e8f0',markeredgecolor='#334155')
        # Draw the sphere, plus the closest point on the nearest link.
        theta=np.linspace(0,2*np.pi,28); phi=np.linspace(0,np.pi,16)
        X=OBSTACLE[0]+OBSTACLE_RADIUS*np.outer(np.cos(theta),np.sin(phi))
        Y=OBSTACLE[1]+OBSTACLE_RADIUS*np.outer(np.sin(theta),np.sin(phi))
        Z=OBSTACLE[2]+OBSTACLE_RADIUS*np.outer(np.ones_like(theta),np.cos(phi))
        ax.plot_surface(X,Y,Z,color='#f97316',alpha=.68,edgecolor='none')
        ax.scatter(*nearest,s=100,color='#ef4444' if c<0 else '#0d9488',edgecolors='white',zorder=50)
        # Highlight the closest point on the link to the sphere center
        ax.plot([*([OBSTACLE[0],nearest[0]])],[OBSTACLE[1],nearest[1]],[OBSTACLE[2],nearest[2]],
                color='#7c2d12',ls='--',linewidth=2.0)
        ax.set_xlim(-.5,.33); ax.set_ylim(-.72,.08); ax.set_zlim(0,.75)
        ax.view_init(elev=24,azim=-67)
        ax.set_box_aspect((.83,.8,.75)); ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_zlabel('Z (m)')
        ax.set_title(f'{name.upper()} — link {nearest_link_id+1} closest | {c*1000:+.1f} mm',
                     color='#be123c' if c<0 else '#047857',fontweight='bold',fontsize=13,pad=6)
        ax.grid(alpha=.2)
        ax2=fig.add_subplot(gs[1,j])
        cross_section(ax2,h['q'][idx],name,t)
    fig.suptitle(f'Why the basic robot collides at t = {t:.2f} s',fontsize=19,fontweight='bold',color='#102442',y=.97)
    fig.text(.5,.05,'Closest-point geometry of simplified links and spherical obstacle. Negative clearance = overlap.\n'
             'The actual end-effector trajectory is the same target for both controllers; the collision concerns the ARM, not the tool.',
             ha='center',va='bottom',fontsize=10,color='#334155')
    path=RESULTS/'collision_explained.png';fig.savefig(path,dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    return path


def make_zoom_animation(basic, designed):
    # This short zoom shows exactly when link clearance changes sign.
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.5),facecolor='white')
    span=np.where((basic['time']>=2.0)&(basic['time']<=3.65))[0][::3]
    circle_patches=[];status=[]
    for i,(ax,name) in enumerate(zip(axes,['Basic','Designed'])):
        ax.add_patch(Circle((0,0),OBSTACLE_RADIUS*1000,facecolor='#fb923c',alpha=.68,ec='#b45309',lw=2))
        disk=Circle((150,0),LINK_RADIUS*1000,facecolor='#bfdbfe',ec=COLORS[name],lw=3)
        ax.add_patch(disk);circle_patches.append(disk)
        lbl=ax.text(.04,.95,'',transform=ax.transAxes,fontsize=13,fontweight='bold',va='top')
        status.append(lbl)
        ax.set_xlim(-95,195);ax.set_ylim(-93,93);ax.set_aspect('equal')
        ax.set_title(f'{name} controller',fontsize=15,fontweight='bold');ax.set_xticks([-75,0,75,150]);ax.set_yticks([])
        ax.set_xlabel('Closest-distance cross-section (mm)',fontsize=10)
        ax.grid(axis='x',alpha=.15)
    fig.suptitle('Why collision occurs: link cross-section vs. obstacle sphere',fontsize=15,fontweight='bold',y=.98)
    fig.subplots_adjust(wspace=.17,top=.82,bottom=.17)
    def update(frame):
        idx=span[frame]
        for j,h in enumerate([basic,designed]):
            (c,k,pos),_,_=nearest_link(h['q'][idx]); d=(c+OBSTACLE_RADIUS+LINK_RADIUS)*1000
            circle_patches[j].center=(d,0)
            circle_patches[j].set_facecolor('#fecaca' if c < 0 else '#ccfbf1')
            circle_patches[j].set_edgecolor('#dc2626' if c < 0 else '#0f766e')
            status[j].set_text(f't = {h["time"][idx]:.2f}s | link {k+1}\n{c*1000:+.1f} mm  •  {"COLLISION" if c<0 else "CLEAR"}')
            status[j].set_color('#be123c' if c < 0 else '#047857')
        return circle_patches+status
    ani=FuncAnimation(fig,update,frames=len(span),interval=125,blit=False)
    path=RESULTS/'collision_closeup.gif'; ani.save(path,writer=PillowWriter(fps=8),dpi=100)
    plt.close(fig)
    return path


if __name__ == '__main__':
    basic=simulate(False); designed=simulate(True)
    idx=int(np.argmin(basic['clearance']))
    png=make_static(basic,designed,idx)
    gif=make_zoom_animation(basic,designed)
    print(f'Closest collision at t={basic["time"][idx]:.2f}s: basic {basic["clearance"][idx]*1000:+.2f} mm, designed {designed["clearance"][idx]*1000:+.2f} mm')
    print('Created:',png.name,'and',gif.name)
