
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.spatial.transform import Rotation as R
import random
from mpl_toolkits.mplot3d import Axes3D  # just to ensure 3D registered
from src.util.load_tools import load_pose_traj

def set_axes_equal(ax):
    # enforce equal aspect for 3D (Matplotlib hack)
    xlim = np.array(ax.get_xlim3d())
    ylim = np.array(ax.get_ylim3d())
    zlim = np.array(ax.get_zlim3d())
    xyz_range = np.array([xlim, ylim, zlim])
    centers = xyz_range.mean(axis=1)
    max_radius = (xyz_range[:,1] - xyz_range[:,0]).max() * 0.5
    ax.set_xlim3d([centers[0]-max_radius, centers[0]+max_radius])
    ax.set_ylim3d([centers[1]-max_radius, centers[1]+max_radius])
    ax.set_zlim3d([centers[2]-max_radius, centers[2]+max_radius])

def plot_traj_matplotlib(p_origin, p_gen, title="Trajectory (target frame)"):
    fig = plt.figure(figsize=(10,9))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(p_origin[:,0], p_origin[:,1], p_origin[:,2], lw=2, alpha=0.9)         # curve
    ax.scatter(p_origin[:,0], p_origin[:,1], p_origin[:,2], s=6, alpha=0.35)      # samples

    ax.plot(p_gen[:,0], p_gen[:,1], p_gen[:,2], lw=2, alpha=0.9)         # curve
    ax.scatter(p_gen[:,0], p_gen[:,1], p_gen[:,2], s=6, alpha=0.35)      # samples

    # equal aspect (critical)
    set_axes_equal(ax)

    # optional: set a camera close to your PyVista screenshot
    ax.view_init(elev=25, azim=-60)   # tweak until it visually matches

    ax.scatter(p_origin[0, 0],  p_origin[0, 1],  p_origin[0, 2],  facecolors='none',
               edgecolors='magenta', linewidth=2, s=100, label="Initial")
    ax.scatter(p_origin[-1, 0], p_origin[-1, 1], p_origin[-1, 2],
               marker=(8, 2, 0), color='k', s=100, label="Target")


    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# demo_path = "interpolated_pose_trajectory.npy"
demo_path = "pose_truncated_1.npy"
# demo_path = "cut_interpolated_pose_trajectory.npy"
print(np.load(demo_path).shape)

gen_path = "lpvds_reproduction.npy"


p_origin, q_origin, t_origin, dt = load_pose_traj(demo_path)
p_gen, q_gen, t_gen, dt = load_pose_traj(gen_path)


plot_traj_matplotlib(p_origin, p_gen,"Demo trajectory")