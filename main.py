import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from src.se3_class import se3_class
from src.util import plot_tools, load_tools, process_tools



'''Load data'''
# p_raw, q_raw, t_raw, dt = load_tools.load_UMI()
# p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(task_id=0, num_traj=9, sub_sample=1)
# p_raw, q_raw, t_raw, dt = load_tools.load_demo_dataset()


# path = "trowel_pose_in_target_frame.npy"
path = "pose_truncated_1.npy"
# path = "cut_interpolated_pose_trajectory.npy"

p_raw, q_raw, t_raw, dt = load_tools.load_pose_trajectory(path)


'''Process data'''
p_in, q_in, t_in             = process_tools.pre_process(p_raw, q_raw, t_raw, opt= "savgol")
p_out, q_out                 = process_tools.compute_output(p_in, q_in, t_in)
p_init, q_init, p_att, q_att = process_tools.extract_state(p_in, q_in)
p_in, q_in, p_out, q_out     = process_tools.rollout_list(p_in, q_in, p_out, q_out)



'''Run lpvds'''
se3_obj = se3_class(p_in, q_in, p_out, q_out, p_att, q_att, dt, K_init=3)
se3_obj.begin()



'''Evaluate results'''
p_init = p_init[0] 
q_init = R.from_quat(q_init[0].as_quat()) 
p_test, q_test, gamma_test, v_test, w_test = se3_obj.sim(p_init, q_init, step_size=0.005)


def transform(p_traj, q_traj):
    """
    p_traj: (N,3) numpy array
    q_traj: list of scipy Rotation objects of length N
    returns: (N,4,4) numpy array of SE(3) transforms
    """
    N = p_traj.shape[0]
    T = np.zeros((N, 4, 4), dtype=np.float64)
    for i in range(N):
        R_i = q_traj[i].as_matrix()
        t_i = p_traj[i]
        T[i, :3, :3] = R_i
        T[i, :3,  3] = t_i
        T[i,  3,  3] = 1.0
    return T





T_repro = transform(p_test, q_test)
np.save("lpvds_reproduction.npy", T_repro)
print("Saved reproduction to lpvds_reproduction.npy with shape:", T_repro.shape)



'''Plot results'''
plot_tools.plot_vel(p_test, w_test)

plot_tools.plot_gmm(p_in, se3_obj.gmm)
plot_tools.plot_result(p_in, p_test, q_test)
plot_tools.plot_gamma(gamma_test)

plt.show()