
import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import numpy as np

folder_path = './data'  
csv_files = glob.glob(os.path.join(folder_path, '*.csv'))  

# 将所有文件读入并拼接
data_list = []
for file_path in csv_files:
    data_list.append(pd.read_csv(file_path))
data = pd.concat(data_list, ignore_index=True)


data_cols = [
    '/rl/robot_state/joint_states/position[0]',
    '/rl/robot_state/joint_states/position[1]',
    '/rl/robot_state/joint_states/position[2]',

    '/rl/robot_state/joint_states/position[3]',
    '/rl/robot_state/joint_states/position[4]',
    '/rl/robot_state/joint_states/position[5]',

    '/rl/robot_state/joint_states/velocity[0]',
    '/rl/robot_state/joint_states/velocity[1]',
    '/rl/robot_state/joint_states/velocity[2]',
    '/rl/robot_state/joint_states/velocity[3]',
    '/rl/robot_state/joint_states/velocity[4]',
    '/rl/robot_state/joint_states/velocity[5]',

    '/rl/robot_state/joint_states/effort[0]',
    '/rl/robot_state/joint_states/effort[1]',
    '/rl/robot_state/joint_states/effort[2]',
    '/rl/robot_state/joint_states/effort[3]',
    '/rl/robot_state/joint_states/effort[4]',
    '/rl/robot_state/joint_states/effort[5]',

    '/rl/robot_state/actions[0]',
    '/rl/robot_state/actions[1]',
    '/rl/robot_state/actions[2]',
    '/rl/robot_state/actions[3]',
    '/rl/robot_state/actions[4]',
    '/rl/robot_state/actions[5]',
]


# 去掉所有nan的行
data_full = data[data_cols].values
data_full = data_full[~np.isnan(data_full).any(axis=1)]
# print(data_full.shape)
data_part = data_full
# print(data_part)
positions = data_part[:, :6]
velocities = data_part[:, 6:12]
torque_back = data_part[:, 12:18]
actions = data_part[:, 18:24]

desired_vel = actions.copy()
desired_vel[:, [0,1,3,4]] = 0
# 6维度的
desired_pos = actions.copy()
desired_pos[:, [2, 5]] = 0
stiffness = [20, 25, 0, 20, 25, 0]
damping = [0.12, 0.1, 0.22, 0.12, 0.1, 0.22]

torque_sent = (desired_pos - positions) * stiffness + ( desired_vel  - velocities) * damping 
torque_sent[:, [1,4]] += 7
# torque_sent[:, [1]] -= 1.7
# torque_sent[:, [4]] -= 2.3

print(torque_sent.shape)
n_samples = data_part.shape[0]
time_steps = np.arange(n_samples)

# 为每个关节创建一个子图
fig, axs = plt.subplots(6, 1, figsize=(15, 20), sharex=True)
joint_names = [f'Joint {i}' for i in range(1, 7)]

torque_error = torque_sent - torque_back
print('error_std:',np.std(torque_error, axis=0))
print('error_mean:',np.mean(torque_error, axis=0))

for i in range(6):
    axs[i].plot(time_steps, torque_back[:, i], label='Torque Back', alpha=0.7)
    axs[i].plot(time_steps, torque_sent[:, i], label='Torque Sent', alpha=0.7)
    axs[i].set_title(f'{joint_names[i]} Torque Back vs Torque Sent')
    axs[i].set_ylabel('Value')
    axs[i].legend()
    axs[i].grid(True)

axs[-1].set_xlabel('Time Steps')
plt.tight_layout()
plt.show()