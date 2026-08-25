import numpy as np
import pandas as pd
import os

# 1) 建目录
os.makedirs('./data', exist_ok=True)

# 2) 参数
n_samples = 1000                  # 1000 行
columns = [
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

# 3) 随机生成
np.random.seed(42)
pos   = np.random.uniform(-1.0, 1.0,  (n_samples, 6))
vel   = np.random.uniform(-2.0, 2.0,  (n_samples, 6))
eff   = np.random.uniform(-10, 10,    (n_samples, 6))
act   = np.random.uniform(-5, 5,      (n_samples, 6))

fake_data = np.hstack([pos, vel, eff, act])
df = pd.DataFrame(fake_data, columns=columns)

# 4) 保存
df.to_csv('./data/fake_motor_log.csv', index=False)
print('✅ 已生成 ./data/fake_motor_log.csv')