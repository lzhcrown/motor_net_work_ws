
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time
import os
import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

class RobotDataset(Dataset):
    def __init__(self, inputs, device):
        self.inputs = torch.tensor(inputs, dtype=torch.float32, device = device)
        self.position_oneleg = self.inputs[:, :3]
        self.velocity_oneleg = self.inputs[:, 3:6]
        self.action_oneleg = self.inputs[:, 6:9]
        self.effort_oneleg = self.inputs[:, 9:12]

        self.desired_vel = self.action_oneleg.clone()
        self.desired_vel[:, [0,1]] = 0

        self.desired_pos = self.action_oneleg.clone()
        self.desired_pos[:, [2]] = 0

        self.pos_error = self.desired_pos - self.position_oneleg
        self.vel_error = self.desired_vel - self.velocity_oneleg
        self.pos_vel_error = torch.cat((self.pos_error, self.vel_error), dim=1)
        self.pos_vel_error[:, 2] = 0
        
    def __len__(self):
        return len(self.pos_vel_error) - 4

    def __getitem__(self, idx):
        adjusted_idx = idx + 4
        pos_vel_error_history = self.pos_vel_error[adjusted_idx - 4:adjusted_idx + 1]
        pos_vel_error_history_flat = pos_vel_error_history.view(-1) 
        effort = self.effort_oneleg[adjusted_idx]
        return pos_vel_error_history_flat, effort
    
class RobotDatasetLSTM(Dataset):
    def __init__(self, inputs, device):
        self.inputs = torch.tensor(inputs, dtype=torch.float32, device = device)
        self.position_oneleg = self.inputs[:, :3]
        self.velocity_oneleg = self.inputs[:, 3:6]
        self.action_oneleg = self.inputs[:, 6:9]
        self.effort_oneleg = self.inputs[:, 9:12]

        self.desired_vel = self.action_oneleg.clone()
        self.desired_vel[:, [0,1]] = 0

        self.desired_pos = self.action_oneleg.clone()
        self.desired_pos[:, [2]] = 0

        self.pos_error = self.desired_pos - self.position_oneleg
        self.vel_error = self.desired_vel - self.velocity_oneleg
        self.pos_vel_error = torch.cat((self.pos_error, self.vel_error), dim=1)
        self.pos_vel_error[:, 2] = 0
        
    def __len__(self):
        return len(self.pos_vel_error) - 4

    def __getitem__(self, idx):
        return self.pos_vel_error[idx], self.effort_oneleg[idx]

class ActuatorLSTM(nn.Module):
    def __init__(self, input_dim=1, hidden_size=64, num_layers=2, output_dim=1):
        super(ActuatorLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_dim)
        
    def forward(self, x, hidden):
        # x: [batch, seq_length, input_size]
        out, hidden = self.lstm(x, hidden)
        # 取最后一个时间步的输出
        out = out[:, -1, :]
        out = self.fc(out)
        return out, hidden
    
    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        return (h0, c0)
    
class ActuatorMLP(nn.Module):
    def __init__(self, input_dim=12, output_dim=12, hidden_dim=32, hidden_layers=3):
        super(ActuatorMLP, self).__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Softsign()]
        
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Softsign()])
        
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)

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


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 去掉所有nan的行
data_full = data[data_cols].values
data_full = data_full[~np.isnan(data_full).any(axis=1)]
data_left = data_full[:, :12]
data_right = data_full[:, 12:]
# [num_samples * 2, 12]
inputs = np.vstack((data_left, data_right)) 
print("Inputs shape:", inputs.shape)    

dataset_size = len(inputs)
train_size = int(dataset_size * 0.8)
val_size = int(dataset_size * 0.1)
test_size = dataset_size - train_size - val_size

train_inputs = inputs[:train_size]
val_inputs = inputs[train_size:train_size + val_size]
test_inputs = inputs[train_size + val_size:]

# 验证训练集
# for batch_inputs, batch_outputs in train_loader:
#     print("Inputs:", batch_inputs)
#     print("Outputs:", batch_outputs)

#     print("Batch inputs shape:", batch_inputs.shape)
#     print("Batch outputs shape:", batch_outputs.shape)
#     break

# 创建训练集和测试集MLP
# train_dataset = RobotDataset(train_inputs, device=device)
# val_dataset = RobotDataset(val_inputs, device=device)
# test_dataset = RobotDataset(test_inputs, device=device)
batch_size = 32
train_dataset = RobotDatasetLSTM(train_inputs, device=device)
val_dataset = RobotDatasetLSTM(val_inputs, device=device)
test_dataset = RobotDatasetLSTM(test_inputs, device=device)

train_loader = DataLoader(train_dataset, batch_size, num_workers=8, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size, num_workers=8, shuffle=False)


# actuator_net = ActuatorMLP(input_dim=30, output_dim=3).to(device)
actuator_net = ActuatorLSTM(input_dim=6, output_dim=3).to(device)
optimizer = torch.optim.Adam(actuator_net.parameters(), lr=0.001)
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
loss_fn = nn.MSELoss()
writer = SummaryWriter("logs/")



epochs = 2000
start_time = time.time() 
os.makedirs("models", exist_ok=True)
step = 0
# step scheduler
for epoch in tqdm(range(epochs), desc="Training Progress", unit="epoch"):
    actuator_net.train()
    train_loss = 0.0
    step = 0
    hidden = actuator_net.init_hidden(batch_size, device=device)
    for step, (batch_inputs, batch_outputs) in enumerate(train_loader):
        # batch_inputs, batch_outputs = batch_inputs.to(device), batch_outputs.to(device)
        if step % 10 == 0:
            hidden = actuator_net.init_hidden(batch_size=32, device=device)
        optimizer.zero_grad()
        predictions, hidden = actuator_net(batch_inputs, hidden)
        loss = loss_fn(predictions, batch_outputs)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        step = step = 1
    
    train_loss /= len(train_loader)
    writer.add_scalar("Loss/Train", train_loss, epoch)
    
    actuator_net.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_inputs, batch_outputs in val_loader:
            batch_inputs, batch_outputs = batch_inputs.to(device), batch_outputs.to(device)
            predictions = actuator_net(batch_inputs)
            loss = loss_fn(predictions, batch_outputs)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    
    if epoch % 10 == 0:
        elapsed_time = time.time() - start_time
        print(f"Epoch {epoch}/{epochs}, Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}, Time Elapsed: {elapsed_time:.2f}s")
    
    # 保存模型jit
    if (epoch + 1) % 100 == 0:
        model_path = os.path.join("models", f"actuator_network_epoch_{epoch + 1}.pt")
        scripted_model = torch.jit.script(actuator_net)
        scripted_model.save(model_path)
        print(f"Saved model checkpoint at epoch {epoch + 1} to {model_path}")

    # 保存模型参数pth
    # if (epoch + 1) % 100 == 0:
    #     model_path = os.path.join("models", f"actuator_network_epoch_{epoch + 1}.pth")
    #     torch.save(actuator_net.state_dict(), model_path)
    #     print(f"Saved model checkpoint at epoch {epoch + 1} to {model_path}")

# 保存最终模型
final_model_path = "actuator_network_final.pt"
scripted_model = torch.jit.script(actuator_net)
scripted_model.save(final_model_path)
print(f"Final model saved as {final_model_path}")

total_time = time.time() - start_time
print(f"Total Training Time: {total_time:.2f}s")
writer.close()
