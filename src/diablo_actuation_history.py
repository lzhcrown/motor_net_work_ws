import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def resolve_project_path(path_value):
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_DIR, path_value)


def parse_data_dirs():
    data_dirs_env = os.getenv("ACTUATOR_DATA_DIRS")
    if data_dirs_env:
        return [resolve_project_path(path_item) for path_item in data_dirs_env.split(os.pathsep) if path_item]
    return [
        os.path.join(SCRIPT_DIR, "data", "data_all_condition_filtered", "data_all_condition"),
    ]


def parse_excluded_csv_indices():
    excluded_env = os.getenv("ACTUATOR_EXCLUDED_CSV_INDICES", "15,33").strip()
    if not excluded_env:
        return set()
    return {int(item.strip()) for item in excluded_env.split(",") if item.strip()}


DATA_DIRS = parse_data_dirs()
DATA_COLS = ["T1", "S1", "Q1", "CMD1"]
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
HISTORY_STEPS = 5
BATCH_SIZE = 4096
EPOCHS = int(os.getenv("ACTUATOR_EPOCHS", "2000"))
MAX_TOTAL_ROWS = int(os.getenv("ACTUATOR_MAX_TOTAL_ROWS", "1000000"))
EXCLUDED_CSV_INDICES = parse_excluded_csv_indices()
USE_CONDITION_ENCODING = os.getenv("ACTUATOR_USE_CONDITION_ENCODING", "1") != "0"
CONDITION_EMBEDDING_DIM = int(os.getenv("ACTUATOR_CONDITION_EMBEDDING_DIM", "8"))
HIDDEN_DIM = int(os.getenv("ACTUATOR_HIDDEN_DIM", "32"))
HIDDEN_LAYERS = int(os.getenv("ACTUATOR_HIDDEN_LAYERS", "3"))

MODEL_DIR = resolve_project_path(os.getenv("ACTUATOR_MODEL_DIR", os.path.join(SCRIPT_DIR, "models")))
LOG_DIR = resolve_project_path(os.getenv("ACTUATOR_LOG_DIR", os.path.join(SCRIPT_DIR, "logs")))
TEST_DATA_DIR = resolve_project_path(os.getenv("ACTUATOR_TEST_DATA_DIR", os.path.join(SCRIPT_DIR, "test_data")))
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "actuator_network_final.pt")
COMBINED_TEST_PATH = os.path.join(TEST_DATA_DIR, "test_dataset_combined.csv")


class RobotDataset(Dataset):
    """Actuator sequence dataset built per continuous CSV segment.

    Each segment has columns [T1, S1, Q1, POSITION], interpreted as
    [effort, actual position, actual velocity, desired position]. History
    windows are generated inside each segment only, so samples never cross
    CSV file or train/val/test boundaries.
    """

    def __init__(self, input_segments, device, history_steps=HISTORY_STEPS, condition_indices=None):
        self.device = device
        self.history_steps = history_steps
        self.condition_indices = condition_indices
        feature_segments = []
        condition_id_segments = []
        target_segments = []

        if self.condition_indices is not None and len(self.condition_indices) != len(input_segments):
            raise ValueError("condition_indices 的长度必须和 input_segments 一致。")

        for segment_idx, inputs in enumerate(input_segments):
            if len(inputs) < history_steps:
                continue

            inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
            effort_oneleg = inputs_tensor[:, 0:1]
            position_oneleg = inputs_tensor[:, 1:2]
            velocity_oneleg = inputs_tensor[:, 2:3]
            action_oneleg = inputs_tensor[:, 3:4]

            desired_vel = action_oneleg.clone()
            desired_vel[:, 0] = 0
            desired_pos = action_oneleg.clone()

            pos_error = desired_pos - position_oneleg
            vel_error = desired_vel - velocity_oneleg
            pos_vel_error = torch.cat((pos_error, vel_error), dim=1)

            windows = pos_vel_error.unfold(0, history_steps, 1).transpose(1, 2)
            features = windows.reshape(windows.shape[0], -1)
            if self.condition_indices is None:
                condition_id = 0
            else:
                condition_id = self.condition_indices[segment_idx]
            condition_ids = torch.full((features.shape[0],), condition_id, dtype=torch.long)

            feature_segments.append(features)
            condition_id_segments.append(condition_ids)
            target_segments.append(effort_oneleg[history_steps - 1:])

        if not feature_segments:
            raise ValueError("没有足够的数据构造历史窗口样本，请检查 CSV 数据长度。")

        self.features = torch.cat(feature_segments, dim=0).to(device)
        self.condition_ids = torch.cat(condition_id_segments, dim=0).to(device)
        self.targets = torch.cat(target_segments, dim=0).to(device)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.condition_ids[idx], self.targets[idx]


class ActuatorNetwork(nn.Module):
    def __init__(
        self,
        feature_dim=10,
        output_dim=1,
        hidden_dim=32,
        hidden_layers=3,
        num_conditions=1,
        embedding_dim=8,
        use_condition_embedding=True,
    ):
        super(ActuatorNetwork, self).__init__()
        self.use_condition_embedding = use_condition_embedding
        self.embedding_dim = embedding_dim if use_condition_embedding else 0
        self.num_conditions = max(1, num_conditions)

        if self.use_condition_embedding:
            self.condition_embedding = nn.Embedding(self.num_conditions, embedding_dim)
        else:
            self.condition_embedding = nn.Embedding(1, 1)

        input_dim = feature_dim + self.embedding_dim
        layers = [nn.Linear(input_dim, hidden_dim), nn.Softsign()]

        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Softsign()])

        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, features, condition_ids):
        if self.use_condition_embedding:
            condition_latent = self.condition_embedding(condition_ids)
            features = torch.cat((features, condition_latent), dim=1)
        return self.model(features)


def collect_csv_files(data_dirs):
    csv_files = []
    for data_dir in data_dirs:
        csv_files.extend(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    return sorted(csv_files)


def exclude_csv_files(csv_files):
    kept_files = []
    excluded_files = []
    for idx, file_path in enumerate(csv_files, start=1):
        if idx in EXCLUDED_CSV_INDICES:
            excluded_files.append((idx, file_path))
        else:
            kept_files.append(file_path)
    return kept_files, excluded_files


def safe_test_filename(file_path):
    relative_path = os.path.relpath(file_path, SCRIPT_DIR)
    safe_name = relative_path.replace(os.sep, "__").replace(".csv", "")
    return f"test_{safe_name}.csv"


def split_file_data(file_path, row_limit=None):
    file_data = pd.read_csv(file_path)
    missing_cols = [col for col in DATA_COLS if col not in file_data.columns]
    if missing_cols:
        if 'CMD1' in missing_cols and 'POSITION' in file_data.columns:
            file_data = file_data.rename(columns={'POSITION': 'CMD1'})
        else:
            raise ValueError(f"{file_path} 缺少列: {missing_cols}")

    file_data_filtered = file_data[DATA_COLS].dropna().reset_index(drop=True)
    if row_limit is not None and row_limit > 0:
        file_data_filtered = file_data_filtered.iloc[:row_limit].reset_index(drop=True)

    file_size = len(file_data_filtered)
    if file_size < HISTORY_STEPS * 3:
        raise ValueError(f"{file_path} 有效数据太少: {file_size} 行")

    train_end = int(file_size * TRAIN_RATIO)
    val_end = int(file_size * (TRAIN_RATIO + VAL_RATIO))

    train_df = file_data_filtered.iloc[:train_end]
    val_df = file_data_filtered.iloc[train_end:val_end]
    test_df = file_data_filtered.iloc[val_end:]
    return train_df, val_df, test_df


def get_rows_per_file(csv_count):
    if MAX_TOTAL_ROWS <= 0:
        return None
    return max(HISTORY_STEPS * 3, int(np.ceil(MAX_TOTAL_ROWS / csv_count)))


def build_condition_map(csv_files):
    return {os.path.relpath(file_path, SCRIPT_DIR): idx for idx, file_path in enumerate(csv_files)}


def save_condition_metadata(condition_map, feature_dim, model_input_dim):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(TEST_DATA_DIR, exist_ok=True)
    condition_items = [
        {"condition_id": condition_id, "source_file": source_file}
        for source_file, condition_id in sorted(condition_map.items(), key=lambda item: item[1])
    ]
    pd.DataFrame(condition_items).to_csv(os.path.join(MODEL_DIR, "condition_map.csv"), index=False)
    pd.DataFrame(condition_items).to_csv(os.path.join(TEST_DATA_DIR, "condition_map.csv"), index=False)

    config = {
        "history_steps": HISTORY_STEPS,
        "base_input_dim": feature_dim,
        "feature_dim": feature_dim,
        "input_dim": model_input_dim,
        "condition_encoding_type": "embedding" if USE_CONDITION_ENCODING else "none",
        "use_condition_encoding": USE_CONDITION_ENCODING,
        "num_conditions": len(condition_map),
        "condition_embedding_dim": CONDITION_EMBEDDING_DIM if USE_CONDITION_ENCODING else 0,
        "hidden_dim": HIDDEN_DIM,
        "hidden_layers": HIDDEN_LAYERS,
        "condition_map": condition_map,
    }
    with open(os.path.join(MODEL_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_mixed_condition_splits(csv_files):
    rows_per_file = get_rows_per_file(len(csv_files))
    if rows_per_file is None:
        print("数据采样: 使用全部数据")
    else:
        print(f"数据采样: 每个 CSV 最多取 {rows_per_file} 行，总量目标约 {MAX_TOTAL_ROWS} 行")

    train_segments = []
    val_segments = []
    test_segments = []
    test_frames = []
    split_info = []

    os.makedirs(TEST_DATA_DIR, exist_ok=True)

    for file_path in csv_files:
        train_df, val_df, test_df = split_file_data(file_path, rows_per_file)

        train_segments.append(train_df.values)
        val_segments.append(val_df.values)
        test_segments.append(test_df.values)
        test_frames.append(test_df.assign(source_file=os.path.relpath(file_path, SCRIPT_DIR)))

        test_file_path = os.path.join(TEST_DATA_DIR, safe_test_filename(file_path))
        test_df.to_csv(test_file_path, index=False)

        split_info.append({
            "file": os.path.relpath(file_path, SCRIPT_DIR),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "test_path": test_file_path,
        })

    combined_test_df = pd.concat(test_frames, ignore_index=True)
    combined_test_df.to_csv(COMBINED_TEST_PATH, index=False)

    split_info_path = os.path.join(TEST_DATA_DIR, "split_info.csv")
    pd.DataFrame(split_info).to_csv(split_info_path, index=False)

    return train_segments, val_segments, test_segments, split_info_path


all_csv_files = collect_csv_files(DATA_DIRS)
if not all_csv_files:
    raise FileNotFoundError(f"没有在数据目录中找到 CSV: {DATA_DIRS}")

csv_files, excluded_files = exclude_csv_files(all_csv_files)
if not csv_files:
    raise ValueError("排除指定 CSV 后没有剩余训练数据。")

print("数据目录:")
for data_dir in DATA_DIRS:
    print(f"  {data_dir}")
print(f"找到 CSV 文件数: {len(all_csv_files)}")
print(f"参与训练/测试 CSV 文件数: {len(csv_files)}")
if excluded_files:
    print("排除的 CSV 文件:")
    for idx, file_path in excluded_files:
        print(f"  第 {idx} 条: {os.path.relpath(file_path, SCRIPT_DIR)}")

condition_map = build_condition_map(csv_files)
condition_indices = [condition_map[os.path.relpath(file_path, SCRIPT_DIR)] for file_path in csv_files]
num_conditions = len(condition_map) if USE_CONDITION_ENCODING else 1
feature_dim = HISTORY_STEPS * 2
model_input_dim = feature_dim + (CONDITION_EMBEDDING_DIM if USE_CONDITION_ENCODING else 0)
save_condition_metadata(condition_map, feature_dim, model_input_dim)
print(f"工况编码: {'Embedding开启' if USE_CONDITION_ENCODING else '关闭'}")
print(f"模型输入维度: {model_input_dim} = 历史误差 {feature_dim} + 工况Embedding {CONDITION_EMBEDDING_DIM if USE_CONDITION_ENCODING else 0}")
print(f"网络规模: hidden_dim={HIDDEN_DIM}, hidden_layers={HIDDEN_LAYERS}")

train_segments, val_segments, test_segments, split_info_path = load_mixed_condition_splits(csv_files)
print(f"训练原始行数: {sum(len(x) for x in train_segments)}")
print(f"验证原始行数: {sum(len(x) for x in val_segments)}")
print(f"测试原始行数: {sum(len(x) for x in test_segments)}")
print(f"测试集已保存到: {TEST_DATA_DIR}")
print(f"合并测试集: {COMBINED_TEST_PATH}")
print(f"切分明细: {split_info_path}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

dataset_condition_indices = condition_indices if USE_CONDITION_ENCODING else None
train_dataset = RobotDataset(train_segments, device=device, condition_indices=dataset_condition_indices)
val_dataset = RobotDataset(val_segments, device=device, condition_indices=dataset_condition_indices)
test_dataset = RobotDataset(test_segments, device=device, condition_indices=dataset_condition_indices)
print(f"训练窗口样本数: {len(train_dataset)}")
print(f"验证窗口样本数: {len(val_dataset)}")
print(f"测试窗口样本数: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

actuator_net = ActuatorNetwork(
    feature_dim=feature_dim,
    output_dim=1,
    hidden_dim=HIDDEN_DIM,
    hidden_layers=HIDDEN_LAYERS,
    num_conditions=num_conditions,
    embedding_dim=CONDITION_EMBEDDING_DIM,
    use_condition_embedding=USE_CONDITION_ENCODING,
).to(device)
optimizer = torch.optim.Adam(actuator_net.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
writer = SummaryWriter(LOG_DIR)

start_time = time.time()
for epoch in tqdm(range(EPOCHS), desc="Training Progress", unit="epoch"):
    actuator_net.train()
    train_loss = 0.0
    for batch_features, batch_condition_ids, batch_outputs in train_loader:
        optimizer.zero_grad()
        predictions = actuator_net(batch_features, batch_condition_ids)
        loss = loss_fn(predictions, batch_outputs)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)
    writer.add_scalar("Loss/Train", train_loss, epoch)

    actuator_net.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_features, batch_condition_ids, batch_outputs in val_loader:
            predictions = actuator_net(batch_features, batch_condition_ids)
            loss = loss_fn(predictions, batch_outputs)
            val_loss += loss.item()

    val_loss /= len(val_loader)
    writer.add_scalar("Loss/Validation", val_loss, epoch)

    if epoch % 10 == 0:
        elapsed_time = time.time() - start_time
        print(
            f"Epoch {epoch}/{EPOCHS}, Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}, Time Elapsed: {elapsed_time:.2f}s"
        )

    if (epoch + 1) % 100 == 0:
        model_path = os.path.join(MODEL_DIR, f"actuator_network_epoch_{epoch + 1}.pt")
        scripted_model = torch.jit.script(actuator_net)
        scripted_model.save(model_path)
        print(f"Saved model checkpoint at epoch {epoch + 1} to {model_path}")

scripted_model = torch.jit.script(actuator_net)
scripted_model.save(FINAL_MODEL_PATH)
print(f"Final model saved as {FINAL_MODEL_PATH}")

with torch.no_grad():
    actuator_net.eval()
    test_loss = 0.0
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    for batch_features, batch_condition_ids, batch_outputs in test_loader:
        predictions = actuator_net(batch_features, batch_condition_ids)
        test_loss += loss_fn(predictions, batch_outputs).item()
    test_loss /= len(test_loader)
print(f"Test Loss: {test_loss:.4f}")

total_time = time.time() - start_time
print(f"Total Training Time: {total_time:.2f}s")
writer.close()
