import json
import time

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def resolve_project_path(path_value):
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_DIR, path_value)


def get_env_float(name):
    value = os.getenv(name)
    if value is None or value == "":
        return None
    return float(value)


def apply_optional_ylim(ax, env_name):
    ymax = get_env_float(env_name)
    if ymax is not None and ymax > 0:
        ax.set_ylim(0, ymax)


def annotate_percent_bars(ax, bars, values):
    y_min, y_max = ax.get_ylim()
    offset = (y_max - y_min) * 0.015
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=45,
        )

# ========== 绘图中文显示配置 ==========
def setup_chinese_font():
    font_files = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',
        '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
        '/usr/share/fonts/truetype/arphic/uming.ttc',
    ]
    for font_file in font_files:
        if os.path.exists(font_file):
            font_manager.fontManager.addfont(font_file)
            font_name = font_manager.FontProperties(fname=font_file).get_name()
            rcParams['font.family'] = font_name
            rcParams['font.sans-serif'] = [font_name]
            return font_name

    rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei',
        'WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans'
    ]
    return rcParams['font.sans-serif'][0]


CHINESE_FONT = setup_chinese_font()
rcParams['axes.unicode_minus'] = False
print(f"Matplotlib Chinese font: {CHINESE_FONT}")

# ========== 配置 ==========
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "actuator_network_final.pt")
# DEFAULT_DATA_PATH = os.path.join(SCRIPT_DIR, "test_data", "test_dataset_combined.csv")
DEFAULT_DATA_PATH = os.path.join(SCRIPT_DIR, "csv负载", "csv负载", "robot_data_suiji_3%load_0.8幅度.csv")
MODEL_PATH = resolve_project_path(os.getenv("ACTUATOR_MODEL_PATH", DEFAULT_MODEL_PATH))
DATA_PATH = resolve_project_path(os.getenv("ACTUATOR_TEST_DATA_PATH", DEFAULT_DATA_PATH))
OUTPUT_DIR = resolve_project_path(os.getenv(
    "ACTUATOR_TEST_OUTPUT_DIR",
    os.path.join(SCRIPT_DIR, "test_results", time.strftime("%m%d%H%M"))
))

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 1. 加载模型 ==========
def load_model_config(model_path):
    config_path = os.getenv("ACTUATOR_MODEL_CONFIG_PATH")
    if config_path:
        config_path = resolve_project_path(config_path)
    else:
        config_path = os.path.join(os.path.dirname(model_path), "model_config.json")

    if not os.path.exists(config_path):
        return {
            "history_steps": 5,
            "base_input_dim": 10,
            "feature_dim": 10,
            "input_dim": 10,
            "condition_encoding_type": "none",
            "use_condition_encoding": False,
            "num_conditions": 0,
            "condition_embedding_dim": 0,
            "condition_map": {},
        }

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    print(f"Loaded model config from {config_path}")
    return config


device = torch.device("cpu")
model_config = load_model_config(MODEL_PATH)
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()
print(f"Loaded model from {MODEL_PATH}")
print(f"Model input dim: {model_config.get('input_dim', 10)}, condition encoding: {model_config.get('use_condition_encoding', False)}")

# ========== 2. 数据预处理（必须与训练时完全一致） ==========
def preprocess_data(csv_path):
    """
    读取CSV并按训练时的逻辑预处理
    返回: inputs [N, 4], efforts [N, 1]
    """
    data = pd.read_csv(csv_path)
    
    # 与 diablo_actuation_history.py 保持一致：T1=力矩, S1=位置, Q1=速度, CMD1=期望位置
    if 'POSITION' in data.columns and 'CMD1' not in data.columns:
        data = data.rename(columns={'POSITION': 'CMD1'})
    training_cols = ['T1', 'S1', 'Q1', 'CMD1']
    old_ros_cols = [
        '/rl/robot_state/joint_states/position[0]',
        '/rl/robot_state/joint_states/velocity[0]',
        '/rl/robot_state/actions[0]',
        '/rl/robot_state/joint_states/effort[0]',
    ]

    segment_names = []
    if all(col in data.columns for col in training_cols):
        segments = []
        groups = data.groupby('source_file', sort=False) if 'source_file' in data.columns else [(os.path.basename(csv_path), data)]
        for source_file, group in groups:
            data_full = group[training_cols].dropna().values
            if len(data_full) >= 5:
                # 转成测试构造函数需要的顺序：[position, velocity, action, effort]
                segments.append(data_full[:, [1, 2, 3, 0]])
                segment_names.append(str(source_file))
    elif all(col in data.columns for col in old_ros_cols):
        segments = [data[old_ros_cols].dropna().values]
        segment_names = [os.path.basename(csv_path)]
    else:
        raise ValueError(f"CSV列不匹配，至少需要 {training_cols} 或旧ROS列名。当前列: {list(data.columns)}")

    if not segments:
        raise ValueError("测试数据不足，无法构造5步历史窗口。")
    return segments, segment_names

# ========== 3. 构造时序输入（复制RobotDataset逻辑） ==========
def create_sequences(input_segments, segment_names, config):
    """
    将原始数据转换为模型输入格式。
    input_segments: 每段为 [N, 4] = [position, velocity, action, effort]
    返回: history_features, condition_ids, actual_efforts。
    """
    history_steps = int(config.get('history_steps', 5))
    use_condition_encoding = bool(config.get('use_condition_encoding', False))
    condition_map = config.get('condition_map', {})

    feature_segments = []
    condition_id_segments = []
    actual_effort_segments = []

    for inputs, segment_name in zip(input_segments, segment_names):
        inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
        position = inputs_tensor[:, 0:1]
        velocity = inputs_tensor[:, 1:2]
        action = inputs_tensor[:, 2:3]
        effort = inputs_tensor[:, 3:4]

        desired_vel = action.clone()
        desired_vel[:, 0] = 0
        desired_pos = action.clone()

        pos_error = desired_pos - position
        vel_error = desired_vel - velocity
        pos_vel_error = torch.cat((pos_error, vel_error), dim=1)

        windows = pos_vel_error.unfold(0, history_steps, 1).transpose(1, 2)
        features = windows.reshape(windows.shape[0], -1)
        if use_condition_encoding:
            if segment_name not in condition_map:
                print(f"警告: 测试数据工况不在模型 condition_map 中 '{segment_name}'，使用默认 condition_id=0")
                condition_id = 0
            else:
                condition_id = int(condition_map[segment_name])
        else:
            condition_id = 0
        condition_ids = torch.full((features.shape[0],), condition_id, dtype=torch.long)

        feature_segments.append(features)
        condition_id_segments.append(condition_ids)
        actual_effort_segments.append(effort[history_steps - 1:])

    return (
        torch.cat(feature_segments, dim=0),
        torch.cat(condition_id_segments, dim=0),
        torch.cat(actual_effort_segments, dim=0),
    )

# ========== 4. 主测试流程 ==========
print(f"Loading data from {DATA_PATH}")
raw_inputs, segment_names = preprocess_data(DATA_PATH)
print(f"Raw data segments: {len(raw_inputs)}, rows: {sum(len(x) for x in raw_inputs)}")

model_inputs, condition_ids, actual_efforts = create_sequences(raw_inputs, segment_names, model_config)
print(f"Model feature inputs shape: {model_inputs.shape}")
print(f"Condition ids shape: {condition_ids.shape}")
print(f"Actual efforts shape: {actual_efforts.shape}")  # [N-4, 1]

# 推理
print("Running inference...")
with torch.no_grad():
    if model_config.get('condition_encoding_type') == 'embedding':
        predicted_efforts = model(model_inputs.to(device), condition_ids.to(device)).cpu()
    else:
        try:
            predicted_efforts = model(model_inputs.to(device), condition_ids.to(device)).cpu()
        except RuntimeError:
            predicted_efforts = model(model_inputs.to(device)).cpu()

# ========== 5. 计算精度指标 ==========
print("\n" + "="*50)
print("精度评估结果")
print("="*50)

# MSE (均方误差)
mse = torch.mean((predicted_efforts - actual_efforts) ** 2).item()
print(f"MSE (均方误差):  {mse:.6f}")

# RMSE (均方根误差)
rmse = np.sqrt(mse)
print(f"RMSE (均方根误差): {rmse:.6f}")

# MAE (平均绝对误差)
mae = torch.mean(torch.abs(predicted_efforts - actual_efforts)).item()
print(f"MAE (平均绝对误差): {mae:.6f}")

# 相对误差 (%)
EPS = 1e-6
mean_actual = torch.mean(actual_efforts).item()
mean_abs_actual = torch.mean(torch.abs(actual_efforts)).item()
rms_actual = torch.sqrt(torch.mean(actual_efforts ** 2)).item()
relative_error = (rmse / max(abs(mean_actual), EPS)) * 100
mae_percent = (mae / max(mean_abs_actual, EPS)) * 100
rmse_percent = (rmse / max(rms_actual, EPS)) * 100
print(f"相对误差(基于均值): {relative_error:.2f}%")
print(f"MAE占平均绝对实际力矩比例: {mae_percent:.2f}%")
print(f"RMSE占实际力矩RMS比例: {rmse_percent:.2f}%")

# R² 决定系数
ss_res = torch.sum((actual_efforts - predicted_efforts) ** 2).item()
ss_tot = torch.sum((actual_efforts - torch.mean(actual_efforts)) ** 2).item()
r2 = 1 - (ss_res / ss_tot)
print(f"R² 决定系数: {r2:.4f}")

# 最大误差
max_error = torch.max(torch.abs(predicted_efforts - actual_efforts)).item()
print(f"最大绝对误差: {max_error:.4f}")

# 按原始CSV/工况分别统计指标，避免MAE/RMSE图只有一个总指标柱。
condition_metrics = []
start_idx = 0
for condition_idx, (segment_name, segment) in enumerate(zip(segment_names, raw_inputs), start=1):
    sample_count = len(segment) - 5 + 1
    end_idx = start_idx + sample_count
    segment_actual = actual_efforts[start_idx:end_idx]
    segment_predicted = predicted_efforts[start_idx:end_idx]
    segment_errors = segment_predicted - segment_actual
    segment_mse = torch.mean(segment_errors ** 2).item()
    segment_rmse = np.sqrt(segment_mse)
    segment_mae = torch.mean(torch.abs(segment_errors)).item()
    segment_mean_abs_actual = torch.mean(torch.abs(segment_actual)).item()
    segment_rms_actual = torch.sqrt(torch.mean(segment_actual ** 2)).item()
    segment_mae_percent = (segment_mae / max(segment_mean_abs_actual, EPS)) * 100
    segment_rmse_percent = (segment_rmse / max(segment_rms_actual, EPS)) * 100
    condition_metrics.append({
        'condition_id': condition_idx,
        'source_file': segment_name,
        'samples': sample_count,
        'mean_abs_actual': segment_mean_abs_actual,
        'rms_actual': segment_rms_actual,
        'MAE': segment_mae,
        'RMSE': segment_rmse,
        'MAE_percent': segment_mae_percent,
        'RMSE_percent': segment_rmse_percent,
    })
    start_idx = end_idx

metrics_df = pd.DataFrame(condition_metrics)
metrics_path = os.path.join(OUTPUT_DIR, 'metrics_by_condition.csv')
metrics_df.to_csv(metrics_path, index=False)
print(f"按工况指标已保存: {metrics_path}")

print("="*50)

# ========== 6. 可视化 ==========
print("Generating plots...")

# 转换为numpy用于绘图
actual_np = actual_efforts.numpy().flatten()
predicted_np = predicted_efforts.numpy().flatten()
percentage_denominator = np.maximum(np.abs(actual_np), EPS)

# 图1: 时间序列对比
plt.figure(figsize=(12, 6))
plt.plot(actual_np, label='实际力矩', alpha=0.8, linewidth=1)
plt.plot(predicted_np, label='预测力矩', alpha=0.8, linewidth=1)
plt.xlabel('时间步 (步)')
plt.ylabel('力矩 (N·m)')
plt.title('实际力矩与预测力矩随时间变化')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/time_series_comparison.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/time_series_comparison.png")

# 图2: 散点图（相关性）
plt.figure(figsize=(8, 8))
plt.scatter(actual_np, predicted_np, alpha=0.5, s=10)
plt.plot([actual_np.min(), actual_np.max()], 
         [actual_np.min(), actual_np.max()], 
         'r--', label='理想预测')
plt.xlabel('实际力矩 (N·m)')
plt.ylabel('预测力矩 (N·m)')
plt.title(f'相关性散点图 (R²={r2:.4f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_plot.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/correlation_plot.png")

# 图3: 误差分布直方图
errors = predicted_np - actual_np
plt.figure(figsize=(10, 6))
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('预测误差 (预测值 - 实际值, N·m)')
plt.ylabel('频数 (个)')
plt.title(f'误差分布 (RMSE={rmse:.4f} N·m)')
plt.axvline(x=0, color='r', linestyle='--', label='零误差')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/error_distribution.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/error_distribution.png")

# 图4: 残差随时间变化
plt.figure(figsize=(12, 4))
plt.plot(errors, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('时间步 (步)')
plt.ylabel('残差误差 (N·m)')
plt.title('残差随时间变化')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/residuals.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/residuals.png")

# 图4b: 残差百分比随时间变化
residual_percent = (errors / percentage_denominator) * 100
residual_percent_plot = np.clip(residual_percent, -300, 300)
plt.figure(figsize=(12, 4))
plt.plot(residual_percent_plot, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('时间步 (步)')
plt.ylabel('残差百分比 (%)')
plt.title('残差百分比随时间变化 (裁剪到±300%)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/residuals_percent.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/residuals_percent.png")


# 图5: 各工况 MAE 指标图
condition_labels = metrics_df['condition_id'].astype(str)
plt.figure(figsize=(14, 6))
ax = plt.gca()
ax.bar(condition_labels, metrics_df['MAE'], color='#2A9D8F', width=0.75, label='各工况MAE')
ax.axhline(y=mae, color='#264653', linestyle='--', linewidth=1.5, label=f'总体MAE={mae:.4f} N·m')
ax.set_xlabel('工况编号')
ax.set_ylabel('平均绝对误差 (N·m)')
ax.set_title('各工况平均绝对误差 MAE')
apply_optional_ylim(ax, 'ACTUATOR_MAE_YMAX')
ax.legend()
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/mae_plot.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/mae_plot.png")

# 图6: 各工况 RMSE 指标图
plt.figure(figsize=(14, 6))
ax = plt.gca()
ax.bar(condition_labels, metrics_df['RMSE'], color='#E76F51', width=0.75, label='各工况RMSE')
ax.axhline(y=rmse, color='#264653', linestyle='--', linewidth=1.5, label=f'总体RMSE={rmse:.4f} N·m')
ax.set_xlabel('工况编号')
ax.set_ylabel('均方根误差 (N·m)')
ax.set_title('各工况均方根误差 RMSE')
apply_optional_ylim(ax, 'ACTUATOR_RMSE_YMAX')
ax.legend()
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rmse_plot.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/rmse_plot.png")

# 图7: 各工况 MAE 百分比指标图
plt.figure(figsize=(14, 6))
ax = plt.gca()
bars = ax.bar(condition_labels, metrics_df['MAE_percent'], color='#457B9D', width=0.75, label='各工况MAE百分比')
ax.axhline(y=mae_percent, color='#1D3557', linestyle='--', linewidth=1.5, label=f'总体MAE百分比={mae_percent:.2f}%')
ax.set_xlabel('工况编号')
ax.set_ylabel('MAE / 平均绝对实际力矩 (%)')
ax.set_title('各工况 MAE 百分比')
apply_optional_ylim(ax, 'ACTUATOR_MAE_PERCENT_YMAX')
annotate_percent_bars(ax, bars, metrics_df['MAE_percent'])
ax.legend()
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/mae_percent_plot.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/mae_percent_plot.png")

# 图8: 各工况 RMSE 百分比指标图
plt.figure(figsize=(14, 6))
ax = plt.gca()
bars = ax.bar(condition_labels, metrics_df['RMSE_percent'], color='#F4A261', width=0.75, label='各工况RMSE百分比')
ax.axhline(y=rmse_percent, color='#9C6644', linestyle='--', linewidth=1.5, label=f'总体RMSE百分比={rmse_percent:.2f}%')
ax.set_xlabel('工况编号')
ax.set_ylabel('RMSE / 实际力矩RMS (%)')
ax.set_title('各工况 RMSE 百分比')
apply_optional_ylim(ax, 'ACTUATOR_RMSE_PERCENT_YMAX')
annotate_percent_bars(ax, bars, metrics_df['RMSE_percent'])
ax.legend()
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rmse_percent_plot.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/rmse_percent_plot.png")

print(f"\nAll results saved to: {OUTPUT_DIR}")
