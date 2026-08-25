# 驱动器神经网络项目

执行器（驱动器）神经网络模型训练与测试工具集。

## 目录结构

```
src/
├── diablo_actuation_history.py    # 模型训练
├── test_actuator_model.py        # 模型测试
├── actuator_controller.py        # 实时控制器
├── dialblo_actuation_LSTM.py      # LSTM 模型变体
├── filter_motor_csv.py           # 巴特沃斯滤波
├── clean_motor_csv.py            # 数据清洗
├── gen_fake_csv.py               # 生成测试数据
├── torque_plot.py                # 力矩绘图
├── data/                         # 训练数据
├── test_data/                   # 测试数据
├── models/                       # 保存的模型
├── logs/                         # TensorBoard 日志
└── log_tensor/                   # 历史训练日志
```

---
## 0. environment
```bash
uv venv .venv --python 3.10 
source .venv/bin/activate
```

## 1. diablo_actuation_history.py

**模型训练脚本**:
```bash 
uv run src/diablo_actuation_history.py
```

**主要参数** (可通过环境变量配置):
| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `ACTUATOR_DATA_DIRS` | `src/data/8.22/` | 训练数据目录 |
| `ACTUATOR_EPOCHS` | `2000` | 训练轮数 |
| `ACTUATOR_BATCH_SIZE` | `4096` | 批大小 |
| `ACTUATOR_USE_CONDITION_ENCODING` | `1` | 启用工况编码 |
| `ACTUATOR_HIDDEN_DIM` | `32` | 隐藏层维度 |

**输出**:
- `src/models/actuator_network_final.pt` - 最终模型
- `src/models/actuator_network_epoch_*.pt` - 每100轮保存的检查点
- `src/models/model_config.json` - 模型配置
- `src/models/condition_map.csv` - 工况映射表
- `src/logs/` - TensorBoard 日志

---

## 2. test_actuator_model.py

**模型测试脚本**:
```bash
uv run src/test_actuator_model.py
```

**主要参数**:
| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `ACTUATOR_MODEL_PATH` | `src/models/actuator_network_final.pt` | 模型路径 |
| `ACTUATOR_TEST_DATA_PATH` | `src/test_data/test_dataset_combined.csv` | 测试数据 |

**输出** (`src/test_results/`):
- `correlation_plot.png` - 预测值与真实值相关性图
- `time_series_comparison.png` - 时序对比图
- `error_distribution.png` - 误差分布直方图
- `residuals.png` / `residuals_percent.png` - 残差图
- `mae_plot.png` / `rmse_plot.png` - MAE/RMSE 时序图
- `metrics_by_condition.csv` - 按工况分类的指标

---

## 3. actuator_controller.py

**功能**: 基于训练模型的实时自适应控制

**用法**:
```bash
uv run src/actuator_controller.py
```

**主要类**:
- `MotorStateBuffer` - 电机状态环形缓冲区（保存最近5步历史）
- `AdaptiveMotorController` - 自适应控制器，使用神经网络补偿误差

**核心逻辑**: 读取电机状态 → 构建时序输入 → 神经网络预测误差 → 叠加补偿力矩

---

## 4. dialblo_actuation_LSTM.py

**功能**: LSTM 架构的执行器模型（与主模型架构不同）

**用法**:
```bash
uv run src/dialblo_actuation_LSTM.py
```

**说明**: 实验性 LSTM 实现，用于对比不同模型架构的效果。

---

## 5. filter_motor_csv.py

**功能**: 使用巴特沃斯低通滤波器对电机数据进行滤波去噪

**数据0延迟滤波处理脚本**:
```bash
uv run src/filter_motor_csv.py --input <输入csv> --output <输出csv> --cutoff 5.0
```

**主要参数**:
| 参数 | 说明 |
|------|------|
| `--input` | 输入 CSV 文件或目录 |
| `--output` | 输出目录 |
| `--cutoff` | 截止频率 (Hz)，默认 5.0 |
| `--fs` | 采样频率 (Hz)，默认 1000 |
| `--order` | 滤波器阶数，默认 4 |

**输出**: 滤波后的 CSV 文件 + 可选的对比绘图

---

## 6. clean_motor_csv.py

**功能**: 清洗电机数据（去除机器人复位期间的噪声数据）

**用法**:
```bash
uv run src/clean_motor_csv.py --input <输入csv> --output <输出csv> --reset-time 60
```

**主要参数**:
| 参数 | 说明 |
|------|------|
| `--input` | 输入 CSV 文件或目录 |
| `--output` | 输出目录 |
| `--reset-time` | 机器人复位时间点 (秒)，默认 60 |
| `--start-time` | 数据起始时间 (秒)，默认 0 |

**功能**: 去除复位前后噪声数据，按指定起始时间裁剪

---

## 7. gen_fake_csv.py

**功能**: 生成模拟的假数据用于测试

**用法**:
```bash
uv run src/gen_fake_csv.py
```

**输出**: `src/data/` 目录下生成 6 个 CSV 文件，包含 1000 条模拟的 position/velocity/effort 数据

---

## 8. torque_plot.py

**功能**: 绘制力矩相关数据

**用法**:
```bash
uv run src/torque_plot.py
```

**说明**: 读取 `src/data/` 下的所有 CSV 文件并绘制力矩图表

---

## 常用工作流

### 完整训练+测试流程
```bash
# 1. 训练模型
uv run src/diablo_actuation_history.py

# 2. 查看训练过程
uv run tensorboard --logdir src/logs

# 3. 测试模型
uv run src/test_actuator_model.py

# 4. 查看测试结果
ls src/test_results/
```

### 数据预处理流程
```bash
# 1. 滤波去噪
uv run src/filter_motor_csv.py --input data/raw --output data/filtered

# 2. 清洗数据
uv run src/clean_motor_csv.py --input data/filtered --output data/cleaned
```

### 使用不同数据集训练
```bash
ACTUATOR_DATA_DIRS="data/dataset1:data/dataset2" uv run src/diablo_actuation_history.py
```
