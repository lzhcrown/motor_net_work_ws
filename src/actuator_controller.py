#!/usr/bin/env python3
"""
adaptive_motor_controller.py - 自适应电机控制器
结合神经网络前馈 + 在线负载估计
"""
import matplotlib.pyplot as plt
import torch
import numpy as np
import time
import csv
from collections import deque


class MotorStateBuffer:
    """维护历史状态缓冲区，用于构造网络输入"""
    
    def __init__(self, history_steps=5):
        self.history_steps = history_steps
        # 存储 [pos_error, vel_error] 对
        self.buffer = deque(maxlen=history_steps)
        
    def reset(self):
        self.buffer.clear()
        
    def push(self, pos_error, vel_error):
        """添加新的误差值"""
        self.buffer.append([pos_error, vel_error])
        
    def is_ready(self):
        """是否有足够的历史数据"""
        return len(self.buffer) == self.history_steps
        
    def get_input(self):
        """
        获取神经网络输入 [10] = 5步历史 × 2维误差
        返回: numpy array [10] 或 None（数据不足）
        """
        if not self.is_ready():
            return None
        
        # 展平为 [10]
        return np.array(self.buffer).flatten()
    
    def initialize_static(self, pos_error, vel_error):
        """用静态值填充历史（启动时使用）"""
        for _ in range(self.history_steps):
            self.push(pos_error, vel_error)


class AdaptiveMotorController:
    """
    自适应电机控制器
    神经网络前馈 + 积分型负载估计
    """
    
    def __init__(self, model_path, device="cpu", 
                 adaptation_gain=0.01,
                 load_estimate_limit=5.0,
                 history_steps=5):
        """
        参数:
            model_path: TorchScript模型路径
            device: 运行设备
            adaptation_gain: 负载估计自适应增益（越小越平滑，越大响应越快）
            load_estimate_limit: 负载估计限幅（防止积分饱和）
            history_steps: 历史步数（必须与训练时一致）
        """
        # 加载模型
        self.device = torch.device(device)
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        print(f"Loaded model from {model_path}")
        
        # 自适应参数
        self.adaptation_gain = adaptation_gain
        self.load_estimate_limit = load_estimate_limit
        
        # 状态
        self.load_estimate = 0.0      # 当前负载估计
        self.state_buffer = MotorStateBuffer(history_steps)
        
        # 调试数据
        self.debug_log = []           # 记录控制过程
        
    def reset(self):
        """重置控制器状态"""
        self.load_estimate = 0.0
        self.state_buffer.reset()
        self.debug_log.clear()
        print("Controller reset")
        
    def prepare_input(self, position, velocity, action):
        """
        构造神经网络输入
        参数:
            position: 当前位置
            velocity: 当前速度  
            action: 期望位置（目标）
        返回:
            torch tensor [1, 10] 或 None（历史不足）
        """
        # 计算误差（与训练时一致）
        desired_pos = action
        desired_vel = 0.0  # 期望速度为0
        
        pos_error = desired_pos - position
        vel_error = desired_vel - velocity
        
        # 更新历史缓冲区
        self.state_buffer.push(pos_error, vel_error)
        
        if not self.state_buffer.is_ready():
            return None
            
        # 构造输入
        input_array = self.state_buffer.get_input()
        input_tensor = torch.tensor(input_array, dtype=torch.float32, device=self.device)
        return input_tensor.unsqueeze(0)  # [1, 10]
        
    def update(self, position, velocity, action, measured_effort=None, dt=0.01):
        """
        控制更新（每周期调用一次）
        
        参数:
            position: 当前电机位置
            velocity: 当前电机速度
            action: 目标位置（来自上层控制器）
            measured_effort: 实际测量的力矩（用于自适应，可选）
            dt: 时间步长（秒）
            
        返回:
            total_torque: 总输出力矩
            info: 调试信息字典
        """
        # 构造网络输入
        model_input = self.prepare_input(position, velocity, action)
        
        # 神经网络前馈预测
        if model_input is not None:
            with torch.no_grad():
                model_pred = self.model(model_input).item()
        else:
            # 历史不足，返回0（启动阶段）
            model_pred = 0.0
        
        # 自适应负载估计（如果有测量值）
        if measured_effort is not None:
            # 预测与实际差异 = 未建模负载
            prediction_error = measured_effort - model_pred
            
            # 积分更新（低通滤波效果）
            self.load_estimate += self.adaptation_gain * prediction_error
            
            # 限幅防止饱和
            self.load_estimate = np.clip(
                self.load_estimate, 
                -self.load_estimate_limit, 
                self.load_estimate_limit
            )
        
        # 总输出 = 前馈 + 负载补偿
        total_torque = model_pred + self.load_estimate
        
        # 打包调试信息
        info = {
            'timestamp': time.time(),
            'position': position,
            'velocity': velocity,
            'action': action,
            'pos_error': action - position,
            'vel_error': -velocity,
            'model_pred': model_pred,
            'load_estimate': self.load_estimate,
            'measured_effort': measured_effort,
            'total_torque': total_torque,
            'prediction_error': measured_effort - model_pred if measured_effort else None,
        }
        
        self.debug_log.append(info)
        
        return total_torque, info
    
    def get_load_estimate(self):
        """获取当前负载估计值"""
        return self.load_estimate
    
    def save_log(self, filepath):
        """保存控制日志到CSV"""
        if not self.debug_log:
            print("No data to save")
            return
            
        keys = self.debug_log[0].keys()
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.debug_log)
        print(f"Saved control log to {filepath}")


def demo_simulation():
    """
    演示：用模拟数据测试控制器
    """
    print("=" * 60)
    print("自适应电机控制器演示")
    print("=" * 60)
    
    # 创建控制器
    controller = AdaptiveMotorController(
        model_path="/home/bit/ycw/motor_net_ws/src/models/actuator_network_final.pt",
        device="cpu",
        adaptation_gain=0.05,      # 响应速度
        load_estimate_limit=3.0,   # 最大估计负载
    )
    
    # 模拟参数
    dt = 0.01  # 100Hz
    duration = 5.0  # 5秒
    steps = int(duration / dt)
    
    # 模拟一个"突然加负载"的场景
    # 前2秒空载，后3秒加1.5N·m恒定负载
    
    print(f"\n运行模拟: {duration}秒，{steps}步")
    print("场景: 0-2秒空载，2-5秒加1.5N·m负载\n")
    
    # 初始化
    position = 0.0
    velocity = 0.0
    action = 0.5 * np.sin(2 * np.pi * 0.5 * np.arange(steps) * dt)  # 0.5Hz正弦目标
    
    # 预填充历史缓冲区（避免启动延迟）
    controller.state_buffer.initialize_static(
        pos_error=action[0] - position,
        vel_error=-velocity
    )
    
    for i in range(steps):
        t = i * dt
        current_action = action[i]
        
        # 模拟外部负载（2秒后突然加上）
        external_load = 1.5 if t > 2.0 else 0.0
        
        # 模拟电机响应（简化模型）
        # 实际电机：tau = J*a + B*v + friction + load
        # 这里简化为：测量力矩 = 控制器输出 + 负载（假设完美执行）
        # 实际系统中这里应该是传感器读数
        
        # 控制器更新
        # 注意：measured_effort 应该是传感器反馈，这里用模拟值
        measured = controller.update(
            position=position,
            velocity=velocity,
            action=current_action,
            measured_effort=None,  # 启动阶段无测量，纯前馈
            dt=dt
        )[0] + external_load  # 模拟实际力矩
        
        # 更新控制器（现在有"测量值"了）
        total_torque, info = controller.update(
            position=position,
            velocity=velocity,
            action=current_action,
            measured_effort=measured,  # 现在传入测量值用于自适应
            dt=dt
        )
        
        # 模拟电机动力学（积分得到新状态）
        # 简化为：加速度 = (力矩 - 负载) / 惯量
        inertia = 0.1
        damping = 0.5
        accel = (total_torque - external_load - damping * velocity) / inertia
        velocity += accel * dt
        position += velocity * dt
        
        # 打印关键帧
        if i % 100 == 0:  # 每1秒
            print(f"t={t:5.2f}s | "
                  f"pos={position:6.3f} | "
                  f"target={current_action:6.3f} | "
                  f"model_pred={info['model_pred']:6.3f} | "
                  f"load_est={info['load_estimate']:6.3f} | "
                  f"total_out={total_torque:6.3f} | "
                  f"actual_load={external_load:4.1f}")
    
    # 保存日志
    controller.save_log("/home/bit/ycw/motor_net_ws/src/control_log.csv")
    
    print(f"\n最终负载估计: {controller.get_load_estimate():.3f} N·m")
    print(f"实际负载: 1.5 N·m (2秒后)")
    print(f"估计误差: {abs(controller.get_load_estimate() - 1.5):.3f} N·m")
    
    print("\n" + "=" * 60)
    print("演示完成，日志已保存")
    print("=" * 60)


def real_time_control_loop():
    """
    实际部署模板（伪代码）
    """
    controller = AdaptiveMotorController(
        model_path="/home/bit/ycw/motor_net_ws/src/models/actuator_network_final.pt",
        adaptation_gain=0.01,  # 根据实际系统调整
    )
    
    # 预填充缓冲区
    initial_pos = read_motor_position()
    initial_vel = read_motor_velocity()
    initial_action = get_target_from_policy()  # 来自上层RL策略或遥控器
    
    controller.state_buffer.initialize_static(
        pos_error=initial_action - initial_pos,
        vel_error=-initial_vel
    )
    
    print("控制循环启动，按Ctrl+C停止")
    
    try:
        while True:
            # 1. 读取传感器
            pos = read_motor_position()
            vel = read_motor_velocity()
            effort = read_motor_effort()  # 电流传感器或力矩传感器
            
            # 2. 获取目标（来自上层控制器）
            action = get_target_from_policy()
            
            # 3. 计算控制量
            torque_cmd, info = controller.update(
                position=pos,
                velocity=vel,
                action=action,
                measured_effort=effort,
                dt=0.01
            )
            
            # 4. 发送到电机
            send_torque_command(torque_cmd)
            
            # 5. 可选：记录日志、检查安全限幅等
            
            time.sleep(0.01)  # 100Hz
            
    except KeyboardInterrupt:
        print("控制循环停止")
        controller.save_log("control_session.csv")


# 占位函数（实际部署时替换为硬件接口）
def read_motor_position(): return 0.0
def read_motor_velocity(): return 0.0
def read_motor_effort(): return 0.0
def get_target_from_policy(): return 0.0
def send_torque_command(torque): pass


if __name__ == "__main__":
    # 运行演示
    demo_simulation()
    
    # 实际部署时注释掉上面，用这个：
    # real_time_control_loop()
    def plot_results(log_filepath=None, controller=None, save_path=None):
    # """
    #  可视化控制结果
    #  可以从CSV文件加载，或直接用controller的debug_log
    # """
    
    # 加载数据
    if controller is not None and controller.debug_log:
        data = controller.debug_log
    elif log_filepath is not None:
        df = pd.read_csv(log_filepath)
        data = df.to_dict('records')
    else:
        print("No data provided for plotting")
        return
    
    # 提取时间序列
    times = [d['timestamp'] for d in data]
    # 转换为相对时间（秒）
    t0 = times[0]
    times = [(t - t0) for t in times]
    
    # 创建图形
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Adaptive Motor Controller - Control Performance', fontsize=14)
    
    # 1. 位置跟踪
    ax = axes[0, 0]
    ax.plot(times, [d['position'] for d in data], 'b-', label='Actual Position', linewidth=1)
    ax.plot(times, [d['action'] for d in data], 'r--', label='Target Position', linewidth=1.5, alpha=0.8)
    ax.set_ylabel('Position (rad)')
    ax.set_title('Position Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 速度
    ax = axes[0, 1]
    ax.plot(times, [d['velocity'] for d in data], 'g-', label='Velocity', linewidth=1)
    ax.set_ylabel('Velocity (rad/s)')
    ax.set_title('Motor Velocity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 力矩分解（核心图）
    ax = axes[1, 0]
    ax.plot(times, [d['model_pred'] for d in data], 'b-', label='NN Prediction (Feedforward)', linewidth=1.5)
    ax.plot(times, [d['load_estimate'] for d in data], 'r-', label='Load Estimate (Adaptive)', linewidth=1.5)
    ax.plot(times, [d['total_torque'] for d in data], 'k--', label='Total Output', linewidth=1, alpha=0.7)
    if data[0].get('measured_effort') is not None:
        ax.plot(times, [d['measured_effort'] for d in data], 'g:', label='Measured Effort', linewidth=1, alpha=0.6)
    ax.set_ylabel('Torque (N·m)')
    ax.set_title('Torque Components')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # 4. 预测误差
    ax = axes[1, 1]
    if data[0].get('prediction_error') is not None:
        errors = [d['prediction_error'] for d in data]
        ax.plot(times, errors, 'm-', label='Prediction Error', linewidth=1)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.set_ylabel('Error (N·m)')
        ax.set_title('NN Prediction Error (Measured - Predicted)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No measured effort data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Prediction Error (No Data)')
    
    # 5. 位置误差和速度误差（网络输入）
    ax = axes[2, 0]
    ax.plot(times, [d['pos_error'] for d in data], 'b-', label='Position Error', linewidth=1)
    ax.plot(times, [d['vel_error'] for d in data], 'r-', label='Velocity Error', linewidth=1)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error')
    ax.set_title('Control Errors (NN Input)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. 负载估计收敛过程
    ax = axes[2, 1]
    ax.plot(times, [d['load_estimate'] for d in data], 'r-', label='Estimated Load', linewidth=2)
    # 如果知道实际负载（模拟时），可以画出来对比
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Load (N·m)')
    ax.set_title('Load Estimation Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def compare_with_without_adaptation():
    """
    对比实验：有自适应 vs 无自适应（纯前馈）
    展示自适应控制的优势
    """
    print("\n" + "=" * 60)
    print("对比实验：自适应 vs 纯前馈")
    print("=" * 60)
    
    dt = 0.01
    duration = 5.0
    steps = int(duration / dt)
    
    # 场景：2秒后加1.5N·m负载
    def run_simulation(use_adaptation):
        controller = AdaptiveMotorController(
            model_path="/home/bit/ycw/motor_net_ws/src/models/actuator_network_final.pt",
            device="cpu",
            adaptation_gain=0.05 if use_adaptation else 0.0,  # 0 = 无自适应
            load_estimate_limit=3.0,
        )
        
        position, velocity = 0.0, 0.0
        action = 0.5 * np.sin(2 * np.pi * 0.5 * np.arange(steps) * dt)
        
        controller.state_buffer.initialize_static(
            pos_error=action[0] - position,
            vel_error=-velocity
        )
        
        for i in range(steps):
            t = i * dt
            external_load = 1.5 if t > 2.0 else 0.0
            
            # 模拟测量（带噪声）
            measured = controller.update(
                position=position,
                velocity=velocity,
                action=action[i],
                measured_effort=None,
                dt=dt
            )[0] + external_load + np.random.normal(0, 0.05)  # 加噪声
            
            torque_cmd, _ = controller.update(
                position=position,
                velocity=velocity,
                action=action[i],
                measured_effort=measured,
                dt=dt
            )
            
            # 简化动力学
            inertia, damping = 0.1, 0.5
            accel = (torque_cmd - external_load - damping * velocity) / inertia
            velocity += accel * dt
            position += velocity * dt
        
        return controller.debug_log
    
    # 运行两个实验
    print("运行: 纯前馈控制 (adaptation_gain=0)...")
    log_no_adapt = run_simulation(use_adaptation=False)
    
    print("运行: 自适应控制 (adaptation_gain=0.05)...")
    log_adapt = run_simulation(use_adaptation=True)
    
    # 可视化对比
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Adaptive vs Feedforward Only Control', fontsize=14)
    
    t0 = log_no_adapt[0]['timestamp']
    t_no = [(d['timestamp'] - t0) for d in log_no_adapt]
    t_ad = [(d['timestamp'] - t0) for d in log_adapt]
    
    # 位置跟踪对比
    ax = axes[0, 0]
    ax.plot(t_no, [d['position'] for d in log_no_adapt], 'b-', label='Feedforward Only', alpha=0.7)
    ax.plot(t_ad, [d['position'] for d in log_adapt], 'r-', label='With Adaptation', alpha=0.7)
    ax.plot(t_no, [d['action'] for d in log_no_adapt], 'k--', label='Target', linewidth=1.5)
    ax.axvline(x=2.0, color='g', linestyle=':', alpha=0.5, label='Load Added')
    ax.set_ylabel('Position (rad)')
    ax.set_title('Position Tracking Performance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 跟踪误差对比
    ax = axes[0, 1]
    error_no = [abs(d['position'] - d['action']) for d in log_no_adapt]
    error_ad = [abs(d['position'] - d['action']) for d in log_adapt]
    ax.plot(t_no, error_no, 'b-', label='Feedforward Error', alpha=0.7)
    ax.plot(t_ad, error_ad, 'r-', label='Adaptive Error', alpha=0.7)
    ax.axvline(x=2.0, color='g', linestyle=':', alpha=0.5)
    ax.set_ylabel('Tracking Error (rad)')
    ax.set_title('Absolute Tracking Error')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 输出力矩对比
    ax = axes[1, 0]
    ax.plot(t_no, [d['total_torque'] for d in log_no_adapt], 'b-', label='Feedforward Output', alpha=0.7)
    ax.plot(t_ad, [d['total_torque'] for d in log_adapt], 'r-', label='Adaptive Output', alpha=0.7)
    ax.axvline(x=2.0, color='g', linestyle=':', alpha=0.5)
    ax.axhline(y=1.5, color='g', linestyle='--', alpha=0.3, label='Actual Load')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Torque (N·m)')
    ax.set_title('Controller Output')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 负载估计（只有自适应有）
    ax = axes[1, 1]
    ax.plot(t_ad, [d['load_estimate'] for d in log_adapt], 'r-', label='Estimated Load', linewidth=2)
    ax.axhline(y=1.5, color='g', linestyle='--', alpha=0.5, label='Actual Load (1.5 N·m)')
    ax.axvline(x=2.0, color='g', linestyle=':', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Load (N·m)')
    ax.set_title('Load Estimation (Adaptive Only)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/bit/ycw/motor_net_ws/src/comparison_adaptive_vs_feedforward.png', dpi=150)
    print("Saved comparison plot")
    plt.show()
    
    # 打印统计
    print("\n统计对比 (2秒后，有负载阶段):")
    idx_2s = int(2.0 / dt)
    
    def stats(log, start_idx):
        errors = [abs(d['position'] - d['action']) for d in log[start_idx:]]
        return np.mean(errors), np.max(errors)
    
    mean_err_no, max_err_no = stats(log_no_adapt, idx_2s)
    mean_err_ad, max_err_ad = stats(log_adapt, idx_2s)
    
    print(f"纯前馈: 平均误差={mean_err_no:.4f} rad, 最大误差={max_err_no:.4f} rad")
    print(f"自适应: 平均误差={mean_err_ad:.4f} rad, 最大误差={max_err_ad:.4f} rad")
    print(f"改善: {(mean_err_no - mean_err_ad) / mean_err_no * 100:.1f}%")


# 修改后的主程序
if __name__ == "__main__":
    # 运行基础演示
    demo_simulation()
    
    # 可视化结果
    print("\n生成可视化图表...")
    plot_results(
        controller=None,  # 会用demo_simulation保存的log
        log_filepath="/home/bit/ycw/motor_net_ws/src/control_log.csv",
        save_path="/home/bit/ycw/motor_net_ws/src/control_performance.png"
    )
    
    # 运行对比实验（可选，注释掉可以跳过）
    # compare_with_without_adaptation()