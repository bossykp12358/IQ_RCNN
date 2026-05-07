# iq_sweep_scaling.py - 扫描调制深度对PM模式性能的影响

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg') # 避免GUI报错
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import random
import torch.backends.cudnn as cudnn
from pathlib import Path

# 假设你的文件名没变
from iq_data_utils import generate_pam4_data, generate_narma10_data
# 注意：请确保这里 import 的是你修改过支持 PM 模式的 model 文件名
# 如果你的文件名是 iq_model.py，请改为 from iq_model import IQ_RCNN
try:
    from iq_model_pm import IQ_RCNN
except ImportError:
    from iq_model import IQ_RCNN

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True

def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
    """稳定的岭回归求解器"""
    lam = max(float(base_lambda), 1e-8)
    eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    XtX = X.t() @ X
    rhs = X.t() @ Y
    # 尝试 Cholesky 求解 (更快)，失败则回退到伪逆
    try:
        return torch.linalg.solve(XtX + lam * eye, rhs)
    except:
        return torch.linalg.pinv(XtX + lam * eye) @ rhs

def run_single_experiment(p, u_all, y_all, train_idx, test_idx, device):
    """
    运行单次实验，返回测试集 SER
    """
    # 1. 初始化模型
    model = IQ_RCNN(p).to(device)
    
    u_dev = u_all.to(device)
    y_train_dev = y_all[train_idx].to(device)
    
    washout = p['washout_len']
    
    # 2. 训练 (Ridge 模式 - 速度快适合扫描)
    # 只解冻物理层，读出层用闭式解
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': p['conv_lr']}], weight_decay=1e-4)
    # 稍微减少 epoch 以加快扫描速度，通常 Ridge 收敛很快
    epochs = 40 
    
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # 获取储层状态
        states_all = model.get_states(u_dev, washout)
        states_train = states_all[:p['train_len'], :]
        
        # 构造岭回归矩阵 [States, 1]
        ones = torch.ones(states_train.shape[0], 1, device=device)
        X = torch.cat([states_train, ones], dim=1)
        
        # 目标转换 (PAM4电平)
        pam_levels = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X.dtype)
        Y = pam_levels[y_train_dev].unsqueeze(1)
        
        # 计算 W_out
        W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
        
        # 前向预测与 Loss
        pred = X @ W_out
        loss = torch.mean((pred.squeeze(1) - Y.squeeze(1))**2)
        
        # 反向传播更新物理参数
        loss.backward()
        optimizer.step()
    
    # 3. 评估
    model.eval()
    with torch.no_grad():
        states_all = model.get_states(u_dev, washout)
        states_train = states_all[:p['train_len']]
        states_test = states_all[p['train_len']:]
        
        # 基于最终物理参数重算 W_out
        ones_train = torch.ones(states_train.shape[0], 1, device=device)
        X_train = torch.cat([states_train, ones_train], dim=1)
        pam_levels = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X_train.dtype)
        Y_train = pam_levels[y_train_dev].unsqueeze(1)
        W_final = ridge_closed_form(X_train, Y_train, p['ridge_lambda'])
        
        # 测试集预测
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        pred_test = (X_test @ W_final).squeeze(1).cpu().numpy()
        
        # 计算 SER
        pam_np = np.array([-3., -1., 1., 3.])
        pred_labels = np.argmin(np.abs(pred_test[:, None] - pam_np), axis=1)
        true_labels = y_all[test_idx].numpy()
        
        ser = np.mean(pred_labels != true_labels)
        
    return ser

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- 1. 基础参数配置 ---
    # 这些是固定不变的参数
    base_p = {
        'task': 'pam4',
        'train_mode': 'ridge', # 强制使用 Ridge 模式进行扫描，速度快且稳定
        'conv_lr': 5e-3,       
        'ridge_lambda': 1e-5,
        'data_len': 5000,
        
        'injection_mode': 'pm_nonlinear', # <--- 核心：PM 模式
        'window_size': 1,
        'leak_rate': 0.95,
        
        'N_virtual_neurons': 32,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-26,
        'loop_loss_dB': 1.0, 
        'initial_G0_dB': 0.7,
        'conv_kernel_size': 7,
        'N_points': 2**10,
        'f_mod_index_step': 20,
        
        'washout_len': 250,
        'train_len': 2000 # 训练集长度
    }
    base_p['omega_mod'] = 2 * np.pi * base_p['f_mod']
    
    # 补全网格参数
    base_p['df'] = base_p['f_mod'] / base_p['f_mod_index_step']
    base_p['dt'] = 1 / (base_p['df'] * base_p['N_points'])
    base_p['t'] = np.arange(-base_p['N_points']/2, base_p['N_points']/2) * base_p['dt']
    base_p['omega'] = 2 * np.pi * np.arange(-base_p['N_points']/2, base_p['N_points']/2) * base_p['df']
    center_idx = base_p['N_points'] // 2
    step = base_p['f_mod_index_step']
    num_n = base_p['N_virtual_neurons']
    base_p['neuron_indices'] = (center_idx + step * np.arange(-num_n/2, num_n/2)).astype(int)
    # 占位符
    base_p['input_mask_matrix'] = np.zeros(1)
    base_p['fixed_phase_mask'] = np.zeros(1)

    # --- 2. 预生成数据 (Pre-generate Data) ---
    # 关键：所有参数组合使用完全相同的数据集，排除数据随机性干扰
    print("--- Generating Data (Fixed for all runs) ---")
    u_raw, y_target_raw = generate_pam4_data(base_p['data_len'], 1, snr_dB=20)
    
    # PM 模式必须加偏置！
    u_biased = u_raw + 3.0 
    
    pam_levels = np.array([-3, -1, 1, 3], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    y_target_indices = np.vectorize(level_to_idx.get)(y_target_raw)
    
    # 准备 Tensor
    # 对齐：window=1, u[t] -> y[t] (或者根据需要调整delay，这里暂用无delay)
    valid_len = base_p['data_len'] - base_p['window_size']
    u_wins = u_biased[:valid_len].reshape(-1, 1)
    y_wins = y_target_indices[:valid_len]
    
    u_tensor = torch.from_numpy(u_wins).float()
    y_tensor = torch.from_numpy(y_wins).long()
    
    # 划分索引
    washout = base_p['washout_len']
    train_len = base_p['train_len']
    train_idx = slice(washout, washout + train_len)
    test_idx = slice(washout + train_len, valid_len)

    # --- 3. 定义扫描范围 ---
    # 扫描调制深度 (input_scaling)
    # 建议范围：从 0.1 (几乎线性) 到 6.0 (强非线性/可能混叠)
    scaling_values = np.linspace(0.1, 6.0, 20) 
    
    ser_results = []
    
    print(f"--- Starting Sweep: {len(scaling_values)} points ---")
    
    # 进度条
    pbar = tqdm(scaling_values)
    
    for scale in pbar:
        # 复制参数字典
        current_p = base_p.copy()
        current_p['input_scaling'] = scale
        
        try:
            # 运行实验
            ser = run_single_experiment(current_p, u_tensor, y_tensor, train_idx, test_idx, device)
        except Exception as e:
            print(f"Error at scale={scale}: {e}")
            ser = 1.0 # 错误惩罚
            
        ser_results.append(ser)
        pbar.set_postfix({'Scale': f"{scale:.2f}", 'SER': f"{ser:.4f}"})
    
    # --- 4. 可视化结果 ---
    results_dir = Path("IQ_results_scan")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存数据
    np.save(results_dir / 'sweep_scaling_x.npy', scaling_values)
    np.save(results_dir / 'sweep_ser_y.npy', ser_results)
    
    # 绘图
    plt.figure(figsize=(10, 6))
    plt.plot(scaling_values, ser_results, 'o-', linewidth=2, markersize=6, color='royalblue')
    
    # 标注最优位置
    min_ser = min(ser_results)
    best_scale = scaling_values[np.argmin(ser_results)]
    plt.plot(best_scale, min_ser, 'r*', markersize=15, label=f'Best SER={min_ser:.4f} @ m={best_scale:.2f}')
    
    plt.yscale('log') # SER 通常用对数坐标看
    plt.title('Impact of Modulation Depth (Input Scaling) on PAM4 Performance')
    plt.xlabel('Modulation Depth $m$ (Input Scaling)')
    plt.ylabel('Symbol Error Rate (SER)')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    save_path = results_dir / 'scaling_sweep_result.png'
    plt.savefig(save_path, dpi=150)
    print(f"\nSweep finished. Best SER: {min_ser:.5f} at Scaling: {best_scale:.2f}")
    print(f"Plot saved to: {save_path}")

if __name__ == '__main__':
    main()