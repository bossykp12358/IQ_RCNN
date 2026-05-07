# iq_main.py - 参数扫描版本 (Loop Loss vs Ridge Lambda)

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 设置后端为Agg，避免GUI问题
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import random
# 解决OMP库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'

import torch.backends.cudnn as cudnn
from pathlib import Path

from iq_data_utils import generate_pam4_data, generate_narma10_data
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
    """稳定的岭回归解"""
    lam = max(float(base_lambda), 1e-12)
    eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    XtX = X.t() @ X
    rhs = X.t() @ Y
    # 尝试直接求解，若奇异则加大学习率或用pinv
    for _ in range(5):
        try:
            return torch.linalg.solve(XtX + lam * eye, rhs)
        except Exception:
            lam *= 10.0
    return torch.linalg.pinv(XtX + lam * eye) @ rhs

def run_single_experiment(p, u_all_torch, y_all_torch, train_indices, test_indices, device):
    """
    运行单次实验并返回 SER
    """
    # 1. 初始化模型
    model = IQ_RCNN(p).to(device)
    
    # 准备数据
    u_all_dev = u_all_torch.to(device, non_blocking=True)
    y_train_dev = y_all_torch[train_indices].to(device, non_blocking=True)
    y_test_np = y_all_torch[test_indices].numpy()
    
    washout_len = p['washout_len']
    train_len = p['train_len']

    # 2. 训练 (Ridge 模式)
    # 冻结所有参数，只解冻卷积核
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': p['conv_lr']}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    # 训练循环
    for epoch in range(p['phase2_epochs']): # 这里的epoch可以少一点，或者保持一致
        model.train()
        optimizer.zero_grad()
        
        # 获取物理状态
        states_all = model.get_states(u_all_dev, washout_len)
        states_train = states_all[:train_len, :]
        
        # Ridge 准备
        ones_col = torch.ones(states_train.shape[0], 1, device=device)
        X = torch.cat([states_train, ones_col], dim=1)
        
        # PAM4 目标转换
        pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X.dtype)
        y_levels = pam_levels_t[y_train_dev] 
        Y = y_levels.unsqueeze(1)
        
        # 计算输出权重
        W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
        preds_train = X @ W_out
        
        # 反向传播更新物理层
        loss = torch.mean((preds_train.squeeze(1) - y_levels)**2)
        loss.backward()
        optimizer.step()
        scheduler.step()

    # 3. 评估
    model.eval()
    with torch.no_grad():
        states_all = model.get_states(u_all_dev, washout_len)
        states_train = states_all[:train_len, :]
        states_test = states_all[train_len:, :]
        
        # 重算最终权重的 W_out
        ones_train = torch.ones(states_train.shape[0], 1, device=device)
        X_train = torch.cat([states_train, ones_train], dim=1)
        
        pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X_train.dtype)
        Y_train = pam_levels_t[y_train_dev].unsqueeze(1)
        
        W_out_final = ridge_closed_form(X_train, Y_train, p['ridge_lambda'])
        
        # 测试集预测
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        preds_test = X_test @ W_out_final
        predicted_test = preds_test.squeeze(1).cpu().numpy()
        
        # 计算 SER
        pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
        pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
        target_classes = y_test_np.astype(int)
        
        ser = np.mean(pred_classes != target_classes)
        
    return ser

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. 基础参数配置 ---
    base_p = {
        'task': 'pam4', 
        'phase2_epochs': 30,# 稍微减少epoch以加快扫描速度，正式跑可以改回100
        'conv_lr': 5e-2, 
        'data_len': 10000, 
        'window_size': 1,
        'N_virtual_neurons': 32,
        'input_scaling': 1,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-26,
        'conv_kernel_size': 7, 
        'N_points': 2**10,
        'f_mod_index_step': 20,
        'injection_mode': 'center',
        'train_mode': 'ridge', # 强制 Ridge 模式
        'omega_mod': 2 * np.pi * 10e9,
        'washout_len': 250,
        'train_len': 5000
    }
    
    # 补充 Grid 计算参数
    base_p['df'] = base_p['f_mod'] / base_p['f_mod_index_step']
    base_p['dt'] = 1 / (base_p['df'] * base_p['N_points'])
    base_p['t'] = np.arange(-base_p['N_points']/2, base_p['N_points']/2) * base_p['dt']
    base_p['omega'] = 2 * np.pi * np.arange(-base_p['N_points']/2, base_p['N_points']/2) * base_p['df']
    center_idx = base_p['N_points'] // 2
    neuron_indices_np = center_idx + base_p['f_mod_index_step'] * np.arange(-base_p['N_virtual_neurons']/2, base_p['N_virtual_neurons']/2)
    base_p['neuron_indices'] = neuron_indices_np.astype(int)
    base_p['input_mask_matrix'] = np.random.rand(base_p['N_virtual_neurons'], base_p['window_size']) - 0.5
    base_p['fixed_phase_mask'] = np.exp(1j * 2 * np.pi * np.random.rand(base_p['N_virtual_neurons'], 1))

    # --- 2. 预生成数据 (保证所有实验数据一致) ---
    print("--- Pre-generating Data ---")
    u, y_target_cont = generate_pam4_data(num_symbols=base_p['data_len'], samples_per_symbol=1, snr_dB=20)
    u = u + 3.0 # Bias
    pam_levels = np.array([-3, -1, 1, 3], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    
    num_total_samples = base_p['data_len'] - base_p['window_size'] - 1
    Input_Windows = np.array([u[k:k+base_p['window_size']] for k in range(num_total_samples)])
    Target_Outputs = np.array([y_target[k] for k in range(num_total_samples)])
    
    # 索引
    washout_len = base_p['washout_len']
    train_len = base_p['train_len']
    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_total_samples)
    
    # 转 Tensor
    u_all_torch = torch.from_numpy(Input_Windows).float()
    y_all_torch = torch.from_numpy(Target_Outputs).long()

    # --- 3. 定义扫描范围 ---
    # Loop Loss (线性因子): 范围 0.5 ~ 1.0
    # 注意：在你的代码逻辑里 leak_rate = loop_loss_dB，所以我直接扫 leak rate
    loss_values = np.linspace(0.9,1.0,10)
    
    # Ridge Lambda (对数范围): 1e-6 ~ 1e-1
    lambda_values = np.logspace(-6, -6, 1)
    
    results_matrix = np.zeros((len(loss_values), len(lambda_values)))
    
    print(f"Scanning {len(loss_values)} loss values x {len(lambda_values)} lambda values = {len(loss_values)*len(lambda_values)} total runs.")

    # --- 4. 循环扫描 ---
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results_scan"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 进度条
    total_iterations = len(loss_values) * len(lambda_values)
    pbar = tqdm(total=total_iterations, desc="Grid Search")

    for i, loss_val in enumerate(loss_values):
        for j, lam_val in enumerate(lambda_values):
            # 复制一份参数防止污染
            current_p = base_p.copy()
            
            # 设置超参数
            # 注意：按照你之前的逻辑，leak_rate 直接等于 loop_loss_dB
            current_p['loop_loss_dB'] = loss_val
            current_p['leak_rate'] = loss_val  # 关键：这里控制了环路的记忆长度
            current_p['ridge_lambda'] = lam_val
            
            try:
                ser = run_single_experiment(current_p, u_all_torch, y_all_torch, train_indices, test_indices, device)
            except Exception as e:
                print(f"\nError at Loss={loss_val}, Lambda={lam_val}: {e}")
                ser = 1.0 # 失败则记为最差
            
            results_matrix[i, j] = ser
            pbar.set_postfix({'Loss': f"{loss_val:.2f}", 'Lam': f"{lam_val:.1e}", 'SER': f"{ser:.4f}"})
            pbar.update(1)
            
            # 清理显存
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    pbar.close()
    
    # 保存原始数据
    np.save(results_dir / 'scan_results_matrix.npy', results_matrix)
    np.save(results_dir / 'scan_loss_values.npy', loss_values)
    np.save(results_dir / 'scan_lambda_values.npy', lambda_values)

    # --- 5. 绘制二维热力图 ---
    print("--- Generating Heatmap ---")
    plt.figure(figsize=(10, 8))
    
    # 使用 pcolormesh 画图
    # X轴: Lambda (Log scale), Y轴: Loop Loss (Linear)
    X, Y = np.meshgrid(lambda_values, loss_values)
    
    # 使用 LogNorm 让 SER 的颜色分布更均匀 (因为 SER 变化范围可能很大)
    from matplotlib.colors import LogNorm
    
    # 限制最小 SER 显示，防止 log(0)
    safe_matrix = np.maximum(results_matrix, 1e-6)
    
    cp = plt.pcolormesh(X, Y, safe_matrix, shading='auto', cmap='viridis_r', norm=LogNorm())
    cbar = plt.colorbar(cp)
    cbar.set_label('Symbol Error Rate (SER)')
    
    plt.xscale('log')
    plt.xlabel('Ridge Lambda (Regularization)')
    plt.ylabel('Loop Loss / Leak Rate (Linear Factor)')
    plt.title('SER Performance Grid Search')
    
    # 标出最小值位置
    min_idx = np.unravel_index(np.argmin(results_matrix), results_matrix.shape)
    best_loss = loss_values[min_idx[0]]
    best_lam = lambda_values[min_idx[1]]
    min_ser = results_matrix[min_idx]
    
    plt.plot(best_lam, best_loss, 'r*', markersize=15, markeredgecolor='white', label=f'Best SER={min_ser:.4f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / '00_hyperparameter_scan.png', dpi=300)
    print(f"Best Result: SER = {min_ser:.5f} at Leak_Rate={best_loss:.2f}, Lambda={best_lam:.2e}")
    print(f"Results saved to {results_dir}")

if __name__ == '__main__':
    main()