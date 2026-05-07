# iq_main.py - IQ调制器主程序 (支持 16-QAM 任务与星座图)

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import random
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import torch.backends.cudnn as cudnn
from pathlib import Path

from iq_data_utils import generate_pam4_data, generate_narma10_data, generate_16qam_data
from iq_model import IQ_RCNN

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True

def main():
    set_seed(42)
    print("--- 1. Configuring Parameters ---")
    p = {
        'task': '16qam',        # <--- 任务改为 16qam
        'train_mode': 'ridge',  # 推荐使用 ridge
        'phase2_epochs': 20,   # 训练轮数
        'learning_rate': 1e-2,
        'conv_lr': 0.01,        
        'ridge_lambda': 1e-4,   
        'data_len': 5000, 
        
        # === QAM 专项 Center 模式优化 ===
        'injection_mode': 'center', # QAM 用 Center 模式最符合物理直觉
        'input_scaling': 1.0,       # 线性区域即可
        'window_size': 1,           # 严格单点输入
        'leak_rate': 0.90,          # 适当降低遗忘因子
        
        # === 增强物理混合 ===
        'conv_kernel_size': 15,     # 大卷积核，增强扩散
        'beta2_loop_total': 5e-23,  # 强色散，利用相位干涉提取 QAM 信息
        # =============================

        'N_virtual_neurons': 32,
        'f_mod': 10e9,
        'loop_loss_dB': 1.0, 
        'N_points': 2**10,
        'f_mod_index_step': 20,
    }
    p['omega_mod'] = 2 * np.pi * p['f_mod']
    
    # --- 2. 构建仿真网格 ---
    print("--- 2. Building Grid ---")
    p['df'] = p['f_mod'] / p['f_mod_index_step']
    p['dt'] = 1 / (p['df'] * p['N_points'])
    p['t'] = np.arange(-p['N_points']/2, p['N_points']/2) * p['dt']
    p['omega'] = 2 * np.pi * np.arange(-p['N_points']/2, p['N_points']/2) * p['df']
    center_idx = p['N_points'] // 2
    neuron_indices_np = center_idx + p['f_mod_index_step'] * np.arange(-p['N_virtual_neurons']/2, p['N_virtual_neurons']/2)
    p['neuron_indices'] = neuron_indices_np.astype(int)
    
    p['input_mask_matrix'] = np.zeros((p['N_virtual_neurons'], p['window_size']))
    p['fixed_phase_mask'] = np.zeros((p['N_virtual_neurons'], 1))

    # --- 3. 加载数据 ---
    print(f"--- 3. Loading Data for Task: {p['task']} ---")
    
    # 初始化变量
    u_complex = None
    y_target_complex = None # 仅 QAM 用
    
    if 'qam' in p['task']:
        # 生成复数数据
        u_complex, y_target_complex = generate_16qam_data(num_symbols=p['data_len'], snr_dB=20)
        # 输入：复数 u
        Input_Windows = u_complex.reshape(-1, 1)
        # 目标：复数 y (原始符号)
        Target_Outputs = y_target_complex
        
    elif p['task'].lower() == 'pam4':
        u, y_target_cont = generate_pam4_data(num_symbols=p['data_len'], samples_per_symbol=1, snr_dB=20)
        u = u + 3.0 # Bias
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target = np.vectorize(level_to_idx.get)(y_target_cont)
        Input_Windows = u.reshape(-1, 1)
        Target_Outputs = y_target
    else:
        u, y_target = generate_narma10_data(data_len=p['data_len'], seed=42)
        Input_Windows = np.array([u[k:k+1] for k in range(len(u)-1)])
        Target_Outputs = y_target[1:] # Next step prediction

    # 数据集切分
    num_total_samples = len(Input_Windows)
    washout_len = 250
    train_len = 3000   
    p['washout_len'] = washout_len
    p['train_len'] = train_len

    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_total_samples)

    # 转 Tensor (注意复数处理)
    if 'qam' in p['task']:
        # 输入：复数 Tensor
        u_all_torch = torch.from_numpy(Input_Windows).cfloat()
        # 目标：拆分成 实部和虚部 (N, 2)
        y_real_imag = np.stack([Target_Outputs.real, Target_Outputs.imag], axis=1)
        y_all_torch = torch.from_numpy(y_real_imag).float()
    else:
        u_all_torch = torch.from_numpy(Input_Windows).float()
        if p['task'].lower() == 'pam4':
            y_all_torch = torch.from_numpy(Target_Outputs).long()
        else:
            y_all_torch = torch.from_numpy(Target_Outputs).float()

    # --- 4. 初始化模型 ---
    print("--- 4. Initializing IQ Model ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IQ_RCNN(p).to(device)
    
    u_all_dev = u_all_torch.to(device, non_blocking=True)
    y_train_dev = y_all_torch[train_indices].to(device, non_blocking=True)

    # --- 5. 训练循环 (Ridge) ---
    print("--- 5. Training (Ridge Mode) ---")
    epoch_losses = []
    param_history = {'conv_total_energy': [], 'conv_magnitude': []}
    
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for old_file in list(results_dir.glob("*.npy")) + list(results_dir.glob("*.json")):
        try: old_file.unlink()
        except: pass

    # Ridge Optimizer
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': p['conv_lr']}])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
        lam = max(float(base_lambda), 1e-6)
        eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
        XtX = X.t() @ X
        rhs = X.t() @ Y
        # Try solve, fallback to pinv
        try: return torch.linalg.solve(XtX + lam * eye, rhs)
        except: return torch.linalg.pinv(XtX + lam * eye) @ rhs
    
    for epoch in tqdm(range(p['phase2_epochs']), desc="Training"):
        model.train()
        optimizer.zero_grad()
        
        # 获取状态 [N, Neurons] (实数)
        states_all = model.get_states(u_all_dev, washout_len)
        states_train = states_all[:train_len, :]
        
        # 准备 Ridge 输入 X
        ones_col = torch.ones(states_train.shape[0], 1, device=device)
        X = torch.cat([states_train, ones_col], dim=1)
        
        # 准备目标 Y
        if 'qam' in p['task']:
            # QAM: Y is (N, 2) [Real, Imag]
            Y = y_train_dev # 已经是 (N, 2)
        elif p['task'] == 'pam4':
            pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X.dtype)
            Y = pam_levels_t[y_train_dev].unsqueeze(1)
        else:
            Y = (y_train_dev - y_train_dev.mean()).unsqueeze(1)
        
        # 计算 W_out
        W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
        preds_train = X @ W_out
        
        # Loss 更新物理参数
        if 'qam' in p['task']:
            loss = torch.mean((preds_train - Y)**2) # MSE on 2D
        elif p['task'] == 'pam4':
            pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X.dtype)
            targets = pam_levels_t[y_train_dev].unsqueeze(1)
            loss = torch.mean((preds_train - targets)**2)
        else:
            loss = torch.mean((preds_train.squeeze(1) - y_train_dev)**2)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        epoch_losses.append(float(loss.item()))
        
        with torch.no_grad():
            ck = model.get_conv_kernel()
            param_history['conv_total_energy'].append(torch.sqrt(torch.sum(torch.abs(ck)**2)).item())

    # --- 6. 最终评估 ---
    print("--- 6. Final Evaluation ---")
    model.eval()
    
    with torch.no_grad():
        states_all, debug_data = model.get_states(u_all_dev, washout_len, debug=True)
        states_train = states_all[:train_len, :]
        states_test = states_all[train_len:, :]
        
        # Re-calc weights
        ones_train = torch.ones(states_train.shape[0], 1, device=device)
        X_train = torch.cat([states_train, ones_train], dim=1)
        
        if 'qam' in p['task']:
            Y = y_train_dev
        elif p['task'] == 'pam4':
            pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X_train.dtype)
            Y = pam_levels_t[y_train_dev].unsqueeze(1)
        else:
            Y = y_train_dev.unsqueeze(1)
            
        W_out = ridge_closed_form(X_train, Y, p['ridge_lambda'])
        
        # Test Predict
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        preds_test = X_test @ W_out
        predicted_test = preds_test.cpu().numpy() # (N, 2) for QAM, (N, 1) others

        # Get Target
        if 'qam' in p['task']:
            target_test = y_all_torch[test_indices].cpu().numpy() # (N, 2)
        else:
            target_test = y_all_torch[test_indices].numpy()

    # --- 7. 指标与可视化 ---
    print("--- 7. Metrics & Visualization ---")
    
    if 'qam' in p['task']:
        # --- QAM 专属评估 ---
        pred_complex = predicted_test[:, 0] + 1j * predicted_test[:, 1]
        target_complex = target_test[:, 0] + 1j * target_test[:, 1]
        
        # 计算 EVM (Error Vector Magnitude)
        # EVM = rms(error) / max_symbol_amplitude
        error_vector = pred_complex - target_complex
        rms_err = np.sqrt(np.mean(np.abs(error_vector)**2))
        max_amp = np.abs(3 + 3j) # 最大幅值点
        evm = rms_err / max_amp
        print(f"EVM: {evm:.4%}")
        
        # 计算 SER (硬判决)
        levels = np.array([-3, -1, 1, 3])
        # 对实部和虚部分别找最近的电平
        pred_real_idx = np.argmin(np.abs(predicted_test[:, 0:1] - levels), axis=1)
        pred_imag_idx = np.argmin(np.abs(predicted_test[:, 1:2] - levels), axis=1)
        
        target_real_idx = np.argmin(np.abs(target_test[:, 0:1] - levels), axis=1)
        target_imag_idx = np.argmin(np.abs(target_test[:, 1:2] - levels), axis=1)
        
        symbol_errors = (pred_real_idx != target_real_idx) | (pred_imag_idx != target_imag_idx)
        ser = np.mean(symbol_errors)
        print(f"SER: {ser:.6f}")
        
        # --- 绘制星座图 ---
        plt.figure(figsize=(8, 8))
        # 绘制目标点 (聚类中心)
        plt.scatter(target_test[:, 0], target_test[:, 1], c='red', marker='x', s=50, label='Ideal', alpha=0.5)
        # 绘制预测点
        plt.scatter(predicted_test[:, 0], predicted_test[:, 1], c='blue', s=5, label='Predicted', alpha=0.3)
        
        plt.title(f'16-QAM Constellation (EVM={evm:.2%}, SER={ser:.4f})')
        plt.xlabel('In-Phase (I)')
        plt.ylabel('Quadrature (Q)')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')
        plt.savefig(results_dir / '06_constellation_qam.png', dpi=150)
        plt.close()
        
    elif p['task'] == 'pam4':
        # ... (保留原 PAM4 评估逻辑) ...
        pass # 为了简洁略过，逻辑同上一个版本

    # 通用 Loss 图
    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses)
    plt.title('Training Loss')
    plt.savefig(results_dir / '01_training_loss.png')
    plt.close()
    
    # 通用能量图
    plt.figure(figsize=(7, 3))
    plt.plot(param_history['conv_total_energy'])
    plt.title('Kernel Energy')
    plt.savefig(results_dir / '02_energy.png')
    plt.close()

    print('--- Finished. Results in IQ_results ---')

if __name__ == '__main__':
    main()