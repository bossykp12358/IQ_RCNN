# iq_main.py - Center模式 SNR 扫描 (自动对齐神经元数量版)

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

from iq_data_utils import generate_pam4_data, generate_narma10_data
# 确保使用正确的模型文件 (包含 Center 逻辑)
from iq_model_pm import IQ_RCNN 

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True

def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
    lam = max(float(base_lambda), 1e-12)
    eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    XtX = X.t() @ X
    rhs = X.t() @ Y
    for _ in range(5):
        try:
            return torch.linalg.solve(XtX + lam * eye, rhs)
        except Exception:
            lam *= 10.0
    return torch.linalg.pinv(XtX + lam * eye) @ rhs

def run_single_experiment_adaptive(p, raw_u, raw_y, device):
    # 1. 动态数据对齐
    delay = p.get('decision_delay', 0)
    num_valid_samples = p['data_len'] - p['window_size'] - delay
    
    washout_len = p['washout_len']
    train_len = p['train_len']
    
    required_len = washout_len + train_len
    if num_valid_samples <= required_len:
        raise ValueError(f"Data shortage! Valid samples {num_valid_samples} <= Required {required_len}")

    # Input: u[k + delay]
    Input_Windows = np.array([raw_u[k + delay : k + delay + p['window_size']] for k in range(num_valid_samples)])
    # Target: y[k]
    Target_Outputs = np.array([raw_y[k] for k in range(num_valid_samples)])
    
    u_all_torch = torch.from_numpy(Input_Windows).float()
    
    # 2. 初始化模型
    model = IQ_RCNN(p).to(device)
    
    u_train_dev = u_all_torch[:washout_len+train_len].to(device)
    y_train_indices = torch.from_numpy(Target_Outputs[washout_len : washout_len+train_len]).long().to(device)
    pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=torch.float32)
    y_train_levels = pam_levels_t[y_train_indices].unsqueeze(1)
    
    pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)

    # 3. 训练 (Ridge)
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': p['conv_lr']}], weight_decay=1e-4)
    
    for epoch in range(p['phase2_epochs']):
        model.train()
        optimizer.zero_grad()
        
        states_all = model.get_states(u_train_dev, washout_len)
        ones_col = torch.ones(states_all.shape[0], 1, device=device)
        X = torch.cat([states_all, ones_col], dim=1)
        
        W_out = ridge_closed_form(X, y_train_levels, p['ridge_lambda'])
        preds_train = X @ W_out
        
        loss = torch.mean((preds_train - y_train_levels)**2)
        loss.backward()
        optimizer.step()
    
    # 4. 评估
    model.eval()
    with torch.no_grad():
        states_train_final = model.get_states(u_train_dev, washout_len)
        ones_train = torch.ones(states_train_final.shape[0], 1, device=device)
        X_train = torch.cat([states_train_final, ones_train], dim=1)
        W_out_final = ridge_closed_form(X_train, y_train_levels, p['ridge_lambda'])
        
        # 测试集推理
        test_start_idx = washout_len + train_len
        u_test_target = Target_Outputs[test_start_idx:].astype(int)
        num_test = len(u_test_target)
        
        # 分批处理以防显存爆炸
        u_all_dev = u_all_torch.to(device)
        states_all_full = model.get_states(u_all_dev, washout_len)
        states_test = states_all_full[train_len:, :]
        
        # 对齐截断
        min_len = min(states_test.shape[0], num_test)
        states_test = states_test[:min_len]
        u_test_target = u_test_target[:min_len]
        num_test = min_len
        
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        
        preds_test = (X_test @ W_out_final).squeeze(1).cpu().numpy()
        
        pred_indices = np.argmin(np.abs(preds_test[:, None] - pam_levels_np), axis=1)
        errors = np.sum(pred_indices != u_test_target)
        
        ser = errors / num_test
        
    return ser

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==========================================
    # 1. 基础参数
    # ==========================================
    base_p = {
        'task': 'pam4', 
        'train_mode': 'ridge',   
        'phase2_epochs': 100,
        'learning_rate': 1e-3,
        'conv_lr': 5e-3, 
        'gain_lr': 5e-4,        
        'ridge_lambda': 1e-5,
        'data_len': 0, 
        
        # === Center 模式 ===
        'injection_mode': 'center', 
        'input_scaling': 1.0, 
        'window_size': 1,
        'leak_rate': 1,
        'conv_kernel_size': 13,
        'beta2_loop_total': 1e-25,
        'decision_delay': 2,
        # ===================
        
        # 这里你可以自由改成 32 或 64，代码会自动适配
        'N_virtual_neurons': 64, 
        
        'f_mod': 10e9,
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        'omega_mod': 2 * np.pi * 10e9,
        
        'washout_len': 320,
        'train_len': 5000
    }
    
    # --- 关键修复：自动化网格生成 ---
    # 不再硬编码 np.arange(-16, 16)
    # 而是根据 N_virtual_neurons 动态计算
    base_p['df'] = base_p['f_mod'] / 10
    base_p['N_points'] = 2**10
    base_p['dt'] = 1 / (base_p['df'] * base_p['N_points'])
    base_p['t'] = np.arange(-512, 512) * base_p['dt']
    base_p['omega'] = 2 * np.pi * np.arange(-512, 512) * base_p['df']
    base_p['f_mod_index_step'] = 10
    
    center_idx = 512
    step = 10
    n_neurons = base_p['N_virtual_neurons']
    
    # 自动计算索引范围：例如 32 -> [-16, ..., 15]
    half_n = n_neurons // 2
    # 确保索引是整数
    indices_range = np.arange(-half_n, half_n)
    
    neuron_indices_np = center_idx + step * indices_range
    base_p['neuron_indices'] = neuron_indices_np.astype(int)
    
    # 打印确认
    print(f"Configured {n_neurons} neurons. Indices range size: {len(neuron_indices_np)}")
    
    base_p['input_mask_matrix'] = np.zeros((n_neurons, 1))
    base_p['fixed_phase_mask'] = np.zeros((n_neurons, 1))

    # --- 2. SNR 扫描 ---
    snr_values = np.arange(8, 33, 2) 
    ser_results = []
    
    print(f"Scanning SNR values (dB): {snr_values}")
    
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results_center_snr"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    pbar = tqdm(total=len(snr_values), desc="Center SNR Scan")
    
    for snr in snr_values:
        if snr <= 14:            current_len = 15000
        elif snr <= 20:
            current_len = 50000
        elif snr <= 24:
            current_len = 200000
        elif snr <= 28:
            current_len = 500000
        else:
            current_len = 1000000
            
        base_p['data_len'] = current_len
        
        u, y_target_cont = generate_pam4_data(
            num_symbols=current_len, 
            samples_per_symbol=1, 
            snr_dB=snr
        )
        u = u + 3.0 
        
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target_indices = np.vectorize(level_to_idx.get)(y_target_cont)
        
        ser = run_single_experiment_adaptive(base_p, u, y_target_indices, device)
            
        ser_results.append(ser)
        
        pbar.set_postfix({'SNR': snr, 'Len': f"{current_len/1e3:.0f}k", 'SER': f"{ser:.2e}"})
        pbar.update(1)
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    pbar.close()
    
    np.save(results_dir / 'snr_scan_x.npy', snr_values)
    np.save(results_dir / 'snr_scan_y.npy', ser_results)

    # --- 4. 绘图 ---
    print("--- Generating Plot ---")
    plt.figure(figsize=(10, 7), dpi=150)
    plt.semilogy(snr_values, ser_results, 'bo-', linewidth=2, markersize=8, label='Center-Mode RCNN')
    plt.axhline(y=3.8e-3, color='gray', linestyle='--', alpha=0.5, label='HD-FEC Limit')
    plt.grid(True, which="both", ls="-", alpha=0.4)
    plt.xlabel('SNR (dB)')
    plt.ylabel('SER')
    plt.title(f'PAM4 Equalization (Center Mode)\n(Delay={base_p["decision_delay"]}, Kernel={base_p["conv_kernel_size"]})')
    plt.legend()
    
    for i, ser in enumerate(ser_results):
        if ser > 0 and (i % 2 == 0 or ser < 1e-3):
            plt.text(snr_values[i], ser*1.3, f"{ser:.1e}", ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(results_dir / '00_ser_vs_snr_center.png')
    print(f"Results saved to {results_dir}")

if __name__ == '__main__':
    main()