# iq_main.py - 参数扫描版本 (Decision Delay vs Kernel Size)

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
from iq_model_pm import IQ_RCNN # 确保使用的是PM模式的模型文件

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
    for _ in range(5):
        try:
            return torch.linalg.solve(XtX + lam * eye, rhs)
        except Exception:
            lam *= 10.0
    return torch.linalg.pinv(XtX + lam * eye) @ rhs

def run_single_experiment(base_p, raw_u, raw_y, delay, kernel_size, device):
    """
    运行单次实验：给定 Delay 和 Kernel Size，返回测试集 SER
    """
    # 1. 深度拷贝参数并修改当前扫描项
    p = base_p.copy()
    p['decision_delay'] = delay
    p['conv_kernel_size'] = kernel_size
    p['N_points'] = 2**10 # 确保网格参数存在
    p['f_mod_index_step'] = 10
    
    # 重新构建网格 (因为kernel size变化可能影响部分逻辑，虽然主要是模型内部处理)
    # iq_model_pm 内部会处理 grid，这里只需确保参数传进去了
    
    # 2. 动态数据对齐 (核心逻辑)
    # 有效样本数 = 总长度 - 窗口 - 延迟
    num_valid_samples = p['data_len'] - p['window_size'] - delay
    
    # Input: u[k + delay] (看见未来)
    Input_Windows = np.array([raw_u[k + delay : k + delay + p['window_size']] for k in range(num_valid_samples)])
    # Target: y[k] (预测过去)
    Target_Outputs = np.array([raw_y[k] for k in range(num_valid_samples)])
    
    # 切分训练/测试
    washout_len = p['washout_len']
    train_len = p['train_len']
    
    # 转 Tensor
    u_all_torch = torch.from_numpy(Input_Windows).float()
    # 对于 PAM4，Target 需要用于 Ridge 回归，先保留 float 用于计算
    # Ridge 训练用的 Y (电平值)
    pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
    
    # 3. 初始化模型
    model = IQ_RCNN(p).to(device)
    
    # 准备数据到 GPU
    u_all_dev = u_all_torch.to(device, non_blocking=True)
    # Target 对应的电平值
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels_np)}
    # 将原始电平转为索引用于后续评估，但在训练时用电平值
    # raw_y 本身已经是电平索引了吗？看 generate_pam4_data 的输出
    # generate_pam4_data 返回的是 indices (0,1,2,3) 对应的电平值吗?
    # 不，iq_data_utils 返回的是 distorted_signal 和 original_signal (电平值 -3,-1...)
    # 这里的 raw_y 是电平值索引 0,1,2,3
    
    y_train_indices = torch.from_numpy(Target_Outputs[washout_len : washout_len+train_len]).long().to(device)
    
    # 4. 训练 (Ridge 模式)
    # 冻结除卷积核外的参数
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': p['conv_lr']}], weight_decay=1e-4)
    # 为了速度，扫描时稍微减少 epoch，或者保持原样
    epochs = p['phase2_epochs'] 
    
    # 预先构建目标电平张量
    pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=torch.float32)
    y_train_levels = pam_levels_t[y_train_indices].unsqueeze(1)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # 获取状态
        states_all = model.get_states(u_all_dev, washout_len)
        states_train = states_all[:train_len, :]
        
        # Ridge X
        ones_col = torch.ones(states_train.shape[0], 1, device=device)
        X = torch.cat([states_train, ones_col], dim=1)
        
        # 闭式解 W_out
        W_out = ridge_closed_form(X, y_train_levels, p['ridge_lambda'])
        preds_train = X @ W_out
        
        # 更新物理参数
        loss = torch.mean((preds_train - y_train_levels)**2)
        loss.backward()
        optimizer.step()
    
    # 5. 最终评估
    model.eval()
    with torch.no_grad():
        states_all = model.get_states(u_all_dev, washout_len)
        states_train = states_all[:train_len, :]
        
        # 最终 W_out
        ones_train = torch.ones(states_train.shape[0], 1, device=device)
        X_train = torch.cat([states_train, ones_train], dim=1)
        W_out_final = ridge_closed_form(X_train, y_train_levels, p['ridge_lambda'])
        
        # 测试集预测
        test_start = train_len
        states_test = states_all[test_start:, :]
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        
        preds_test = (X_test @ W_out_final).squeeze(1).cpu().numpy()
        
        # 计算 SER
        target_test_indices = Target_Outputs[washout_len + test_start :].astype(int)
        
        # 量化到最近电平
        pred_indices = np.argmin(np.abs(preds_test[:, None] - pam_levels_np), axis=1)
        
        ser = np.mean(pred_indices != target_test_indices)
        
    return ser

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. 基础参数 (保持你要求的参数不动) ---
    base_p = {
        'task': 'pam4', 
        'train_mode': 'ridge',   
        'phase2_epochs':100, # 扫描时适当减少轮数以节省时间，正式结果可设为100
        'learning_rate': 1e-3,
        'conv_lr': 5e-3, 
        'gain_lr': 5e-4,        
        'ridge_lambda': 1e-5,
        'data_len': 10000,
        
        'injection_mode': 'pm_nonlinear',
        'input_scaling': 1.03,
        'window_size': 1,
        'leak_rate': 1, 
        
        'N_virtual_neurons': 64,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-25, 
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        # conv_kernel_size 和 decision_delay 将被扫描覆盖
        'omega_mod': 2 * np.pi * 10e9,
        
        'washout_len': 300,
        'train_len': 5000
    }
    
    # 补充网格计算所需参数
    base_p['df'] = base_p['f_mod'] / 10 # step=10
    base_p['N_points'] = 2**10
    base_p['dt'] = 1 / (base_p['df'] * base_p['N_points'])
    base_p['t'] = np.arange(-512, 512) * base_p['dt']
    base_p['omega'] = 2 * np.pi * np.arange(-512, 512) * base_p['df']
    base_p['f_mod_index_step'] = 10
    
    # 预计算索引 (部分依赖 conv_size 的逻辑在 model 内部，这里只需传基础网格)
    center_idx = 512
    step = 10
    neuron_indices_np = center_idx + step * np.arange(-32, 32) # 64 neurons
    base_p['neuron_indices'] = neuron_indices_np.astype(int)

    # --- 2. 预生成数据 ---
    print("--- Pre-generating Data ---")
    u, y_target_cont = generate_pam4_data(num_symbols=base_p['data_len'], samples_per_symbol=1, snr_dB=20)
    u = u + 3.0 # Bias
    
    pam_levels = np.array([-3, -1, 1, 3], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    y_target_indices = np.vectorize(level_to_idx.get)(y_target_cont)
    
    # --- 3. 定义扫描网格 ---
    # Delay: 0 到 7
    delay_values = np.arange(2, 3) 
    # Kernel Size: 奇数 3 到 21
    kernel_size_values = np.arange(11, 26, 2)
    
    results_matrix = np.zeros((len(delay_values), len(kernel_size_values)))
    
    print(f"Scanning {len(delay_values)} delays x {len(kernel_size_values)} kernel sizes...")
    
    # --- 4. 循环扫描 ---
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results_scan"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    pbar = tqdm(total=results_matrix.size, desc="Grid Search")
    
    for i, delay in enumerate(delay_values):
        for j, k_size in enumerate(kernel_size_values):
            try:
                ser = run_single_experiment(base_p, u, y_target_indices, delay, k_size, device)
            except Exception as e:
                print(f"Error at D={delay}, K={k_size}: {e}")
                ser = 1.0
            
            results_matrix[i, j] = ser
            pbar.set_postfix({'Delay': delay, 'K_Size': k_size, 'SER': f"{ser:.4f}"})
            pbar.update(1)
            
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    
    pbar.close()
    
    # 保存数据
    np.save(results_dir / 'scan_ser_matrix.npy', results_matrix)
    np.save(results_dir / 'scan_delays.npy', delay_values)
    np.save(results_dir / 'scan_kernels.npy', kernel_size_values)

    # --- 5. 绘制二维热力图 ---
    print("--- Generating Heatmap ---")
    plt.figure(figsize=(10, 8))
    
    # 构建网格用于绘图 (pcolormesh 需要边界坐标，或者使用 gouraud shading)
    # 为了让 tick 对齐到方块中心，我们做一点坐标处理
    X, Y = np.meshgrid(kernel_size_values, delay_values)
    
    # LogNorm 使得小的 SER 差异更明显
    from matplotlib.colors import LogNorm
    safe_matrix = np.maximum(results_matrix, 1e-6) # 防止 log(0)
    
    # 绘图
    # shading='nearest' 确保方块中心对齐坐标
    cp = plt.pcolormesh(X, Y, safe_matrix, shading='nearest', cmap='viridis_r', norm=LogNorm())
    cbar = plt.colorbar(cp)
    cbar.set_label('Symbol Error Rate (SER)')
    
    plt.xlabel('Convolution Kernel Size')
    plt.ylabel('Decision Delay (Steps)')
    plt.title('SER Performance: Delay vs Kernel Size')
    
    # 设置坐标轴刻度
    plt.xticks(kernel_size_values)
    plt.yticks(delay_values)
    
    # 标出最小值
    min_idx = np.unravel_index(np.argmin(results_matrix), results_matrix.shape)
    best_delay = delay_values[min_idx[0]]
    best_k = kernel_size_values[min_idx[1]]
    min_ser = results_matrix[min_idx]
    
    plt.plot(best_k, best_delay, 'r*', markersize=20, markeredgecolor='white', label=f'Best SER={min_ser:.5f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / '00_delay_kernel_scan.png', dpi=300)
    
    print(f"Best Result: SER = {min_ser:.5f}")
    print(f"Optimal Parameters: Delay = {best_delay}, Kernel Size = {best_k}")
    print(f"Results saved to {results_dir}")

if __name__ == '__main__':
    main()