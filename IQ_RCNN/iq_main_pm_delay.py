# iq_main.py - 引入决策延迟以解决ISI记忆问题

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
from iq_model_pm import IQ_RCNN # 确保文件名对应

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
    # --- 1. 配置参数 ---
    print("--- 1. Configuring Parameters ---")
    p = {
        'task': 'pam4', 
        'train_mode': 'ridge',   
        'num_epochs': 50,
        'phase1_epochs': 50,
        'phase2_epochs': 150,
        'learning_rate': 1e-3,
        'conv_lr': 5e-3, # 适当提高物理层学习率
        'gain_lr': 5e-4,        
        'ridge_lambda': 1e-5,
        'data_len': 10000,# 稍微增加数据量
        
        # === 关键修改：决策延迟 ===
        'decision_delay': 2, # <--- 核心！针对ISI公式中的 p+2，至少需要延迟2，建议设为3或5
        # =======================
        
        'injection_mode': 'pm_nonlinear',
        'input_scaling': 1.03,#M模式下适当增大调制深度以增强非线性
        'window_size': 1,
        'leak_rate': 1, # 稍微降低一点泄漏率（0.99记忆太长可能导致新信息进不来）
        
        'N_virtual_neurons': 64,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-25, # 稍微增大色散以增强混合
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        'conv_kernel_size': 13, # 增大卷积核以覆盖更长的时间跨度
        'N_points': 2**10,
        'f_mod_index_step': 10,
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

    # --- 3. 加载和预处理数据 (含 Delay 处理) ---
    print(f"--- 3. Loading Data for Task: {p['task']} ---")
    if p['task'].lower() == 'pam4':
        u, y_target_cont = generate_pam4_data(num_symbols=p['data_len'], samples_per_symbol=1, snr_dB=20)
        
        print("Applying input bias (u+3.0) for Phase Modulation mapping...")
        u = u + 3.0
        
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    else:
        u, y_target = generate_narma10_data(data_len=p['data_len'], seed=42)
    
    # === 核心修改：应用 Decision Delay ===
    delay = p['decision_delay']
    # 有效样本数 = 总长度 - 窗口 - 延迟
    num_valid_samples = p['data_len'] - p['window_size'] - delay
    
    # 输入 Input: 从 delay 时刻开始喂入 (相对于 Target 而言是“未来”)
    # 比如 delay=2, 输入序列是 u[2], u[3], u[4]...
    Input_Windows = np.array([u[k + delay : k + delay + p['window_size']] for k in range(num_valid_samples)])
    
    # 目标 Target: 从 0 时刻开始预测 (相对于 Input 而言是“过去”)
    # 目标序列是 y[0], y[1], y[2]...
    # 效果：当 RC 看到 u[2] 时，我们让它输出 y[0]。
    # 此时 RC 的物理状态里已经积累了 u[0], u[1], u[2] 的影响。
    if p['task'].lower() == 'pam4':
        Target_Outputs = np.array([y_target[k] for k in range(num_valid_samples)])
    else:
        Target_Outputs = np.array([y_target[k] for k in range(num_valid_samples)])
    
    # -----------------------------------
    
    washout_len = 300
    train_len = 5000   
    p['washout_len'] = washout_len
    p['train_len'] = train_len

    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_valid_samples)

    u_all_torch = torch.from_numpy(Input_Windows).float()
    if p['task'].lower() == 'pam4':
        y_all_torch = torch.from_numpy(Target_Outputs).long()
    else:
        y_all_torch = torch.from_numpy(Target_Outputs).float()

    # --- 4. 初始化模型 ---
    print(f"--- 4. Initializing IQ Model (Delay={delay}) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IQ_RCNN(p).to(device)
    
    if p['task'].lower() == 'pam4':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    u_all_dev = u_all_torch.to(device, non_blocking=True)
    y_train_dev = y_all_torch[train_indices].to(device, non_blocking=True)

    # --- 5. 训练循环 ---
    print(f"--- 5. Starting Training Loop (Mode: {p['train_mode']}) ---")
    epoch_losses = []
    param_history = {
        'G0_dB': [], 
        'conv_magnitude': [],
        'conv_phase': [],
        'conv_total_energy': []
    }
    
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # 清理旧文件
    for old_file in list(results_dir.glob("*.npy")) + list(results_dir.glob("*.json")):
        try: old_file.unlink()
        except: pass

    if p['train_mode'] == 'ridge':
        for param in model.parameters(): param.requires_grad = False
        model.conv_kernel.requires_grad = True
        
        optimizer = torch.optim.Adam([
            {'params': model.conv_kernel, 'lr': p['conv_lr']}
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

        def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
            lam = max(float(base_lambda), 1e-6)
            eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
            XtX = X.t() @ X
            rhs = X.t() @ Y
            for _ in range(5):
                try: return torch.linalg.solve(XtX + lam * eye, rhs)
                except: lam *= 10.0
            return torch.linalg.pinv(XtX + lam * eye) @ rhs
        
        for epoch in tqdm(range(p['phase2_epochs']), desc="Training"):
            model.train()
            optimizer.zero_grad()
            
            states_all = model.get_states(u_all_dev, washout_len)
            states_train = states_all[:train_len, :]
            
            ones_col = torch.ones(states_train.shape[0], 1, device=device)
            X = torch.cat([states_train, ones_col], dim=1)
            
            if p['task'].lower() == 'pam4':
                pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=X.dtype)
                y_levels = pam_levels_t[y_train_dev] 
                Y = y_levels.unsqueeze(1)
            else:
                Y = (y_train_dev - y_train_dev.mean()).unsqueeze(1)
            
            W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
            preds_train = X @ W_out
            
            if p['task'].lower() == 'pam4':
                loss = torch.mean((preds_train.squeeze(1) - y_levels)**2)
            else:
                loss = torch.mean((preds_train.squeeze(1) - y_train_dev)**2)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))
            
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                total_energy = torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item()
                param_history['conv_total_energy'].append(total_energy)

    # --- 6. 最终评估 ---
    print("--- 6. Final Evaluation ---")
    model.eval()
    debug_data_processed = None
    
    with torch.no_grad():
        if p['train_mode'] == 'ridge':
            states_all, debug_data = model.get_states(u_all_dev, washout_len, debug=True)
            states_train = states_all[:train_len, :]
            states_test = states_all[train_len:, :]
            
            ones_train = torch.ones(states_train.shape[0], 1, device=device)
            X_train = torch.cat([states_train, ones_train], dim=1)
            
            if p['task'].lower() == 'pam4':
                pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=states_train.dtype)
                y_levels = pam_levels_t[y_train_dev]
                Y = y_levels.unsqueeze(1)
            else:
                Y = y_train_dev.unsqueeze(1)
                
            W_out = ridge_closed_form(X_train, Y, p['ridge_lambda'])
            
            ones_test = torch.ones(states_test.shape[0], 1, device=device)
            X_test = torch.cat([states_test, ones_test], dim=1)
            preds_test = X_test @ W_out
            predicted_test = preds_test.squeeze(1).cpu().numpy()
            
        else:
            # Full mode logic...
            pass

        target_test = y_all_torch[test_indices].numpy()

    if debug_data:
        debug_data_processed = {
            'raw_input': u_all_dev.cpu().numpy(),
            'projected_inputs': debug_data['projected_inputs'], 
            'neuron_states_over_time': debug_data['neuron_states_over_time']
        }

    conv_kernel_final = model.get_conv_kernel()

    # --- 7. 指标计算 ---
    metrics = {'task': p['task']}
    
    if p['task'].lower() == 'pam4':
        target_classes = target_test.astype(int)
        
        if p['train_mode'] == 'ridge':
            pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
        
        ser = float(np.mean(pred_classes != target_classes))
        print(f"Symbol Error Rate (SER) on Test Set: {ser:.6f}")
        metrics['ser'] = ser
        
        np.save(results_dir / 'pam4_levels_pred_test.npy', predicted_test)
        np.save(results_dir / 'pam4_target_classes.npy', target_classes)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(target_classes, pred_classes, labels=[0,1,2,3])
        np.save(results_dir / 'pam4_confusion_matrix.npy', cm)

    # --- 8. 可视化 ---
    visualize_all(p, model, debug_data_processed, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs)


def visualize_all(p, model, debug_data, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs):
    print("--- 7. Generating Visualizations ---")
    results_dir = Path("IQ_RCNN") / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for old_png in results_dir.glob("*.png"):
        try: old_png.unlink()
        except: pass

    # 01 Loss
    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(results_dir / '01_training_loss.png', dpi=150)
    plt.close()

    # 02 Energy & Magnitude Evolution (增强版)
    plt.figure(figsize=(12, 5))
    
    # 子图1: 总能量
    plt.subplot(1, 2, 1)
    plt.plot(param_history['conv_total_energy'], 'k-', linewidth=2, label='Total L2 Norm')
    plt.title('Conv Kernel Total Energy')
    plt.xlabel('Epoch'); plt.ylabel('Energy'); plt.grid(True)
    
    # 子图2: 各个抽头的幅度轨迹 (关键可视化)
    plt.subplot(1, 2, 2)
    if len(param_history['conv_magnitude']) > 0:
        # Shape: (Epochs, KernelSize)
        mags = np.array(param_history['conv_magnitude'])
        num_taps = mags.shape[1]
        # 使用 colormap 区分不同 tap
        colors = plt.cm.jet(np.linspace(0, 1, num_taps))
        
        for i in range(num_taps):
            plt.plot(mags[:, i], color=colors[i], alpha=0.8, linewidth=1.5, label=f'Tap {i}')
        
        plt.title('Magnitude Trajectory of Each Kernel Tap')
        plt.xlabel('Epoch'); plt.ylabel('|h[i]|')
        plt.grid(True)
        # 如果 tap 太多，legend 会很乱，只显示主要的或不显示
        if num_taps <= 7: plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / '02_kernel_evolution.png', dpi=150)
    plt.close()

    # 02b Final Kernel Shape (新增：柱状图展示最终形态)
    fk = model.get_conv_kernel().detach().cpu().numpy() # Complex numpy array
    k_size = len(fk)
    indices = np.arange(k_size) - k_size // 2 # 中心对齐索引，如 -3,-2,-1,0,1,2,3
    
    plt.figure(figsize=(14, 8))
    plt.suptitle(f'Final Trained Kernel Shape (Size={k_size})', fontsize=14)
    
    # 幅度 (Magnitude)
    plt.subplot(2, 2, 1)
    plt.bar(indices, np.abs(fk), color='purple', alpha=0.7)
    plt.plot(indices, np.abs(fk), 'ro-', alpha=0.5)
    plt.title('Magnitude |h|')
    plt.grid(True)
    
    # 相位 (Phase)
    plt.subplot(2, 2, 2)
    plt.bar(indices, np.angle(fk), color='orange', alpha=0.7)
    plt.plot(indices, np.angle(fk), 'ro-', alpha=0.5)
    plt.title('Phase (rad)')
    plt.ylim(-np.pi, np.pi)
    plt.grid(True)
    
    # 实部 (Real)
    plt.subplot(2, 2, 3)
    plt.bar(indices, fk.real, color='blue', alpha=0.7)
    plt.title('Real Part')
    plt.grid(True)
    
    # 虚部 (Imag)
    plt.subplot(2, 2, 4)
    plt.bar(indices, fk.imag, color='green', alpha=0.7)
    plt.title('Imag Part')
    plt.grid(True)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(results_dir / '02b_final_kernel_shape.png', dpi=150)
    plt.close()

    # 03 Input/Target Alignment
    try:
        washout_len = p.get('washout_len', 256)
        train_targets_view = Target_Outputs[washout_len : washout_len + 50]
        
        if debug_data and len(debug_data['projected_inputs']) > washout_len:
            train_inputs_m = debug_data['projected_inputs'][washout_len : washout_len+50]
            if train_inputs_m.ndim > 1: train_inputs_m = train_inputs_m[:, 0]
            
            plt.figure(figsize=(10, 4))
            plt.plot(train_inputs_m, label=f'Input m(t)', alpha=0.8)
            plt.plot(train_targets_view, label=f'Target y(t-{p["decision_delay"]})', alpha=0.8)
            plt.title(f'Train: Input vs Target (Delay={p["decision_delay"]})')
            plt.legend(); plt.grid(True); plt.tight_layout()
            plt.savefig(results_dir / 'train_input_target.png')
            plt.close()
    except Exception as e:
        print(f"Viz error: {e}")

    # 04 Prediction
    plt.figure(figsize=(12, 4))
    num_show = min(100, len(predicted_test))
    if p['task'].lower() == 'pam4':
        pam_levels = np.array([-3., -1., 1., 3.])
        pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels), axis=1)
        pred_levels = pam_levels[pred_classes]
        target_levels = pam_levels[target_test.astype(int)]
        
        plt.plot(target_levels[:num_show], 'b-', label='Target', alpha=0.6)
        plt.plot(pred_levels[:num_show], 'r--', label='Pred', alpha=0.8)
        plt.title(f'PAM4 Prediction (SER={metrics.get("ser",0):.4f})')
    plt.legend(); plt.grid(True)
    plt.savefig(results_dir / '05_prediction.png')
    plt.close()

    # 05 Confusion Matrix
    if p['task'].lower() == 'pam4' and 'ser' in metrics:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(target_test.astype(int), pred_classes, labels=[0,1,2,3])
        plt.figure(figsize=(5,5)); plt.imshow(cm, cmap='Blues')
        plt.title(f'Confusion Matrix\nSER={metrics["ser"]:.5f}')
        plt.colorbar()
        plt.xlabel('Predicted'); plt.ylabel('True')
        # Add numbers
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > cm.max()/2 else "black")
        plt.tight_layout()
        plt.savefig(results_dir / '06_confusion.png')
        plt.close()

    print('--- Visualizations Saved ---')

if __name__ == '__main__':
    main()
