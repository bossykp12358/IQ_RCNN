# iq_main.py - IQ调制器版本的主程序 (PM模式 + 双训练模式 + 完整可视化)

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
import glob
from pathlib import Path

from iq_data_utils import generate_pam4_data, generate_narma10_data
from iq_model_pm import IQ_RCNN

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 加速：允许cuDNN根据输入选择最优算法
    cudnn.deterministic = False
    cudnn.benchmark = True

def main():
    set_seed(42)
    # --- 1. 配置参数 ---
    print("--- 1. Configuring Parameters ---")
    p = {
        'task': 'pam4',  # 'pam4' 或 'narma10'
        
        # 训练模式选择: 'ridge' 或 'full'
        'train_mode': 'ridge',   
        
        # 训练轮数配置
        'num_epochs': 50,      # Full模式总轮数(如不分阶段)或基础轮数
        'phase1_epochs': 50,   # Full模式: 仅训练读出层
        'phase2_epochs': 100,#ull模式: 全参数微调 | Ridge模式: 物理层训练轮数
        
        # 学习率配置
        'learning_rate': 1e-3,  # 读出层学习率 (Full模式)
        'conv_lr': 5e-4,        # 物理层(卷积核)学习率
        'gain_lr': 5e-4,        
        'ridge_lambda': 1e-6,   # 岭回归正则系数
        
        'data_len': 5000, 
        
        # === PM 非线性注入模式配置 ===
        'injection_mode': 'pm_nonlinear',  # 启用相位调制非线性
        'input_scaling': 1.03,#制深度系数
        'window_size': 1,       # 单点输入
        'leak_rate': 0.99,#显式设定泄漏率
        # ==========================

        'N_virtual_neurons': 64,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-26,
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        'conv_kernel_size': 7,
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
    
    # 兼容性掩膜（PM模式下不使用，但保留以防报错）
    p['input_mask_matrix'] = np.zeros((p['N_virtual_neurons'], p['window_size']))
    p['fixed_phase_mask'] = np.zeros((p['N_virtual_neurons'], 1))

    # --- 3. 加载和预处理数据 ---
    print(f"--- 3. Loading Data for Task: {p['task']} ---")
    if p['task'].lower() == 'pam4':
        u, y_target_cont = generate_pam4_data(num_symbols=p['data_len'], samples_per_symbol=1, snr_dB=20)
        
        # 物理修正：偏置 (PM模式必需)
        print("Applying input bias (u+3.0) for Phase Modulation mapping...")
        u = u + 3.0
        
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    else:
        u, y_target = generate_narma10_data(data_len=p['data_len'], seed=42)
    
    # 严格时间对齐：u[k] 预测 y[k] (无 Delay)
    num_total_samples = p['data_len'] - p['window_size'] - 1
    Input_Windows = np.array([u[k:k+p['window_size']] for k in range(num_total_samples)])
    
    if p['task'].lower() == 'pam4':
        Target_Outputs = np.array([y_target[k] for k in range(num_total_samples)])
    else:
        Target_Outputs = np.array([y_target[k + p['window_size']] for k in range(num_total_samples)])
    
    washout_len = 250
    train_len = 3000   
    p['washout_len'] = washout_len
    p['train_len'] = train_len

    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_total_samples)

    u_all_torch = torch.from_numpy(Input_Windows).float()
    if p['task'].lower() == 'pam4':
        y_all_torch = torch.from_numpy(Target_Outputs).long()
    else:
        y_all_torch = torch.from_numpy(Target_Outputs).float()

    # --- 4. 初始化模型 ---
    print("--- 4. Initializing IQ Model (PM Mode) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        try: torch.set_float32_matmul_precision('high')
        except: pass
    
    model = IQ_RCNN(p).to(device)
    
    # 定义损失函数 (Full 模式用)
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
    for old_file in list(results_dir.glob("*.npy")) + list(results_dir.glob("*.json")):
        try: old_file.unlink()
        except: pass

    # ============================
    # MODE 1: RIDGE REGRESSION
    # ============================
    if p['train_mode'] == 'ridge':
        # 冻结除卷积核外的所有参数（读出层由Ridge闭式解处理）
        for param in model.parameters(): param.requires_grad = False
        model.conv_kernel.requires_grad = True
        
        optimizer = torch.optim.Adam([
            {'params': model.conv_kernel, 'lr': p['conv_lr']}
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

        def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
            lam = max(float(base_lambda), 1e-6)
            eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
            XtX = X.t() @ X
            rhs = X.t() @ Y
            for _ in range(5):
                try: return torch.linalg.solve(XtX + lam * eye, rhs)
                except: lam *= 10.0
            return torch.linalg.pinv(XtX + lam * eye) @ rhs
        
        for epoch in tqdm(range(p['phase2_epochs']), desc="Training (IQ Ridge)"):
            model.train()
            optimizer.zero_grad()
            
            states_all = model.get_states(u_all_dev, washout_len)
            states_train = states_all[:train_len, :]
            
            # Ridge 准备: 加 Bias 列
            ones_col = torch.ones(states_train.shape[0], 1, device=device)
            X = torch.cat([states_train, ones_col], dim=1)
            
            if p['task'].lower() == 'pam4':
                # 回归目标：电平值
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
            
            # 记录参数
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                total_energy = torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item()
                param_history['conv_total_energy'].append(total_energy)
                if epoch % 10 == 0:
                    print(f" [Epoch {epoch}] Loss: {loss.item():.5f} |H|:{total_energy:.3f}")

    # ============================
    # MODE 2: FULL TRAINING (BP)
    # ============================
    else: # train_mode == 'full'
        # --- Phase 1: Readout Only ---
        for param in model.parameters(): param.requires_grad = False
        for param in model.readout.parameters(): param.requires_grad = True
        
        optimizer = torch.optim.Adam([
            {'params': model.readout.parameters(), 'lr': p['learning_rate']}
        ], weight_decay=1e-4)

        for epoch in tqdm(range(p['phase1_epochs']), desc="Phase 1 (Readout)"):
            model.train()
            optimizer.zero_grad()
            preds_all = model(u_all_dev, washout_len)
            preds_train = preds_all[:train_len]
            
            loss = criterion(preds_train, y_train_dev)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            
            # 记录物理参数 (虽然Phase1不动，但为了画图连续性记录)
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                param_history['conv_total_energy'].append(torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item())

        # --- Phase 2: Full Fine-tuning ---
        for param in model.parameters(): param.requires_grad = True
        
        optimizer = torch.optim.Adam([
            {'params': [model.conv_kernel], 'lr': p['conv_lr']},
            {'params': model.readout.parameters(), 'lr': p['learning_rate']}
        ], weight_decay=1e-4)
        
        for epoch in tqdm(range(p['phase2_epochs']), desc="Phase 2 (Full)"):
            model.train()
            optimizer.zero_grad()
            preds_all = model(u_all_dev, washout_len)
            preds_train = preds_all[:train_len]
            
            loss = criterion(preds_train, y_train_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                param_history['conv_total_energy'].append(torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item())

    print("\n--- Training Finished ---")

    # --- 6. 最终评估 ---
    print("--- 6. Final Evaluation ---")
    model.eval()
    debug_data_processed = None
    
    with torch.no_grad():
        if p['train_mode'] == 'ridge':
            # Ridge 模式：需要重新获取状态并计算 W_out
            states_all, debug_data = model.get_states(u_all_dev, washout_len, debug=True)
            states_train = states_all[:train_len, :]
            states_test = states_all[train_len:, :]
            
            # Ridge Weight Calc
            ones_train = torch.ones(states_train.shape[0], 1, device=device)
            X_train = torch.cat([states_train, ones_train], dim=1)
            
            if p['task'].lower() == 'pam4':
                pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=states_train.dtype)
                y_levels = pam_levels_t[y_train_dev]
                Y = y_levels.unsqueeze(1)
            else:
                Y = y_train_dev.unsqueeze(1)
                
            W_out = ridge_closed_form(X_train, Y, p['ridge_lambda'])
            
            # Predict
            ones_test = torch.ones(states_test.shape[0], 1, device=device)
            X_test = torch.cat([states_test, ones_test], dim=1)
            preds_test = X_test @ W_out
            predicted_test = preds_test.squeeze(1).cpu().numpy()
            
        else:
            # Full 模式：直接前向传播
            predictions_full, debug_data = model(u_all_dev, washout_len, debug=True)
            predictions_test_tensor = predictions_full[train_len:]
            
            if p['task'].lower() == 'pam4':
                # Full模式是分类，输出是 logits [N, 4]，需要argmax转索引
                # 注意：这里 predicted_test 存的是 索引 (0,1,2,3)
                predicted_test = torch.argmax(predictions_test_tensor, dim=1).cpu().numpy()
            else:
                predicted_test = predictions_test_tensor.cpu().numpy()

        target_test = y_all_torch[test_indices].numpy()

    if debug_data:
        debug_data_processed = {
            'raw_input': u_all_dev.cpu().numpy(),
            'projected_inputs': debug_data['projected_inputs'], 
            'neuron_states_over_time': debug_data['neuron_states_over_time']
        }

    conv_kernel_final = model.get_conv_kernel()

    # --- 7. 指标计算 ---
    print("--- 7. Performance Evaluation ---")
    metrics = {'task': p['task']}
    
    if p['task'].lower() == 'pam4':
        target_classes = target_test.astype(int)
        
        # 统一处理预测格式
        if p['train_mode'] == 'ridge':
            # Ridge输出是连续电平值，需量化
            pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
        else:
            # Full输出已经是索引
            pred_classes = predicted_test.astype(int)

        ser = float(np.mean(pred_classes != target_classes))
        print(f"Symbol Error Rate (SER) on Test Set: {ser:.6f}")
        metrics['ser'] = ser
        
        print(f"预测分布: {np.bincount(pred_classes, minlength=4)}")
        print(f"真实分布: {np.bincount(target_classes, minlength=4)}")
        
        np.save(results_dir / 'pam4_levels_pred_test.npy', predicted_test)
        np.save(results_dir / 'pam4_target_classes.npy', target_classes)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(target_classes, pred_classes, labels=[0,1,2,3])
        np.save(results_dir / 'pam4_confusion_matrix.npy', cm)
    else:
        err = predicted_test - target_test
        nmse_var = float(np.mean(err**2) / (np.var(target_test) + 1e-12))
        print(f"NMSE_var: {nmse_var:.6e}")
        metrics['nmse_var'] = nmse_var

    metrics.update({
        'final_conv_kernel_real': conv_kernel_final.real.detach().cpu().numpy().tolist(),
        'train_loss_last': epoch_losses[-1] if epoch_losses else None
    })
    with open(results_dir / f"metrics_{p['task']}.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    # --- 8. 生成可视化 ---
    visualize_all(p, model, debug_data_processed, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs)


def visualize_all(p, model, debug_data, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs):
    print("--- 7. Generating Visualizations ---")
    results_dir = Path("IQ_RCNN") / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for old_png in results_dir.glob("*.png"):
        try: old_png.unlink()
        except: pass

    # 01: 训练损失
    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Loss'); plt.grid(True)
    plt.tight_layout(); plt.savefig(results_dir / '01_training_loss.png', dpi=150); plt.close()

    # 02: 参数演化（卷积核轨迹与范数）
    plt.figure(figsize=(12, 8))
    plt.subplot(2,2,1)
    if len(param_history['conv_total_energy'])>0:
        plt.plot(param_history['conv_total_energy'])
        plt.title('Conv Kernel Norm (||H||)')
        plt.xlabel('Epoch'); plt.ylabel('L2 Norm'); plt.grid(True)
    plt.subplot(2,2,2)
    if len(param_history['conv_magnitude'])>0:
        mags = np.array(param_history['conv_magnitude'])
        for i in range(mags.shape[1]): plt.plot(mags[:, i], alpha=0.9)
        plt.title('Conv Kernel Magnitudes'); plt.xlabel('Epoch'); plt.grid(True)
    fk = model.get_conv_kernel().detach().cpu()
    plt.subplot(2,2,3); plt.plot(fk.real, 'o-', label='Real'); plt.plot(fk.imag,'s-',label='Imag'); plt.legend(); plt.grid(True); plt.title('Final Conv Kernel')
    plt.subplot(2,2,4); plt.scatter(fk.real, fk.imag, c=np.arange(len(fk.real))); plt.grid(True); plt.title('Kernel in Complex Plane'); plt.gca().set_aspect('equal', 'box')
    plt.tight_layout(); plt.savefig(results_dir / '02_parameter_evolution.png', dpi=150); plt.close()

    # 03: 原始符号 vs 掩膜/调制后信号对比
    if debug_data:
        num_plot_points = 50
        washout_len = p.get('washout_len', 256); train_len = p.get('train_len', 1000)
        test_start_idx = washout_len + train_len
        
        if len(debug_data['raw_input']) > test_start_idx:
            plot_slice = slice(test_start_idx, test_start_idx + num_plot_points)
            raw_input = debug_data['raw_input'][plot_slice]
            
            # 在 PM 模式下，projected_inputs 是 m(t) 值
            projected_input = debug_data['projected_inputs'][plot_slice]
            
            fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            
            # 上图：原始离散符号值
            axs[0].plot(raw_input, 'bo-', label='Raw Input (Biased)', markersize=6)
            axs[0].set_title('Raw Discrete Symbols (Test Set)')
            axs[0].set_ylabel('Value')
            axs[0].grid(True, alpha=0.3)
            
            # 下图：调制深度或投影信号
            if projected_input.ndim > 1:
                # 只画第一个维度 (PM模式下32维是一样的m值)
                axs[1].plot(projected_input[:, 0], '.-', label='Modulation Depth (m)', markersize=3, color='orange')
            else:
                axs[1].plot(projected_input, '.-', label='Projected', markersize=3)
            
            axs[1].set_title('Projected / Modulated Signal')
            axs[1].set_xlabel('Time Step')
            axs[1].grid(True, alpha=0.3)
            axs[1].legend()
            plt.tight_layout()
            plt.savefig(results_dir / '03_input_signals.png', dpi=150)
            plt.close()

            # 03b: 前5符号 × 全部神经元快照
            try:
                short_steps = 5
                neuron_states_all = np.array(debug_data['neuron_states_over_time'])
                neuron_indices = p['neuron_indices']
                if neuron_states_all.shape[0] > washout_len + short_steps:
                    neuron_powers = np.abs(neuron_states_all[:, neuron_indices])**2
                    fig, axs5 = plt.subplots(short_steps, 1, figsize=(12, 14), sharex=True)
                    fig.suptitle('First 5 Symbols → Neuron Power Snapshots (PM Spectrum)', fontsize=16)
                    start_idx = washout_len
                    for t in range(short_steps):
                        s = neuron_powers[start_idx + t, :]
                        axs5[t].stem(s, basefmt=' ')
                        axs5[t].set_title(f'Symbol t={t}')
                        axs5[t].set_ylabel('|A|^2')
                        axs5[t].grid(True)
                        axs5[t].set_yscale('log') 
                    axs5[-1].set_xlabel('Virtual Neuron Index')
                    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                    plt.savefig(results_dir / '04_symbols_first5.png', dpi=150)
                    plt.close()
            except Exception as e:
                print(f"Viz error 03b: {e}")

            # 04: 神经元状态演化
            neuron_states_all = np.array(debug_data['neuron_states_over_time'])
            neuron_powers = np.abs(neuron_states_all[:, neuron_indices])**2
            fig, axs = plt.subplots(2,1, figsize=(12,10))
            
            axs[0].stem(neuron_powers[test_start_idx, :], basefmt=' ')
            axs[0].set_title('Power Distribution (at test start)')
            axs[0].grid(True, alpha=0.3)
            
            snap_ts = [0,5,20,50]
            if len(neuron_powers) > test_start_idx + 51:
                full_seg = neuron_powers[test_start_idx : test_start_idx+60, :]
                for t in snap_ts:
                    axs[1].plot(full_seg[t, :], label=f't={t}', alpha=0.8)
                axs[1].set_title('Spectrum Evolution (snapshots)')
                axs[1].legend()
                axs[1].set_yscale('log')
            plt.tight_layout()
            plt.savefig(results_dir / '04_neuron_states.png', dpi=150)
            plt.close()

    # 05: 预测 vs 目标
    plt.figure(figsize=(12, 4))
    num_show = min(50, len(predicted_test))
    if p['task'].lower() == 'pam4':
        pam_levels = np.array([-3., -1., 1., 3.])
        if p['train_mode'] == 'ridge':
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels), axis=1)
            pred_levels = pam_levels[pred_classes]
        else:
            # Full模式可能是索引，也可能是logits(需要argmax)
            if predicted_test.ndim > 1: predicted_test = np.argmax(predicted_test, axis=1)
            pred_classes = predicted_test.astype(int)
            pred_levels = pam_levels[pred_classes]
            
        target_levels = pam_levels[target_test.astype(int)]
        plt.plot(target_levels[:num_show], 'b-', label='Target')
        plt.plot(pred_levels[:num_show], 'r--', label='Pred')
        plt.title('PAM4: Prediction vs Target (Window=1, No Delay)')
    else:
        plt.plot(target_test[:num_show], 'b-', label='Target')
        plt.plot(predicted_test[:num_show], 'r--', label='Prediction')
        plt.title('NARMA10 Prediction')
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(results_dir / '05_prediction_vs_target.png', dpi=150); plt.close()

    # 06: PAM4 混淆矩阵
    if p['task'].lower() == 'pam4' and 'ser' in metrics:
        from sklearn.metrics import confusion_matrix
        pam_levels = np.array([-3., -1., 1., 3.])
        if p['train_mode'] == 'ridge':
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels), axis=1)
        else:
            if predicted_test.ndim > 1: predicted_test = np.argmax(predicted_test, axis=1)
            pred_classes = predicted_test.astype(int)
            
        cm = confusion_matrix(target_test.astype(int), pred_classes, labels=[0,1,2,3])
        plt.figure(figsize=(4,4)); plt.imshow(cm, cmap='Blues')
        plt.title(f'PAM4 Confusion Matrix (SER={metrics["ser"]:.4f})')
        plt.xlabel('Predicted'); plt.ylabel('True'); plt.colorbar(); plt.tight_layout()
        plt.savefig(results_dir / '06_pam4_confusion_matrix.png', dpi=150); plt.close()

    # 07: 额外可视化 - 卷积核总能量
    plt.figure(figsize=(7, 3))
    plt.plot(param_history['conv_total_energy'], label='Total Energy')
    plt.axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
    plt.title('Kernel Energy Evolution'); plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(results_dir / 'param_traj_conv_total_energy.png', dpi=150); plt.close()

    # 08: 训练/测试输入对齐图
    try:
        washout_len = p.get('washout_len', 256)
        train_len = p.get('train_len', 1000)
        # 获取训练集的 target
        train_targets_view = Target_Outputs[washout_len : washout_len + 50]
        # 获取输入 (在PM模式下 input visualization 比较 trick，用 m 值)
        if debug_data and len(debug_data['projected_inputs']) > washout_len:
            train_inputs_m = debug_data['projected_inputs'][washout_len : washout_len+50]
            if train_inputs_m.ndim > 1: train_inputs_m = train_inputs_m[:, 0]
            
            plt.figure(figsize=(10, 4))
            plt.plot(train_inputs_m, label='Input m(t)', alpha=0.8)
            plt.plot(train_targets_view, label='Target', alpha=0.8)
            plt.title('Train: Input (m) vs Target (No Delay)')
            plt.legend(); plt.grid(True); plt.tight_layout()
            plt.savefig(results_dir / 'train_input_target.png', dpi=150); plt.close()
    except Exception as e:
        print(f"Viz error 08: {e}")

    print('--- All Visualizations saved to IQ_RCNN/IQ_results ---')

if __name__ == '__main__':
    main()