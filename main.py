# main.py

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import random
import torch.backends.cudnn as cudnn

from data_utils import generate_pam4_data , generate_narma10_data

def set_seed(seed:int=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
from model import PhotonicCRNN

def main():
    set_seed(42)
    # --- 1. 配置参数 ---
    print("--- 1. Configuring Parameters ---")
    p = {
        'task': 'pam4',
        'num_epochs': 5,
        'phase1_epochs': 5,   # 先只训练 readout 的 epoch 数
        'phase2_epochs': 10,  # 解冻后全参训练的 epoch 数
        'learning_rate': 1e-3,
        'train_mode': 'ridge',   # 'full' 训练全部参数；'ridge' 仅训物理参数、读出用岭回归
        'ridge_lambda': 1e-6,
        'data_len': 2200,
        'window_size': 1,
        'N_virtual_neurons': 128,
        'input_scaling': 0.5,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-26,
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        'initial_m_phi': [1.0, 1.0, 1.0],
        'multi_tone_omegas': [1, 2, 3],
        'N_points': 2**12,
        'f_mod_index_step': 20
    }
    p['omega_mod'] = 2 * np.pi * p['f_mod']
    p['leak_rate'] = p['loop_loss_dB']
    
    # --- 2. 构建仿真网格和掩膜 ---
    print("--- 2. Building Grid and Masks ---")
    p['df'] = p['f_mod'] / p['f_mod_index_step']
    p['dt'] = 1 / (p['df'] * p['N_points'])
    p['t'] = np.arange(-p['N_points']/2, p['N_points']/2) * p['dt']
    p['omega'] = 2 * np.pi * np.arange(-p['N_points']/2, p['N_points']/2) * p['df']
    center_idx = p['N_points'] // 2 + 1
    neuron_indices_np = center_idx + p['f_mod_index_step'] * np.arange(-p['N_virtual_neurons']/2, p['N_virtual_neurons']/2)
    p['neuron_indices'] = neuron_indices_np.astype(int)
    np.random.seed(123)
    p['input_mask_matrix'] = np.random.rand(p['N_virtual_neurons'], p['window_size']) - 0.5
    np.random.seed(456)
    p['fixed_phase_mask'] = np.exp(1j * 2 * np.pi * np.random.rand(p['N_virtual_neurons'], 1))

    # --- 3. 加载和预处理数据 ---
    print(f"--- 3. Loading Data for Task: {p['task']} ---")
    if p['task'].lower() == 'pam4':
        u, y_target_cont = generate_pam4_data(num_symbols=p['data_len'], samples_per_symbol=1, snr_dB=20)
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        # 连续波形对应的符号标签（0..3）。这里 y_target_cont 是原始符号的重复（samples_per_symbol=1 简化）
        # 将目标映射到类别标签
        # 因为 generate_pam4_data 返回 original_signal 取值来自 pam_levels，直接用索引映射。
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    else:
        u, y_target = generate_narma10_data(data_len=p['data_len'], seed=42)
    
    num_total_samples = p['data_len'] - p['window_size']
    Input_Windows = np.array([u[k:k+p['window_size']] for k in range(num_total_samples)])
    Target_Outputs = np.array([y_target[k+p['window_size']-1] for k in range(num_total_samples)])
    
    washout_len = 256
    train_len = 1000
    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_total_samples)

    u_all_torch = torch.from_numpy(Input_Windows).float()
    if p['task'].lower() == 'pam4':
        y_all_torch = torch.from_numpy(Target_Outputs).long()
    else:
        y_all_torch = torch.from_numpy(Target_Outputs).float()

    # --- 4. 初始化模型、优化器和损失函数 ---
    print("--- 4. Initializing Model and Optimizer ---")
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    model = PhotonicCRNN(p).to(device)
    # 优化器会在两个阶段分别设置参数组
    optimizer = None
    if p['task'].lower() == 'pam4':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    u_all_dev = u_all_torch.to(device)
    y_train_dev = y_all_torch[train_indices].to(device)

    # --- 5. 训练循环 ---
    print("--- 5. Starting Training Loop ---")
    epoch_losses = []
    # 记录可训练参数的变化
    param_history = {
        'G0_dB': [],
        'm_phi_0': [],
        'm_phi_1': [],
        'm_phi_2': []
    }
    # 记录参数轨迹
    G0_dB_hist = []
    m_phi_hist = []  # list of np arrays per epoch
    readout_norm_hist = []  # L2 norm of readout weights (or ridge W_out)

    # --- 可视化：训练/测试数据与标签是否对齐（仅取前50点，避免太密） ---
    os.makedirs('results', exist_ok=True)
    try:
        num_show = min(50, train_len)
        if p['window_size'] == 1:
            train_inputs_view = Input_Windows[train_indices][:num_show, 0]
        else:
            train_inputs_view = Input_Windows[train_indices][:num_show].mean(axis=1)
        train_targets_view = Target_Outputs[train_indices][:num_show]
        plt.figure(figsize=(10, 4))
        plt.plot(train_inputs_view, label='Train Input', alpha=0.8)
        plt.plot(train_targets_view, label='Train Target', alpha=0.8)
        plt.title('Train: input vs target (first {} samples)'.format(num_show))
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig('results/train_input_target.png', dpi=150)

        num_show_test = min(50, len(Input_Windows[test_indices]))
        if p['window_size'] == 1:
            test_inputs_view = Input_Windows[test_indices][:num_show_test, 0]
        else:
            test_inputs_view = Input_Windows[test_indices][:num_show_test].mean(axis=1)
        test_targets_view = Target_Outputs[test_indices][:num_show_test]
        plt.figure(figsize=(10, 4))
        plt.plot(test_inputs_view, label='Test Input', alpha=0.8)
        plt.plot(test_targets_view, label='Test Target', alpha=0.8)
        plt.title('Test: input vs target (first {} samples)'.format(num_show_test))
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig('results/test_input_target.png', dpi=150)
    except Exception as e:
        print(f"[Warn] Failed to create alignment plots: {e}")

    if p['train_mode'] == 'ridge':
        # 仅训练物理层（m_phi, G0_dB），读出用岭回归闭式解
        for param in model.parameters():
            param.requires_grad = False
        model.m_phi.requires_grad = True
        model.G0_dB.requires_grad = True
        optimizer = torch.optim.Adam([model.m_phi, model.G0_dB], lr=p['learning_rate'])
        for epoch in tqdm(range(p['phase2_epochs']), desc="Training (ridge)"):
            model.train()
            optimizer.zero_grad()
            states_all = model.get_states(u_all_dev, washout_len)
            states_train = states_all[:train_len, :]
            X = states_train
            XtX = X.t() @ X
            regI = p['ridge_lambda'] * torch.eye(X.shape[1], device=device)
            if p['task'].lower() == 'pam4':
                pam_levels = torch.tensor([-3., -1., 1., 3.], device=device)
                y_train_levels = pam_levels[y_train_dev]
                y_vec = y_train_levels.unsqueeze(1)
            else:
                y_vec = y_train_dev.unsqueeze(1)
            W_out = torch.linalg.solve(XtX + regI, X.t() @ y_vec)
            pred_train = (states_train @ W_out).squeeze(1)
            if p['task'].lower() == 'pam4':
                loss = torch.mean((pred_train - y_train_levels)**2)
            else:
                loss = torch.mean((pred_train - y_train_dev)**2)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            param_history['G0_dB'].append(float(model.G0_dB.item()))
            m_phi_vals = model.m_phi.detach().cpu().numpy()
            param_history['m_phi_0'].append(float(m_phi_vals[0]))
            param_history['m_phi_1'].append(float(m_phi_vals[1]))
            param_history['m_phi_2'].append(float(m_phi_vals[2]))
            # 记录参数
            G0_dB_hist.append(float(model.G0_dB.detach().cpu().item()))
            m_phi_hist.append(model.m_phi.detach().cpu().numpy().copy())
            readout_norm_hist.append(float(torch.linalg.norm(W_out).detach().cpu().item()))
    else:
        # full：两阶段（可按你当前配置的 phase1/phase2）
        # Phase1: 仅训 readout
        for param in model.parameters():
            param.requires_grad = False
        for param in model.readout.parameters():
            param.requires_grad = True
        optimizer = torch.optim.Adam(filter(lambda t: t.requires_grad, model.parameters()), lr=p['learning_rate'])
        for epoch in tqdm(range(p['phase1_epochs']), desc="Training (phase1: readout)"):
            model.train()
            optimizer.zero_grad()
            predictions_all_valid = model(u_all_dev, washout_len)
            predictions_train = predictions_all_valid[:train_len]
            if p['task'].lower() == 'pam4':
                loss = criterion(predictions_train, y_train_dev)
            else:
                loss = criterion(predictions_train, y_train_dev)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            param_history['G0_dB'].append(float(model.G0_dB.item()))
            m_phi_vals = model.m_phi.detach().cpu().numpy()
            param_history['m_phi_0'].append(float(m_phi_vals[0]))
            param_history['m_phi_1'].append(float(m_phi_vals[1]))
            param_history['m_phi_2'].append(float(m_phi_vals[2]))

        # Phase2: 解冻全参
        for param in model.parameters():
            param.requires_grad = True
        optimizer = torch.optim.Adam(model.parameters(), lr=p['learning_rate'])
        for epoch in tqdm(range(p['phase2_epochs']), desc="Training (phase2: full)"):
            model.train()
            optimizer.zero_grad()
            predictions_all_valid = model(u_all_dev, washout_len)
            predictions_train = predictions_all_valid[:train_len]
            if p['task'].lower() == 'pam4':
                loss = criterion(predictions_train, y_train_dev)
            else:
                loss = criterion(predictions_train, y_train_dev)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            param_history['G0_dB'].append(float(model.G0_dB.item()))
            m_phi_vals = model.m_phi.detach().cpu().numpy()
            param_history['m_phi_0'].append(float(m_phi_vals[0]))
            param_history['m_phi_1'].append(float(m_phi_vals[1]))
            param_history['m_phi_2'].append(float(m_phi_vals[2]))

    print("\n--- Training Finished ---")

    # 初始化评估变量
    ser = None
    nmse_var = None
    nmse_energy = None
    mae = None
    corr = None
    pred_classes = None

    # --- 6. 最终评估 ---
    print("--- 6. Final Evaluation ---")
    model.eval() # Set model to evaluation mode
    with torch.no_grad():
        if p.get('train_mode', 'full') == 'ridge':
            # 基于最终物理参数，用岭回归重算 W_out 并评估
            states_all = model.get_states(u_all_dev, washout_len)
            states_train = states_all[:train_len, :]
            states_test = states_all[train_len:, :]
            X = states_train
            XtX = X.t() @ X
            regI = p['ridge_lambda'] * torch.eye(X.shape[1], device=device)
            if p['task'].lower() == 'pam4':
                pam_levels = torch.tensor([-3., -1., 1., 3.], device=device)
                y_train_levels = pam_levels[y_train_dev]
                y_vec = y_train_levels.unsqueeze(1)
            else:
                y_vec = y_train_dev.unsqueeze(1)
            W_out = torch.linalg.solve(XtX + regI, X.t() @ y_vec)
            pred_train = (states_train @ W_out).squeeze(1)
            pred_test = (states_test @ W_out).squeeze(1)
            predicted_train = pred_train.cpu().numpy()
            predicted_test = pred_test.cpu().numpy()
        else:
            # 使用读出层前向预测
            predictions_full = model(u_all_dev, washout_len)
            predicted_train = predictions_full[:train_len].cpu().numpy()
            predicted_test = predictions_full[train_len:].cpu().numpy()
        target_train = y_all_torch[train_indices].numpy()
        target_test = y_all_torch[test_indices].numpy()

    print(f"Final G0_dB: {model.G0_dB.item():.4f}")
    print(f"Final m_phi: {model.m_phi.detach().cpu().numpy()}")

    # 保存目录
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 清除results目录中的旧图片文件，保留新产生的图片
    import glob
    old_images = glob.glob('results/*.png')
    for img_file in old_images:
        try:
            os.remove(img_file)
            print(f"Removed old image: {img_file}")
        except Exception as e:
            print(f"Failed to remove {img_file}: {e}")
    
    # 也清除旧的npy文件
    old_npy = glob.glob('results/*.npy')
    for npy_file in old_npy:
        try:
            os.remove(npy_file)
            print(f"Removed old data: {npy_file}")
        except Exception as e:
            print(f"Failed to remove {npy_file}: {e}")
    
    print("--- Cleared old results files ---")

    # 保存训练损失曲线
    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/training_loss.png', dpi=150)
    
    # 绘制参数变化曲线
    plt.figure(figsize=(12, 8))
    
    # G0_dB 变化
    plt.subplot(2, 2, 1)
    plt.plot(param_history['G0_dB'], 'b-', linewidth=2)
    plt.title('G0_dB Evolution')
    plt.xlabel('Epoch')
    plt.ylabel('G0_dB')
    plt.grid(True)
    
    # m_phi 变化
    plt.subplot(2, 2, 2)
    plt.plot(param_history['m_phi_0'], 'r-', label='m_phi[0]', linewidth=2)
    plt.plot(param_history['m_phi_1'], 'g-', label='m_phi[1]', linewidth=2)
    plt.plot(param_history['m_phi_2'], 'b-', label='m_phi[2]', linewidth=2)
    plt.title('m_phi Evolution')
    plt.xlabel('Epoch')
    plt.ylabel('m_phi')
    plt.legend()
    plt.grid(True)
    
    # 损失曲线
    plt.subplot(2, 2, 3)
    plt.plot(epoch_losses, 'purple', linewidth=2)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # 参数变化率（相邻epoch的差值）
    plt.subplot(2, 2, 4)
    if len(param_history['G0_dB']) > 1:
        g0_diff = np.diff(param_history['G0_dB'])
        plt.plot(g0_diff, 'b-', label='G0_dB diff', alpha=0.7)
    if len(param_history['m_phi_0']) > 1:
        m0_diff = np.diff(param_history['m_phi_0'])
        plt.plot(m0_diff, 'r-', label='m_phi[0] diff', alpha=0.7)
    plt.title('Parameter Change Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Change')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/parameter_evolution.png', dpi=150)
    
    # 预测结果可视化
    num_show = min(50, len(predicted_test))
    plt.figure(figsize=(12, 4))
    
    if p['task'].lower() == 'pam4' and ser is not None:
        # PAM4: 显示连续预测值和量化后的符号
        plt.subplot(1, 2, 1)
        plt.plot(predicted_test[:num_show], 'r-', label='Predicted Levels', alpha=0.8)
        pam_levels_np = np.array([-3., -1., 1., 3.])
        target_levels = pam_levels_np[target_test[:num_show].astype(int)]
        plt.plot(target_levels, 'b-', label='Target Levels', alpha=0.8)
        plt.title(f'PAM4 Prediction vs Target (SER={ser:.4f})')
        plt.xlabel('Sample Index')
        plt.ylabel('Signal Level')
        plt.legend()
        plt.grid(True)
        
        # 量化后的符号对比
        plt.subplot(1, 2, 2)
        if pred_classes is not None:
            plt.plot(pred_classes[:num_show], 'r-', label='Predicted Classes', alpha=0.8)
        plt.plot(target_test[:num_show], 'b-', label='Target Classes', alpha=0.8)
        plt.title('PAM4 Class Prediction vs Target')
        plt.xlabel('Sample Index')
        plt.ylabel('Class Index')
        plt.legend()
        plt.grid(True)
    else:
        # NARMA10: 显示预测值和目标值
        plt.subplot(1, 2, 1)
        plt.plot(predicted_test[:num_show], 'r-', label='Prediction', alpha=0.8)
        plt.plot(target_test[:num_show], 'b-', label='Target', alpha=0.8)
        title_str = f'NARMA10 Prediction vs Target'
        if nmse_var is not None:
            title_str += f' (NMSE_var={nmse_var:.2e})'
        plt.title(title_str)
        plt.xlabel('Sample Index')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)
        
        # 散点图显示预测精度
        plt.subplot(1, 2, 2)
        plt.scatter(target_test[:num_show], predicted_test[:num_show], alpha=0.6, s=20)
        min_val = min(target_test[:num_show].min(), predicted_test[:num_show].min())
        max_val = max(target_test[:num_show].max(), predicted_test[:num_show].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='Perfect Prediction')
        title_str = 'Prediction Scatter'
        if corr is not None:
            title_str += f' (Corr={corr:.3f})'
        plt.title(title_str)
        plt.xlabel('Target')
        plt.ylabel('Prediction')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/prediction_results.png', dpi=150)

    # 保存参数随 epoch 变化的曲线
    try:
        if len(G0_dB_hist) > 0:
            plt.figure(figsize=(7, 3))
            plt.plot(G0_dB_hist, label='G0_dB')
            plt.xlabel('Epoch')
            plt.ylabel('G0_dB')
            plt.title('G0_dB trajectory')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('results/param_traj_G0_dB.png', dpi=150)

        if len(m_phi_hist) > 0:
            m_phi_arr = np.vstack(m_phi_hist)  # [epochs, num_tones]
            # 单独曲线
            for i in range(m_phi_arr.shape[1]):
                plt.figure(figsize=(7, 3))
                plt.plot(m_phi_arr[:, i], label=f'm_phi[{i}]')
                plt.xlabel('Epoch')
                plt.ylabel('Value')
                plt.title(f'm_phi[{i}] trajectory')
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(f'results/param_traj_m_phi_{i}.png', dpi=150)
            # 合并到一张图
            plt.figure(figsize=(8, 4))
            for i in range(m_phi_arr.shape[1]):
                plt.plot(m_phi_arr[:, i], label=f'm_\u03c6[{i}]')
            plt.xlabel('Epoch')
            plt.ylabel('Value')
            plt.title('m_\u03c6 trajectories (all tones)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('results/param_traj_m_phi_all.png', dpi=150)

        if len(readout_norm_hist) > 0 and not all([np.isnan(x) for x in readout_norm_hist]):
            plt.figure(figsize=(7, 3))
            plt.plot(readout_norm_hist, label='readout ||W||')
            plt.xlabel('Epoch')
            plt.ylabel('L2 Norm')
            plt.title('Readout weight norm trajectory')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('results/param_traj_readout_norm.png', dpi=150)
    except Exception as e:
        print(f"[Warn] Failed to create parameter trajectory plots: {e}")

    if p['task'].lower() == 'pam4':
        target_classes = target_test.astype(int)
        if p.get('train_mode', 'full') == 'ridge':
            # 岭回归输出为连续电平，量化到最近电平后评估
            pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
            ser = float(np.mean(pred_classes != target_classes))
            print(f"Symbol Error Rate (SER) on Test Set: {ser:.6f}")
            # 保存数组
            np.save('results/pam4_levels_pred_test.npy', predicted_test)
            np.save('results/pam4_target_classes.npy', target_classes)
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(target_classes, pred_classes, labels=[0,1,2,3])
            np.save('results/pam4_confusion_matrix.npy', cm)
        else:
            # 分类头：直接用 logits
            logits_test = predictions_full[train_len:].cpu().numpy()
            pred_classes = np.argmax(logits_test, axis=1)
            ser = float(np.mean(pred_classes != target_classes))
            print(f"Symbol Error Rate (SER) on Test Set: {ser:.6f}")
            np.save('results/pam4_logits_test.npy', logits_test)
            np.save('results/pam4_target_classes.npy', target_classes)
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(target_classes, pred_classes, labels=[0,1,2,3])
            np.save('results/pam4_confusion_matrix.npy', cm)
        plt.figure(figsize=(4,4))
        plt.imshow(cm, cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.colorbar()
        plt.tight_layout()
        plt.savefig('results/pam4_confusion_matrix.png', dpi=150)
        # 可视化
        plt.figure(figsize=(10, 6))
        # 将类别映射回电平仅用于可视化
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        plt.plot(pam_levels[target_classes[:50]], 'b-', label='Target Symbols')
        plt.plot(pam_levels[pred_classes[:50]], 'r--', label='Predicted Symbols')
        plt.title(f"PAM4 Result (SER = {ser:.4f})")
        plt.xlabel("Test Set Timestep")
        plt.ylabel("Signal Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('results/pam4_result.png', dpi=150)

        # 额外：测试集 输入vs目标（前50）
        try:
            num_show_test = min(50, len(Input_Windows[test_indices]))
            if p['window_size'] == 1:
                test_inputs_view = Input_Windows[test_indices][:num_show_test, 0]
            else:
                test_inputs_view = Input_Windows[test_indices][:num_show_test].mean(axis=1)
            test_targets_view = Target_Outputs[test_indices][:num_show_test]
            plt.figure(figsize=(10, 4))
            plt.plot(test_inputs_view, label='Test Input', alpha=0.8)
            # 将类别标签映射回电平
            plt.plot(pam_levels[test_targets_view.astype(int)], label='Test Target (levels)', alpha=0.8)
            plt.title('Test: input vs target (first {} samples)'.format(num_show_test))
            plt.xlabel('Index'); plt.ylabel('Value')
            plt.legend(); plt.grid(True); plt.tight_layout()
            plt.savefig('results/test_input_target_pam4.png', dpi=150)
        except Exception as e:
            print(f"[Warn] Failed to create test input-target plot (PAM4): {e}")

        # 保存指标与模型
        metrics = {
            'task': 'pam4',
            'ser': ser,
            'final_G0_dB': float(model.G0_dB.item()),
            'final_m_phi': [float(x) for x in model.m_phi.detach().cpu().numpy()],
            'train_loss_last': epoch_losses[-1] if len(epoch_losses) > 0 else None
        }
        with open('results/metrics_pam4.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        torch.save({'model_state_dict': model.state_dict(), 'params': p}, 'checkpoints/best_model_pam4.pth')
    else:
        # 计算NMSE
        # 保存数组方便复现
        np.save('results/narma10_predicted_test.npy', predicted_test)
        np.save('results/narma10_target_test.npy', target_test)
        # NMSE（两种常见定义，避免歧义）：
        # 1) 基于方差：NMSE_var = MSE / Var(y)
        # 2) 基于能量：NMSE_energy = ||e||^2 / ||y||^2（等价于 MSE / mean(y^2) 若均值为0）
        err = predicted_test - target_test
        mse = float(np.mean(err**2))
        var_y = float(np.var(target_test)) + 1e-12
        nmse_var = float(mse / var_y)
        nmse_energy = float(np.sum(err**2) / (np.sum(target_test**2) + 1e-12))
        print(f"NMSE_var (MSE/Var): {nmse_var:.6e}; NMSE_energy: {nmse_energy:.6e}")

        # 额外指标
        mae = float(np.mean(np.abs(predicted_test - target_test)))
        corr = float(np.corrcoef(predicted_test, target_test)[0,1])
        print(f"MAE: {mae:.6e}, Corr: {corr:.4f}")

        # 可视化
        plt.figure(figsize=(10, 6))
        plt.plot(target_test[:50], 'b-', label='Target')
        plt.plot(predicted_test[:50], 'r--', label='Prediction')
        plt.title(f"NARMA10 Prediction (NMSE_var = {nmse_var:.4e})")
        plt.xlabel("Test Set Timestep")
        plt.ylabel("Signal Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('results/narma10_result.png', dpi=150)

        # 额外：已保存训练/测试输入对齐图，另存一张通用预测对齐（前50）
        try:
            plt.figure(figsize=(10, 4))
            plt.plot(target_test[:50], label='Target', alpha=0.9)
            plt.plot(predicted_test[:50], label='Prediction', alpha=0.9)
            plt.title('Test: prediction vs target (first 50)')
            plt.xlabel('Index'); plt.ylabel('Value')
            plt.legend(); plt.grid(True); plt.tight_layout()
            plt.savefig('results/test_pred_vs_target.png', dpi=150)
        except Exception as e:
            print(f"[Warn] Failed to create generic pred-vs-target plot: {e}")

        # 保存指标与模型
        metrics = {
            'task': 'narma10',
            'nmse_var': nmse_var,
            'nmse_energy': nmse_energy,
            'mae': mae,
            'corr': corr,
            'final_G0_dB': float(model.G0_dB.item()),
            'final_m_phi': [float(x) for x in model.m_phi.detach().cpu().numpy()],
            'train_loss_last': epoch_losses[-1] if len(epoch_losses) > 0 else None
        }
        with open('results/metrics_narma10.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        torch.save({'model_state_dict': model.state_dict(), 'params': p}, 'checkpoints/best_model_narma10.pth')

if __name__ == '__main__':
    main()