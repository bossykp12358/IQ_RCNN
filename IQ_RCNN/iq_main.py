# iq_main.py - IQ调制器版本的主程序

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
from iq_model import IQ_RCNN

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
        'num_epochs': 50,
        'phase1_epochs': 50,
        'phase2_epochs': 100,
        'learning_rate': 1e-2,  # 降低基础学习率
        'conv_lr': 5e-2,        # 卷积核使用更高学习率
        'gain_lr': 5e-3,        # 增益使用很低学习率，保持稳定
        'train_mode': 'ridge',   # 'full' 训练全部参数；'ridge' 仅训物理参数、读出用岭回归
        'ridge_lambda': 1e-5,
        'data_len': 10000, # 训练、测试、冲刷阶段数据总长度
        'window_size': 1,
        'N_virtual_neurons': 32,
        'input_scaling': 1,
        'f_mod': 10e9,
        'beta2_loop_total': 1e-26,
        'loop_loss_dB': 1.0,
        'conv_kernel_size': 7, # IQ卷积核大小
        'N_points': 2**10,
        'f_mod_index_step': 20,
        'injection_mode': 'center'  # 'center'：仅中心神经元注入；'masked'：使用掩膜注入
    }
    p['omega_mod'] = 2 * np.pi * p['f_mod']
    # leak_rate 应为(0~1)的线性因子，用于环路能量衰减；从 dB 迁移时请显式设定
    # 这里保留兼容：如果未显式提供就沿用 loop_loss_dB，但下游代码将进行夹取
    p['leak_rate'] = float(p.get('leak_rate', p['loop_loss_dB']))
    
    # --- 2. 构建仿真网格和掩膜 ---
    print("--- 2. Building Grid and Masks ---")
    p['df'] = p['f_mod'] / p['f_mod_index_step']
    p['dt'] = 1 / (p['df'] * p['N_points'])
    p['t'] = np.arange(-p['N_points']/2, p['N_points']/2) * p['dt']
    p['omega'] = 2 * np.pi * np.arange(-p['N_points']/2, p['N_points']/2) * p['df']
    center_idx = p['N_points'] // 2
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
        
        # --- 关键物理修正 ---
        # PAM4原始信号是双极性的 {-3, -1, 1, 3}。
        # 储层是线性的，而读出是模平方 |E|^2 (光强探测)。
        # 如果不加偏置，+3 和 -3 产生的状态互为相反数，但模平方后完全相同，导致符号信息丢失。
        # 这里引入偏置（Bias），模拟光偏置或将信号平移为单极性，打破对称性。
        # u 已经归一化(std=1)，范围约 [-3, 3]，加 3.0 偏移量足以使其绝大部分为正。
        print("Applying input bias to break symmetry for intensity detection...")
        u = u + 3.0
        
        pam_levels = np.array([-3, -1, 1, 3], dtype=float)
        level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
        y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    else:
        u, y_target = generate_narma10_data(data_len=p['data_len'], seed=42)
    
    num_total_samples = p['data_len'] - p['window_size'] -1 # 修正长度以匹配目标
    Input_Windows = np.array([u[k:k+p['window_size']] for k in range(num_total_samples)])
    # 任务对齐：分类(当前符号) vs 预测(下一时刻)
    if p['task'].lower() == 'pam4':
        # PAM4均衡：用失真信号预测原始符号类别
        # 输入是失真信号u[k]，目标是原始符号y_target[k]
        Target_Outputs = np.array([y_target[k] for k in range(num_total_samples)])
    else:
        # NARMA10预测：预测下一时刻
        Target_Outputs = np.array([y_target[k + p['window_size']] for k in range(num_total_samples)])
    
    washout_len = 250  # 减少washout长度
    train_len = 5000   # 保持训练集大小
    p['washout_len'] = washout_len # store for plotting
    p['train_len'] = train_len     # store for plotting

    train_indices = slice(washout_len, washout_len + train_len)
    test_indices = slice(washout_len + train_len, num_total_samples)

    u_all_torch = torch.from_numpy(Input_Windows).float()
    if p['task'].lower() == 'pam4':
        y_all_torch = torch.from_numpy(Target_Outputs).long()
    else:
        y_all_torch = torch.from_numpy(Target_Outputs).float()

    # --- 4. 初始化模型、优化器和损失函数 ---
    print("--- 4. Initializing IQ Model and Optimizer ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
    print(f"Using device: {device}")
    
    model = IQ_RCNN(p).to(device)
    optimizer = None
    if p['task'].lower() == 'pam4':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    u_all_dev = u_all_torch.to(device, non_blocking=True)
    y_train_dev = y_all_torch[train_indices].to(device, non_blocking=True)

    # --- 5. 训练循环 ---
    print("--- 5. Starting Training Loop ---")
    epoch_losses = []
    # 记录可训练参数的变化
    param_history = {
        'G0_dB': [],
        'conv_magnitude': [],
        'conv_phase': [],
        'conv_total_energy': []
    }
    
    # 清理旧的 .npy 和 .json 文件（相对脚本目录，避免工作目录变化导致找不到路径）
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for old_file in list(results_dir.glob("*.npy")) + list(results_dir.glob("*.json")):
        try:
            old_file.unlink()
        except OSError as e:
            print(f"Error removing {old_file}: {e}")


    if p['train_mode'] == 'ridge':
        # === Ridge 模式：只训练物理层（IQ 卷积核），读出层采用闭式岭回归解，不通过梯度更新 ===
        # 冻结模型中所有参数（包括 conv_kernel、readout、BatchNorm 等）
        for param in model.parameters():
            param.requires_grad = False
        # 仅解冻物理卷积核；这是 Ridge 模式下唯一被反向传播更新的参数
        model.conv_kernel.requires_grad = True
        # 优化器只接管 conv_kernel（其它参数 requires_grad=False，不会产生梯度）
        optimizer = torch.optim.Adam([
            {'params': model.conv_kernel, 'lr': p['conv_lr']}
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

        # 分类任务使用带类别权重的CE，缓解类偏置
        ce_cls = None
        if p['task'].lower() == 'pam4':
            with torch.no_grad():
                binc = torch.bincount(y_train_dev, minlength=4).float()
                print(f"PAM4类别分布: {binc.cpu().numpy()}")
                # 使用更温和的权重计算，避免过度补偿
                total_samples = binc.sum()
                expected_per_class = total_samples / 4.0
                w = expected_per_class / (binc + 1e-6)  # 更温和的权重
                w = w / w.mean()  # 归一化到均值1
                print(f"计算的类别权重: {w.cpu().numpy()}")
                
                # 如果类别0的权重过高，限制最大权重
                max_weight = 3.0  # 限制最大权重
                w = torch.clamp(w, 0.5, max_weight)
                print(f"限制后的类别权重: {w.cpu().numpy()}")
            ce_cls = nn.CrossEntropyLoss(weight=w)

        def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
            """稳定的多任务岭回归解: (X^T X + λI)^-1 X^T Y，必要时自适应增大λ或使用pinv"""
            lam = max(float(base_lambda), 1e-6)
            eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
            XtX = X.t() @ X
            rhs = X.t() @ Y
            for _ in range(5):
                try:
                    return torch.linalg.solve(XtX + lam * eye, rhs)
                except Exception:
                    lam *= 10.0
            # 后备：pinv
            return torch.linalg.pinv(XtX + lam * eye) @ rhs
        
        entropy_alpha = 1e-3 if p['task'].lower() == 'pam4' else 0.0
        for epoch in tqdm(range(p['phase2_epochs']), desc="Training (IQ Ridge)"):
            model.train()
            optimizer.zero_grad()
            states_all = model.get_states(u_all_dev, washout_len)
            states_train = states_all[:train_len, :]
            # Standardize states on training set
            mu = states_train.mean(dim=0, keepdim=True)
            sigma = states_train.std(dim=0, keepdim=True) + 1e-6
            Xs = (states_train - mu) / sigma
            # Augment bias term for intercept
            ones_col = torch.ones(Xs.shape[0], 1, device=device)
            X = torch.cat([Xs, ones_col], dim=1)
            if p['task'].lower() == 'pam4':
                # 修正：Ridge分类问题。使用One-hot + MSE进行回归往往效果不佳且缺乏概率解释。
                # 鉴于PAM4具有度量特性（电平-3, -1, 1, 3），我们将其视为回归问题处理。
                # 这样既利用了PAM4的物理特性，也解决了One-hot MSE的局限性。
                
                # 1. 构造电平目标 (Batch, 1)
                pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=Xs.dtype)
                y_levels = pam_levels_t[y_train_dev] # Map indices 0..3 to levels
                Y = y_levels.unsqueeze(1)
            else:
                # Center target for regression
                y_vec = (y_train_dev - y_train_dev.mean()).unsqueeze(1)
                Y = y_vec
            
            W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
            preds_train = X @ W_out
            
            if p['task'].lower() == 'pam4':
                # 使用MSE Loss来更新物理参数（因为Readout现在是回归拟合）
                loss = torch.mean((preds_train.squeeze(1) - y_levels)**2)
                # 移除之前的CrossEntropy和Entropy正则化，因为现在是纯回归
            else:
                loss = torch.mean((preds_train.squeeze(1) - y_train_dev)**2)
            loss.backward()
            optimizer.step()
            
            # 不再强制单位能量；仅记录范数用于监控
            
            scheduler.step()
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            # 固定增益=1，不再记录G0轨迹
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                # 记录卷积核范数（等效环路增益）
                total_energy = torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item()
                param_history['conv_total_energy'].append(total_energy)
                mags = torch.abs(conv_kernel).detach().cpu().numpy()
                print(f"[IQ Ridge Epoch {epoch+1}] |H| stats -> min:{mags.min():.3e}, max:{mags.max():.3e}, mean:{mags.mean():.3e}, L2:{total_energy:.3e}")
    else:
        # full：两阶段训练，会同时更新物理卷积核 + 读出层 + BN 等所有可训练参数
        # Phase1: 仅训 readout（将物理层视为固定特征提取器）
        for param in model.parameters():
            param.requires_grad = False  # 先冻结所有参数
        for param in model.readout.parameters():
            param.requires_grad = True   # 只解冻读出层权重 / 偏置
        # 使用分层学习率（此时 conv_params 虽然在优化器参数组中，但其 requires_grad=False，不会产生梯度）
        conv_params = [model.conv_kernel]                 # 物理卷积核（在 Phase2 中才真正参与训练）
        readout_params = [p for p in model.readout.parameters()]  # 读出层参数（Phase1+Phase2 都会训练）
        
        optimizer = torch.optim.Adam([
            {'params': conv_params, 'lr': p['conv_lr']},          # Phase1 实际上不会更新（无梯度）
            {'params': readout_params, 'lr': p['learning_rate']}  # Phase1 真正被更新的参数
        ], weight_decay=1e-4)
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
            
            # 不再强制单位能量；仅记录范数用于监控
            
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            # 固定增益=1，不再记录G0轨迹
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                total_energy = torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item()
                param_history['conv_total_energy'].append(total_energy)
                mags = torch.abs(conv_kernel).detach().cpu().numpy()
                print(f"[Phase1 Epoch {epoch+1}] |H| stats -> min:{mags.min():.3e}, max:{mags.max():.3e}, mean:{mags.mean():.3e}, L2:{total_energy:.3e}")

        # Phase2: 解冻全参（conv_kernel + readout + BN 等），做联合微调
        for param in model.parameters():
            param.requires_grad = True
        # 使用分层学习率：物理卷积核用较大学习率，读出层用基础学习率
        conv_params = [model.conv_kernel]                         # 物理参数（卷积核）参与训练
        readout_params = [p for p in model.readout.parameters()]  # 数字读出层
        
        optimizer = torch.optim.Adam([
            {'params': conv_params, 'lr': p['conv_lr']},
            {'params': readout_params, 'lr': p['learning_rate']}
        ], weight_decay=1e-4)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # 不再强制单位能量；仅记录范数用于监控
            
            epoch_losses.append(float(loss.item()))
            
            # 记录参数变化
            # 固定增益=1，不再记录G0轨迹
            with torch.no_grad():
                conv_kernel = model.get_conv_kernel()
                param_history['conv_magnitude'].append(torch.abs(conv_kernel).cpu().numpy())
                param_history['conv_phase'].append(torch.angle(conv_kernel).cpu().numpy())
                total_energy = torch.sqrt(torch.sum(torch.abs(conv_kernel)**2)).item()
                param_history['conv_total_energy'].append(total_energy)
                mags = torch.abs(conv_kernel).detach().cpu().numpy()
                print(f"[Phase2 Epoch {epoch+1}] |H| stats -> min:{mags.min():.3e}, max:{mags.max():.3e}, mean:{mags.mean():.3e}, L2:{total_energy:.3e}")

    print("\n--- Training Finished ---")

    # 初始化评估变量
    ser = None
    nmse_var = None
    nmse_energy = None
    mae = None
    corr = None
    pred_classes = None
    metrics = {'task': p['task']} # 初始化指标字典

    # --- 6. 最终评估 ---
    print("--- 6. Final Evaluation ---")
    model.eval()
    debug_data_processed = None
    with torch.no_grad():
        if p.get('train_mode', 'full') == 'ridge':
            # 基于最终物理参数，用岭回归重算 W_out 并评估
            states_all, debug_data = model.get_states(u_all_dev, washout_len, debug=True)
            # Standardize using training statistics
            states_train = states_all[:train_len, :]
            states_test = states_all[train_len:, :]
            mu = states_train.mean(dim=0, keepdim=True)
            sigma = states_train.std(dim=0, keepdim=True) + 1e-6
            Xs_train = (states_train - mu) / sigma
            Xs_test = (states_test - mu) / sigma
            # Augment bias
            ones_train = torch.ones(Xs_train.shape[0], 1, device=device)
            X = torch.cat([Xs_train, ones_train], dim=1)
            if p['task'].lower() == 'pam4':
                # 修正评估逻辑：Ridge模式下现在是回归预测电平
                pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=Xs_train.dtype)
                y_levels = pam_levels_t[y_train_dev]
                Y = y_levels.unsqueeze(1)
            else:
                Y = y_train_dev.unsqueeze(1)
            W_out = ridge_closed_form(X, Y, p['ridge_lambda'])
            ones_test = torch.ones(Xs_test.shape[0], 1, device=device)
            X_test = torch.cat([Xs_test, ones_test], dim=1)
            preds_train = X @ W_out
            preds_test = X_test @ W_out
            if p['task'].lower() == 'pam4':
                # 预测结果已经是连续电平值，无需argmax
                predicted_test = preds_test.squeeze(1).cpu().numpy()
            else:
                predicted_test = preds_test.squeeze(1).cpu().numpy()
        else:
            # 使用读出层前向预测
            predictions_full, debug_data = model(u_all_dev, washout_len, debug=True)
            predictions_train_tensor = predictions_full[:train_len]
            predictions_test_tensor = predictions_full[train_len:]
            if p['task'].lower() == 'pam4':
                predicted_test = torch.argmax(predictions_test_tensor, dim=1).cpu().numpy()
            else:
                predicted_test = predictions_test_tensor.cpu().numpy()

        # 先定义target变量
        target_train = y_all_torch[train_indices].numpy()
        target_test = y_all_torch[test_indices].numpy()
        
        # 然后进行调试输出
        if p['task'].lower() == 'pam4':
            # 统一将预测结果转换为类别索引以便统计分布
            if p.get('train_mode', 'full') == 'ridge':
                pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
                # 连续值 -> 最近电平索引
                pred_indices = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
            else:
                # Full模式下已经是类别索引
                pred_indices = predicted_test.astype(int)
                
            print(f"测试集预测分布: {np.bincount(pred_indices, minlength=4)}")
            print(f"测试集真实分布: {np.bincount(target_test.astype(int), minlength=4)}")

    if debug_data:
        debug_data_processed = {
            'raw_input': u_all_dev.cpu().numpy(), # 使用原始输入进行可视化
            'projected_inputs': debug_data['projected_inputs'],
            'neuron_states_over_time': debug_data['neuron_states_over_time']
        }

    print(f"Final G0_dB: {model.get_G0_dB().item():.4f}")
    conv_kernel_final = model.get_conv_kernel()
    print(f"Final Conv Kernel Real: {conv_kernel_final.real.detach().cpu().numpy()}")
    print(f"Final Conv Kernel Imag: {conv_kernel_final.imag.detach().cpu().numpy()}")
    print(f"Final Conv Kernel Magnitude: {torch.abs(conv_kernel_final).detach().cpu().numpy()}")

    # --- 7. 评估指标计算 ---
    print("--- 7. Performance Evaluation ---")
    if p['task'].lower() == 'pam4':
        target_classes = target_test.astype(int)
        
        # 统一处理预测结果，无论来源是ridge还是full
        if p.get('train_mode', 'full') == 'ridge':
            # 岭回归输出为连续电平，量化到最近电平后评估
            pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels_np), axis=1)
        else: # full
            pred_classes = predicted_test # 已是类别索引

        # 统一计算 SER
        ser = float(np.mean(pred_classes != target_classes))
        print(f"Symbol Error Rate (SER) on Test Set: {ser:.6f}")
        metrics['ser'] = ser

        # 保存数组
        np.save(results_dir / 'pam4_levels_pred_test.npy', predicted_test)
        np.save(results_dir / 'pam4_target_classes.npy', target_classes)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(target_classes, pred_classes, labels=[0,1,2,3])
        np.save(results_dir / 'pam4_confusion_matrix.npy', cm)
        
        plt.figure(figsize=(5, 5))
        plt.imshow(cm, cmap='Blues', interpolation='nearest')
        
        # 计算 SER 并显示在标题中
        ser_val = metrics.get('ser', 0.0)
        plt.title(f'PAM4 Confusion Matrix (SER={ser_val:.5f})')
        
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.colorbar()
        tick_marks = np.arange(4)
        plt.xticks(tick_marks, ['-3', '-1', '1', '3'])
        plt.yticks(tick_marks, ['-3', '-1', '1', '3'])
        plt.tight_layout()
        plt.savefig(results_dir / '06_pam4_confusion_matrix.png', dpi=150)
        plt.close()

        # 保存指标与模型
        metrics.update({
            'final_G0_dB': float(model.get_G0_dB().item()),
            'final_conv_kernel_real': conv_kernel_final.real.detach().cpu().numpy().tolist(),
            'final_conv_kernel_imag': conv_kernel_final.imag.detach().cpu().numpy().tolist(),
            'train_loss_last': epoch_losses[-1] if epoch_losses else None
        })
        with open(results_dir / 'metrics_pam4.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        torch.save({'model_state_dict': model.state_dict(), 'params': p}, 'IQ_checkpoints/iq_best_model_pam4.pth')
    else:
        # 计算NMSE
        # 保存数组方便复现
        np.save(results_dir / 'narma10_predicted_test.npy', predicted_test)
        np.save(results_dir / 'narma10_target_test.npy', target_test)
        # NMSE（两种常见定义，避免歧义）：
        err = predicted_test - target_test
        mse = float(np.mean(err**2))
        var_y = float(np.var(target_test))
        nmse_var = float(mse / (var_y + 1e-12))
        nmse_energy = float(np.sum(err**2) / (np.sum(target_test**2) + 1e-12)) # 修正分母为能量
        print(f"NMSE_var (MSE/Var): {nmse_var:.6e}; NMSE_energy (SSE/SST): {nmse_energy:.6e}")

        # 额外指标
        mae = float(np.mean(np.abs(err)))
        corr = float(np.corrcoef(predicted_test, target_test)[0,1])
        print(f"MAE: {mae:.6e}, Corr: {corr:.4f}")

        metrics.update({
            'nmse_var': nmse_var,
            'nmse_energy': nmse_energy,
            'mae': mae,
            'corr': corr,
        })
        
        # 保存指标与模型
        metrics.update({
            'final_G0_dB': float(model.get_G0_dB().item()),
            'final_conv_kernel_real': conv_kernel_final.real.detach().cpu().numpy().tolist(),
            'final_conv_kernel_imag': conv_kernel_final.imag.detach().cpu().numpy().tolist(),
            'train_loss_last': epoch_losses[-1] if epoch_losses else None
        })
        with open(results_dir / 'metrics_narma10.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        torch.save({'model_state_dict': model.state_dict(), 'params': p}, 'IQ_checkpoints/iq_best_model_narma10.pth')
    
    # --- 8. 生成最终图表 ---
    visualize_all(p, model, debug_data_processed, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs)


def visualize_all(p, model, debug_data, predicted_test, target_test, epoch_losses, param_history, metrics, Target_Outputs):
    """统一的可视化函数，置于文件末尾，包含原有与 main.py 中的可视化。"""
    print("--- 7. Generating Visualizations ---")
    results_dir = Path("IQ_RCNN") / "IQ_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧图
    for old_png in results_dir.glob("*.png"):
        try: old_png.unlink()
        except OSError: pass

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

    # 03: 原始符号 vs 掩膜后时域信号对比
    if debug_data:
        num_plot_points = 50
        washout_len = p.get('washout_len', 256); train_len = p.get('train_len', 1000)
        test_start_idx = washout_len + train_len
        if len(debug_data['raw_input']) > test_start_idx:
            plot_slice = slice(test_start_idx, test_start_idx + num_plot_points)
            raw_input = debug_data['raw_input'][plot_slice]
            projected_input = debug_data['projected_inputs'][plot_slice]
            
            fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            
            # 上图：原始离散符号值
            axs[0].plot(raw_input, 'bo-', label='Raw Discrete Symbols', markersize=6)
            axs[0].set_title('Raw Discrete Symbols (Test Set, first 50)')
            axs[0].set_ylabel('Symbol Value')
            axs[0].grid(True, alpha=0.3)
            
            # 下图：投影后的时域信号（通过投影矩阵从时域映射到频域的中间结果）
            # 显示前几个神经元的投影后时域信号
            show_n = min(3, projected_input.shape[1])
            for i in range(show_n):
                axs[1].plot(projected_input[:, i], '.-', label=f'Neuron {i}', markersize=3)
            
            axs[1].set_title('Projected Input Signals (Time Domain)')
            axs[1].set_xlabel('Time Step')
            axs[1].set_ylabel('Amplitude')
            axs[1].grid(True, alpha=0.3)
            axs[1].legend()
            
            plt.tight_layout()
            plt.savefig(results_dir / '03_input_signals.png', dpi=150)
            plt.close()

            # 03b: 前5符号 × 全部神经元快照（使用与训练相同的物理条件）
            try:
                short_steps = 5
                # 使用训练后的模型状态，但只取前5个符号
                neuron_states_all = np.array(debug_data['neuron_states_over_time'])
                neuron_indices = p['neuron_indices']
                neuron_powers = np.abs(neuron_states_all[:, neuron_indices])**2
                
                fig, axs5 = plt.subplots(short_steps, 1, figsize=(12, 14), sharex=True)
                fig.suptitle('First 5 Symbols → Neuron Power Snapshots (with same physics)', fontsize=16)
                
                # 使用washout_len后的前5个状态，确保物理条件一致
                start_idx = p.get('washout_len', 256)
                for t in range(min(short_steps, neuron_powers.shape[0] - start_idx)):
                    s = neuron_powers[start_idx + t, :]
                    axs5[t].stem(s, basefmt=' ')
                    axs5[t].set_title(f'Symbol t={t} (after washout)')
                    axs5[t].set_ylabel('|A_w|^2')
                    axs5[t].grid(True)
                    axs5[t].set_yscale('log')  # 使用对数坐标以便观察
                
                axs5[-1].set_xlabel('Virtual Neuron Index (frequency bins)')
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                plt.savefig(results_dir / '04_symbols_first5.png', dpi=150)
                plt.close()
            except Exception as e:
                print(f"[Warn] First-5 symbols figure failed: {e}")

            # 04: 神经元状态演化（显示所有32个神经元）
            neuron_states_all = np.array(debug_data['neuron_states_over_time'])
            neuron_indices = p['neuron_indices']
            neuron_powers = np.abs(neuron_states_all[:, neuron_indices])**2
            fig, axs = plt.subplots(2,1, figsize=(12,10), sharex=False)
            
            # 上图：测试段开始时刻所有32个神经元的功率分布
            axs[0].stem(neuron_powers[test_start_idx, :], basefmt=' ')
            axs[0].set_title('All 32 Neurons Power Distribution (at test start)')
            axs[0].set_xlabel('Virtual Neuron Index (0-31)')
            axs[0].set_ylabel('Power |A_w|^2')
            axs[0].grid(True, alpha=0.3)
            
            # 下图：几个时刻的全频谱快照（显示所有神经元）
            snap_ts = [0,5,20,50]
            max_t = min(max(snap_ts), len(debug_data['raw_input']) - test_start_idx -1)
            if max_t>0:
                full_seg = np.abs(neuron_states_all[test_start_idx:test_start_idx+max_t+1, :])**2
                for t in snap_ts:
                    if t < full_seg.shape[0]: 
                        axs[1].plot(full_seg[t, :], label=f't={t}', alpha=0.8)
                axs[1].set_title('Full Spectrum Evolution (all frequency bins)')
                axs[1].set_xlabel('Frequency Bin Index')
                axs[1].set_ylabel('Power |A_w|^2')
                axs[1].grid(True, alpha=0.3)
                axs[1].legend()
                axs[1].set_yscale('log')
            plt.tight_layout()
            plt.savefig(results_dir / '04_neuron_states.png', dpi=150)
            plt.close()

    # 05: 预测 vs 目标（含 main.py 的补充）
    plt.figure(figsize=(12, 4))
    num_show = min(50, len(predicted_test))
    if p['task'].lower() == 'pam4':
        pam_levels = np.array([-3., -1., 1., 3.])
        # 统一解码：
        # - 如果是Ridge模式(回归)，predicted_test是连续电平，需量化为索引
        # - 如果是Full模式(分类)，predicted_test是类别索引或logits
        
        if p.get('train_mode', 'full') == 'ridge':
            # 回归模式：找最近的电平索引
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels), axis=1)
        elif predicted_test.ndim == 1:
            # Full模式且已经是索引
            pred_classes = predicted_test.astype(int)
        else:
            # Full模式且是logits
            pred_classes = np.argmax(predicted_test, axis=1)
            
        pred_levels = pam_levels[pred_classes]
        target_levels = pam_levels[target_test.astype(int)]
        plt.plot(target_levels[:num_show], 'b-', label='Target'); plt.plot(pred_levels[:num_show], 'r--', label='Pred')
        plt.title('PAM4: Prediction vs Target'); plt.grid(True)
    else:
        plt.plot(target_test[:num_show], 'b-', label='Target'); plt.plot(predicted_test[:num_show], 'r--', label='Prediction')
        ttl = 'NARMA10 Prediction vs Target'
        if metrics.get('nmse_var') is not None: ttl += f" (NMSE={metrics['nmse_var']:.2e})"
        plt.title(ttl); plt.grid(True)
    plt.legend(); plt.tight_layout(); plt.savefig(results_dir / '05_prediction_vs_target.png', dpi=150); plt.close()

    # 06: PAM4 混淆矩阵与符号对比（参考 main.py）
    if p['task'].lower() == 'pam4' and 'ser' in metrics:
        from sklearn.metrics import confusion_matrix
        pam_levels = np.array([-3., -1., 1., 3.])
        # 与上方保持一致的类别解码
        if p.get('train_mode', 'full') == 'ridge':
            pred_classes = np.argmin(np.abs(predicted_test[:, None] - pam_levels), axis=1)
        elif predicted_test.ndim == 1:
            pred_classes = predicted_test.astype(int)
        else:
            pred_classes = np.argmax(predicted_test, axis=1)
            
        true_classes = target_test.astype(int)
        cm = confusion_matrix(true_classes, pred_classes, labels=[0,1,2,3])
        plt.figure(figsize=(4,4)); plt.imshow(cm, cmap='Blues'); plt.title('PAM4 Confusion Matrix')
        plt.xlabel('Predicted'); plt.ylabel('True'); plt.colorbar(); plt.tight_layout()
        plt.savefig(results_dir / '06_pam4_confusion_matrix.png', dpi=150); plt.close()

    # 07: 参考main.py的额外可视化
    # 参数轨迹图
    try:
        # 卷积核范数轨迹（替代原G0_dB轨迹）
        plt.figure(figsize=(7, 3))
        plt.plot(param_history['conv_total_energy'], label='||H||')
        plt.xlabel('Epoch')
        plt.ylabel('L2 Norm')
        plt.title('Conv Kernel Norm trajectory')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(results_dir / 'param_traj_conv_norm.png', dpi=150)
        plt.close()

        # 卷积核总能量轨迹
        plt.figure(figsize=(7, 3))
        plt.plot(param_history['conv_total_energy'], label='Conv Kernel Total Energy', color='red')
        plt.axhline(y=1.0, color='black', linestyle='--', alpha=0.7, label='Unit Energy')
        plt.xlabel('Epoch')
        plt.ylabel('Total Energy')
        plt.title('Convolutional Kernel Total Energy Evolution')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(results_dir / 'param_traj_conv_total_energy.png', dpi=150)
        plt.close()

        # 卷积核幅度轨迹
        if len(param_history['conv_magnitude']) > 0:
            mags = np.array(param_history['conv_magnitude'])
            for i in range(mags.shape[1]):
                plt.figure(figsize=(7, 3))
                plt.plot(mags[:, i], label=f'Conv Kernel[{i}]')
                plt.xlabel('Epoch')
                plt.ylabel('Magnitude')
                plt.title(f'Conv Kernel[{i}] trajectory')
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(results_dir / f'param_traj_conv_kernel_{i}.png', dpi=150)
                plt.close()
            
            # 所有卷积核幅度合并图
            plt.figure(figsize=(8, 4))
            for i in range(mags.shape[1]):
                plt.plot(mags[:, i], label=f'Conv[{i}]')
            plt.xlabel('Epoch')
            plt.ylabel('Magnitude')
            plt.title('Conv Kernel trajectories (all taps)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(results_dir / 'param_traj_conv_kernel_all.png', dpi=150)
            plt.close()

    except Exception as e:
        print(f"[Warn] Failed to create parameter trajectory plots: {e}")

    # 08: 训练/测试输入对齐图（参考main.py）
    try:
        # 重新计算正确的训练和测试索引
        washout_len = p.get('washout_len', 256)
        train_len = p.get('train_len', 1000)
        train_indices = slice(washout_len, washout_len + train_len)
        test_indices = slice(washout_len + train_len, len(debug_data['raw_input']))
        
        # 训练集输入vs目标（使用正确的目标数据）
        num_show = min(50, len(debug_data['projected_inputs'][train_indices]))
        train_inputs_view = debug_data['projected_inputs'][train_indices][:num_show, 0]  # 取第一个虚拟神经元
        
        # 获取训练集对应的目标数据（使用Target_Outputs而不是target_test）
        train_target_start = washout_len
        train_targets_view = Target_Outputs[train_target_start:train_target_start + num_show]
        
        plt.figure(figsize=(10, 4))
        plt.plot(train_inputs_view, label='Projected Input (Neuron 0)', alpha=0.8)
        plt.plot(train_targets_view, label='Train Target', alpha=0.8)
        plt.title('Train: projected input vs target (first {} samples)'.format(num_show))
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(results_dir / 'train_input_target.png', dpi=150)
        plt.close()

        # 测试集输入vs目标
        num_show_test = min(50, len(debug_data['projected_inputs'][test_indices]))
        if num_show_test > 0:
            # 使用投影后的输入信号（频域投影到第一个虚拟神经元）
            test_inputs_view = debug_data['projected_inputs'][test_indices][:num_show_test, 0]  # 取第一个虚拟神经元
            # 获取测试集对应的目标数据
            test_target_start = washout_len + train_len
            test_targets_view = Target_Outputs[test_target_start:test_target_start + num_show_test]
            
            plt.figure(figsize=(10, 4))
            plt.plot(test_inputs_view, label='Projected Input (Neuron 0)', alpha=0.8)
            plt.plot(test_targets_view, label='Test Target', alpha=0.8)
            plt.title('Test: projected input vs target (first {} samples)'.format(num_show_test))
            plt.xlabel('Index')
            plt.ylabel('Value')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(results_dir / 'test_input_target.png', dpi=150)
            plt.close()
    except Exception as e:
        print(f"[Warn] Failed to create input-target alignment plots: {e}")

    # 09: 通用预测对齐图（参考main.py）
    try:
        plt.figure(figsize=(10, 4))
        plt.plot(target_test[:50], label='Target', alpha=0.9)
        plt.plot(predicted_test[:50], label='Prediction', alpha=0.9)
        plt.title('Test: prediction vs target (first 50)')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(results_dir / 'test_pred_vs_target.png', dpi=150)
        plt.close()
    except Exception as e:
        print(f"[Warn] Failed to create generic pred-vs-target plot: {e}")

    print('--- All Visualizations saved to IQ_RCNN/IQ_results ---')


if __name__ == '__main__':
    main()
