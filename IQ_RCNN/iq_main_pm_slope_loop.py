# iq_sweep_slope.py - 扫描不对称性(Delay Slope)对SER的影响 (修复维度错误版)
#
# Windows/Anaconda 常见问题：
# - numpy/scipy (MKL) 与 PyTorch 可能会重复加载 OpenMP 运行时，触发：
#   "OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized."
# 处理策略：
# - 最稳：修复环境（避免同时加载多个 OpenMP runtime）
# - 最快让脚本跑起来：设置 KMP_DUPLICATE_LIB_OK=TRUE（有潜在性能/稳定性风险）
# - 同时限制线程数，降低冲突概率/提升可重复性

import os

# 让程序继续执行（不推荐长期依赖；建议后续按环境层面修复）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# 限制 OpenMP/MKL 线程，避免 CPU 上过度并行导致变慢/不稳定
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import random
import torch.backends.cudnn as cudnn
from pathlib import Path
from typing import Optional, Tuple

from iq_data_utils import generate_pam4_data
# 导入支持 SVD 初始化的模型（waveshaper 分组PD观测版本）
from iq_model_pm_svd_waveshaper import IQ_RCNN 
# 导入初始化工具
from iq_kernel_init import SpectralKernelInitializer

def plot_freq_neuron_evolution_heatmap(
    dbg: dict,
    neuron_indices: np.ndarray,
    save_path: Path,
    title: str = "Frequency-Neuron Power Evolution",
    # 在热力图最左边额外加一列“输入频谱”（第1个符号/或对应 start 的那个周期注入频谱）
    # 期望是 fftshift 坐标系的频谱（长度=N_points complex），与 neuron_indices 对齐
    input_spectrum_over_time: Optional[list] = None,
    input_col_label: str = "input@t0",
    include_washout: bool = True,
    washout_len: int = 0,
    log_power: bool = True,
    eps: float = 1e-12,
    # 颜色/对比度控制：
    # - 若 vmin/vmax 给定则直接使用
    # - 否则按分位数自动裁剪（默认 5%~95%），避免整体太亮/太暗
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    clip_percentiles: Tuple[float, float] = (5.0, 95.0),
):
    """
    画“频率格点(神经元)信号随环路周期演化”的二维热力图：N x L

    - N: neuron_indices 对应的频率格点数量（通常=64）
    - L: 环路迭代的周期数（输入了多少个符号窗口）

    数据来源：model.get_states(..., debug=True) 返回的 dbg['neuron_states_over_time']，
    其中每个元素是该周期的 A_w_convolved（全频谱 complex）。

    我们把每周期在 neuron_indices 上的功率 |A_w|^2 提出来，堆成矩阵并画热力图。
    """
    if not isinstance(dbg, dict):
        return
    if "neuron_states_over_time" not in dbg:
        return

    series = dbg["neuron_states_over_time"]
    if series is None or len(series) == 0:
        return

    ni = np.asarray(neuron_indices, dtype=int)
    # 尽量保证 neuron 轴是“从低频到高频”有序，便于看“流向”
    order = np.argsort(ni)
    ni = ni[order]

    start = 0
    if (not include_washout) and (washout_len is not None) and (washout_len > 0):
        start = int(washout_len)
    start = max(start, 0)
    start = min(start, len(series))

    L = len(series) - start
    if L <= 0:
        return

    N = len(ni)
    M = np.empty((N, L), dtype=np.float32)

    # 逐周期提取 neuron 上功率（避免一次性堆成 [L,N_points] 的超大数组）
    for t in range(L):
        A_w = np.asarray(series[start + t])  # shape [N_points], complex
        M[:, t] = (np.abs(A_w[ni]) ** 2).astype(np.float32)

    if log_power:
        M_show = np.log10(M + float(eps))
        cbar_label = "log10(|A_w|^2)"
    else:
        M_show = M
        cbar_label = "|A_w|^2"

    # ---------------- colorbar scale / contrast ----------------
    if vmin is None or vmax is None:
        lo, hi = float(clip_percentiles[0]), float(clip_percentiles[1])
        lo = max(0.0, min(lo, 100.0))
        hi = max(0.0, min(hi, 100.0))
        if hi <= lo:
            lo, hi = 5.0, 95.0
        vmin_auto = float(np.nanpercentile(M_show, lo))
        vmax_auto = float(np.nanpercentile(M_show, hi))
        vmin_use = vmin_auto if vmin is None else float(vmin)
        vmax_use = vmax_auto if vmax is None else float(vmax)
    else:
        vmin_use = float(vmin)
        vmax_use = float(vmax)

    if not np.isfinite(vmin_use) or not np.isfinite(vmax_use) or (vmax_use <= vmin_use):
        # fallback：不裁剪
        vmin_use, vmax_use = None, None

    # ---------------- prepend input column ----------------
    # 取“与当前 start 对齐的那个周期”的注入频谱，按 neuron_indices 提取功率，拼成最左边一列
    if input_spectrum_over_time is not None and len(input_spectrum_over_time) > 0 and start < len(input_spectrum_over_time):
        A_w_inj = np.asarray(input_spectrum_over_time[start])  # [N_points] complex (fftshift coords)
        inj_pow = (np.abs(A_w_inj[ni]) ** 2).astype(np.float32)  # [N]
        if log_power:
            inj_show = np.log10(inj_pow + float(eps))
        else:
            inj_show = inj_pow
        M_show = np.concatenate([inj_show.reshape(-1, 1), M_show], axis=1)

    plt.figure(figsize=(14, 5), dpi=160)
    im = plt.imshow(M_show, aspect="auto", origin="lower", cmap="magma", vmin=vmin_use, vmax=vmax_use)
    plt.colorbar(im, fraction=0.03, pad=0.02, label=cbar_label)
    if input_spectrum_over_time is not None and len(input_spectrum_over_time) > 0:
        plt.xlabel(f"Column 0 = {input_col_label}, columns 1.. = cycle / symbol index")
        # 让 x=0 显式标注成输入列
        plt.xticks([0], [input_col_label])
    else:
        plt.xlabel("Cycle / Symbol index")
    plt.ylabel("Neuron (frequency grid) index")
    plt.title(title)
    # 标记 washout 结束位置（如果当前图包含 washout）
    if include_washout and (washout_len is not None) and (washout_len > 0):
        x = int(washout_len) - start
        if 0 <= x < L:
            plt.axvline(x=x, color="cyan", linestyle="--", linewidth=1.2, alpha=0.9)
            plt.text(x + 1, 0, "washout_end", color="cyan", fontsize=9, va="bottom")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_kernel_comparison(init_kernel: np.ndarray, final_kernel: np.ndarray, save_path: Path, title: str = "") -> None:
    """画 init vs final 的卷积核对比（幅度/相位/实部/虚部）。"""
    k0 = np.asarray(init_kernel)
    k1 = np.asarray(final_kernel)
    x = np.arange(len(k0)) - (len(k0) // 2)

    plt.figure(figsize=(12, 7), dpi=160)
    plt.suptitle(title or "Kernel Comparison: Init vs Final")

    # Magnitude
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(x, np.abs(k0), "o-", label="Init |h|", alpha=0.85)
    ax1.plot(x, np.abs(k1), "s--", label="Final |h|", alpha=0.85)
    ax1.set_title("Magnitude")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # Phase
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(x, np.angle(k0), "o-", label="Init ∠h", alpha=0.85)
    ax2.plot(x, np.angle(k1), "s--", label="Final ∠h", alpha=0.85)
    ax2.set_title("Phase (rad)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    # Real
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(x, np.real(k0), "o-", label="Init Re(h)", alpha=0.85)
    ax3.plot(x, np.real(k1), "s--", label="Final Re(h)", alpha=0.85)
    ax3.set_title("Real Part")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=9)

    # Imag
    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(x, np.imag(k0), "o-", label="Init Im(h)", alpha=0.85)
    ax4.plot(x, np.imag(k1), "s--", label="Final Im(h)", alpha=0.85)
    ax4.set_title("Imag Part")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(save_path)
    plt.close()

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

def run_single_experiment(base_p, u_all, y_all, u_all_vis, current_slope, device):
    """
    运行单次实验
    """
    # 1. 初始化模型
    model = IQ_RCNN(base_p).to(device)
    
    # === 关键步骤：根据当前 slope 强行重置卷积核 ===
    initializer = SpectralKernelInitializer(
        n_neurons=base_p['N_virtual_neurons'], 
        kernel_size=base_p['conv_kernel_size'],
        device=device
    )
    
    with torch.no_grad():
        new_kernel, _ = initializer.generate(
            target_rho=1, 
            delay_slope=current_slope,
            random_phase_scale=0 
        )
        model.conv_kernel.data = new_kernel.to(torch.complex64)
    # ==========================================

    # 保存“训练前”的卷积核（强制 slope 初始化后）
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results_scan_slope"
    results_dir.mkdir(parents=True, exist_ok=True)
    init_kernel = model.get_conv_kernel().detach().cpu().numpy()
    np.save(results_dir / f"init_kernel_slope_{float(current_slope):.3f}.npy", init_kernel)

    # 准备数据
    # - u_dev: 训练/测试用（已按 decision_delay 做过对齐）
    # - u_vis_dev: 画“环路全程演化图”用（从第 0 个符号开始注入，不做 decision_delay 位移）
    u_dev = u_all.to(device)
    u_vis_dev = u_all_vis.to(device) if u_all_vis is not None else u_dev
    
    washout = base_p['washout_len']
    train_len = base_p['train_len']
    
    # --- 修正点开始 ---
    # 构造训练目标 Y
    # 模型的 get_states 会丢弃前 washout 个点
    # 所以 Y 也必须从 washout 开始取，长度为 train_len
    # 原错误代码: y_all[:washout+train_len] -> 长度 5300
    # 新正确代码: y_all[washout : washout+train_len] -> 长度 5000
    y_train_indices = y_all[washout : washout+train_len].to(device)
    # --- 修正点结束 ---
    
    pam_levels_t = torch.tensor([-3., -1., 1., 3.], device=device, dtype=torch.float32)
    y_train_levels = pam_levels_t[y_train_indices].unsqueeze(1)
    
    pam_levels_np = np.array([-3., -1., 1., 3.], dtype=float)

    # 2. 训练 (Ridge Mode)
    for param in model.parameters(): param.requires_grad = False
    model.conv_kernel.requires_grad = True
    
    optimizer = torch.optim.Adam([{'params': model.conv_kernel, 'lr': base_p['conv_lr']}], weight_decay=1e-4)
    
    # 训练循环
    for epoch in range(base_p['phase2_epochs']):
        model.train()
        optimizer.zero_grad()
        
        # 输入 u 必须包含 washout 部分用于热启动
        u_train = u_dev[:washout+train_len]
        # 输出 states 会自动切除 washout 部分，长度为 train_len
        states_all = model.get_states(u_train, washout)
        
        ones_col = torch.ones(states_all.shape[0], 1, device=device)
        X = torch.cat([states_all, ones_col], dim=1)
        
        # 现在 X (5000, 65) 和 y_train_levels (5000, 1) 维度匹配了
        W_out = ridge_closed_form(X, y_train_levels, base_p['ridge_lambda'])
        preds_train = X @ W_out
        
        loss = torch.mean((preds_train - y_train_levels)**2)
        loss.backward()
        optimizer.step()
        
    # 3. 评估
    model.eval()
    with torch.no_grad():
        # 全量推理
        states_full = model.get_states(u_dev, washout)
        states_train = states_full[:train_len]
        states_test = states_full[train_len:]
        
        # 重算 W_out
        ones_train = torch.ones(states_train.shape[0], 1, device=device)
        X_train = torch.cat([states_train, ones_train], dim=1)
        W_final = ridge_closed_form(X_train, y_train_levels, base_p['ridge_lambda'])
        
        # 测试集预测
        ones_test = torch.ones(states_test.shape[0], 1, device=device)
        X_test = torch.cat([states_test, ones_test], dim=1)
        pred_test = (X_test @ W_final).squeeze(1).cpu().numpy()
        
        # 计算 SER
        # Target 对应 washout+train_len 之后的部分
        target_test = y_all[washout+train_len:].cpu().numpy()
        
        # 长度对齐检查
        min_len = min(len(pred_test), len(target_test))
        pred_test = pred_test[:min_len]
        target_test = target_test[:min_len]
        
        pred_indices = np.argmin(np.abs(pred_test[:, None] - pam_levels_np), axis=1)
        ser = np.mean(pred_indices != target_test)

        # ==========================================================
        # 新增可视化：频率格点信号演化热力图（N x L）
        # - 用 debug=True 再跑一次，拿到每周期的 A_w_convolved（全频谱）
        # - 提取 neuron_indices 上的功率 |A_w|^2 画热力图，观察能量/信号“流向”
        # 注意：这会额外跑一次全量仿真；如果你觉得慢，可以把 data_len/valid_len 先调小做验证。
        # ==========================================================
        try:
            # 你要求：画从“第一个信号注入”到“最后一个信号”的全程环内分布
            # 因此这里用 u_vis_dev，并把 washout_len=0（不丢任何前缀周期）
            _states_dbg, dbg = model.get_states(u_vis_dev, washout_len=0, debug=True)
            save_path = results_dir / f"freq_neuron_evolution_slope_{float(current_slope):.3f}.png"
            input_spectrum_over_time = None
            if isinstance(dbg, dict) and ("input_spectrum_over_time" in dbg):
                input_spectrum_over_time = dbg.get("input_spectrum_over_time", None)
            plot_freq_neuron_evolution_heatmap(
                dbg=dbg,
                neuron_indices=base_p["neuron_indices"],
                save_path=save_path,
                title=f"Neuron Power Evolution (FULL, no decision_delay shift) (N={len(base_p['neuron_indices'])}, L={u_vis_dev.shape[0]}) | slope={float(current_slope):.3f}",
                input_spectrum_over_time=input_spectrum_over_time,
                input_col_label="input@t0",
                # 你要求：washout 也一起画出来
                include_washout=True,
                washout_len=0,
                log_power=True,
                # 让图更“暗”更有对比：默认用 5%~95% 分位裁剪
                clip_percentiles=tuple(base_p.get("heatmap_clip_percentiles", (5.0, 95.0))),
                # 也允许手动指定（例如 base_p['heatmap_vmin']=-6, base_p['heatmap_vmax']=-2 适用于 log10 功率）
                vmin=base_p.get("heatmap_vmin", None),
                vmax=base_p.get("heatmap_vmax", None),
            )
        except Exception as e:
            # 不让可视化影响 SER 输出
            pass

    # 保存“训练后”的卷积核（最后一个 epoch 结束后的 kernel）
    final_kernel = model.get_conv_kernel().detach().cpu().numpy()
    np.save(results_dir / f"final_kernel_slope_{float(current_slope):.3f}.npy", final_kernel)
    plot_kernel_comparison(
        init_kernel,
        final_kernel,
        save_path=results_dir / f"kernel_init_vs_final_slope_{float(current_slope):.3f}.png",
        title=f"Kernel Comparison (slope={float(current_slope):.3f})",
    )
        
    return ser

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. 固定参数配置 ---
    base_p = {
        'task': 'pam4', 
        'train_mode': 'ridge',   
        'phase2_epochs': 50,
        'conv_lr': 5e-3,
        'ridge_lambda': 1e-5,
        'data_len': 2000,
        
        # === 固定变量 ===
        'decision_delay': 2,        
        'conv_kernel_size': 11,     
        'N_virtual_neurons': 16,    
        
        'injection_mode': 'pm_nonlinear',
        'input_scaling': 0.01,
        'window_size': 1,
        'leak_rate': 0.1,

        # ==============================
        # 新增：实验贴近的观测模型（分组功率探测）
        # - 64 个频点分成 4 组，每组 16 个频点（waveshaper 4 路输出）
        # - 每组频点 IFFT 回一个周期时域信号 -> PD 平方律 |E(t)|^2
        # - 每周期等间隔采样 16 点作为该组特征
        # - 最终特征维度 = 4*16 = 64（与原 N_virtual_neurons 对齐）
        # 注意：组内自然产生互拍/串扰，符合你“串在一起进 PD”的实验现实
        # ==============================
        'observation_mode': 'group_pd_time',
        'pd_num_groups': 4,
        'pd_samples_per_group': 16,
        
        'f_mod': 10e9,
        'beta2_loop_total': 1e-25, 
        'loop_loss_dB': 1.0,
        'initial_G0_dB': 0.7,
        'omega_mod': 2 * np.pi * 10e9,
        
        'washout_len': 3,
        'train_len': 500
    }
    
    # 网格参数补全
    base_p['df'] = base_p['f_mod'] / 10
    base_p['N_points'] = 2**10
    base_p['dt'] = 1 / (base_p['df'] * base_p['N_points'])
    base_p['t'] = np.arange(-512, 512) * base_p['dt']
    base_p['omega'] = 2 * np.pi * np.arange(-512, 512) * base_p['df']
    base_p['f_mod_index_step'] = 10
    center_idx = 512
    step = 10
    neuron_indices_np = center_idx + step * np.arange(-32, 32)
    base_p['neuron_indices'] = neuron_indices_np.astype(int)
    base_p['input_mask_matrix'] = np.zeros(1)
    base_p['fixed_phase_mask'] = np.zeros(1)

    # --- 2. 预生成数据 (固定 SNR=20dB) ---
    print("--- Generating Data (SNR=20dB) ---")
    u, y_target_cont = generate_pam4_data(base_p['data_len'], 1, snr_dB=20)
    u = u + 3.0
    
    pam_levels = np.array([-3, -1, 1, 3], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    y_target_indices = np.vectorize(level_to_idx.get)(y_target_cont)
    
    delay = base_p['decision_delay']
    valid_len = base_p['data_len'] - base_p['window_size'] - delay
    
    # 训练/测试用：按 decision_delay 对齐（u 用未来 u[k+delay] 去预测 y[k]）
    u_wins = np.array([u[k+delay : k+delay+1] for k in range(valid_len)])
    y_wins = np.array([y_target_indices[k] for k in range(valid_len)])

    # 可视化用：不做 decision_delay 位移，从第 0 个符号开始注入到最后一个符号
    # 注意：这里只影响“画图”，不会改变训练/测试的监督对齐逻辑。
    valid_len_vis = base_p['data_len'] - base_p['window_size']
    u_wins_vis = np.array([u[k : k+1] for k in range(valid_len_vis)])
    
    u_tensor = torch.from_numpy(u_wins).float()
    u_vis_tensor = torch.from_numpy(u_wins_vis).float()
    y_tensor = torch.from_numpy(y_wins).long()

    # --- 3. 定义扫描范围：Delay Slope ---
    slope_values = np.linspace(1, 0, 1)
    ser_results = []
    
    print(f"Scanning Delay Slope: {slope_values}")
    
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "IQ_results_scan_slope"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    pbar = tqdm(slope_values, desc="Slope Scan")
    
    for slope in pbar:
        try:
            # 运行实验
            ser = run_single_experiment(base_p, u_tensor, y_tensor, u_vis_tensor, slope, device)
        except Exception as e:
            print(f"\nError at slope={slope}: {e}")
            ser = 1.0
            
        ser_results.append(ser)
        pbar.set_postfix({'Slope': f"{slope:.2f}", 'SER': f"{ser:.4f}"})
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    # --- 4. 绘图 ---
    np.save(results_dir / 'slope_x.npy', slope_values)
    np.save(results_dir / 'ser_y.npy', ser_results)
    
    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(slope_values, ser_results, 'o-', linewidth=2, color='purple', markersize=8)
    
    # 标记最优
    min_ser = min(ser_results)
    best_slope = slope_values[np.argmin(ser_results)]
    plt.plot(best_slope, min_ser, 'r*', markersize=20, label=f'Best SER={min_ser:.4f} @ Slope={best_slope:.2f}')
    
    # 理论参考线
    ref_ser = ser_results[0]
    plt.axhline(y=ref_ser, color='gray', linestyle='--', alpha=0.5, label=f'Symmetric (Slope=0): {ref_ser:.4f}')
    
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.xlabel('Linear Phase Slope (Asymmetry/Group Delay)')
    plt.ylabel('Symbol Error Rate (SER)')
    plt.title(f'Impact of Kernel Asymmetry on Memory Performance\n(Delay={delay}, KernelSize={base_p["conv_kernel_size"]}, SNR=20dB)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / 'slope_sweep_result.png')
    
    print(f"Best Slope: {best_slope:.2f}, SER: {min_ser:.5f}")
    print(f"Results saved to {results_dir}")

if __name__ == '__main__':
    main()