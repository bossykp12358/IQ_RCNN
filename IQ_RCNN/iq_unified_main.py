"""
iq_unified_main.py

统一版入口(不修改旧代码):
- 同时支持 injection_mode: center/masked/pm_nonlinear
- 同时支持 ridge/full 两种训练模式
- 整合超参搜索:kernel_size/input_scaling/decision_delay/leak_rate/ridge_lambda/初始化slope 等
- 每个 run 记录:
  - epoch loss 曲线(保存 .npy + 单图)
  - 最终卷积核形状图(参考 iq_main_pm_delay 风格:mag/phase/real/imag)
  - (PAM4)SER + 混淆矩阵(若 sklearn 可用)
- 所有 run 的 loss 曲线叠加到同一张图方便比较

==========================================================
请优先在 main() 里的这几个位置改参数,不要到处改:
1) base_p:单次实验/搜索的“默认参数”
   - 切换模式:injection_mode / boundary_mode / train_mode
   - 物理网格:N_points / N_virtual_neurons / f_mod / f_mod_index_step / beta2_loop_total
   - ISI 对齐:decision_delay / window_size
   - 训练:phase2_epochs / conv_lr / ridge_lambda / leak_rate / input_scaling
   - 初始化:kernel_init.type/target_rho/delay_slope...
   - SNR 扫描:do_snr_sweep / snr_sweep_values
2) search_space:超参搜索空间(支持 dotted key,例如 kernel_init.delay_slope)
3) do_search/search_mode:是否搜索、grid 还是 random

==========================================================
【你能得到什么输出】
==========================================================
每个 session 输出目录:
IQ_RCNN/IQ_results_unified/search_YYYYMMDD_HHMMSS/
- run_0000/ run_0001/...:每个超参组合一个子目录
  - init_kernel_shape.png / final_kernel_shape.png / kernel_init_vs_final.png
  - loss_curve.png / loss_curve.npy
  - params.json / metrics.json
  - pam4_pred_levels.npy / pam4_pred_classes.npy / pam4_true_classes.npy(PAM4)
- loss_curves_all.png:所有 run 的 loss 曲线叠加对比
- results_summary.csv:汇总表(每个 run 一行)
- best.json:最优 run 的指针
- snr_sweep/(可选)用 best 参数扫 SNR 的 SER 曲线
"""

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib import cm as _cm
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (用于 3D 图)

from iq_data_utils import generate_pam4_data, generate_narma10_data, generate_mackey_glass, load_fsdd_data
from iq_unified_model import UnifiedRCNN
from iq_unified_utils import (
    build_physical_grid_and_masks,
    ensure_dir,
    flatten_dict,
    get_nested,
    iter_grid,
    now_run_id,
    pam4_levels_and_mapping,
    quantize_to_pam4_indices,
    prepare_supervised_dataset,
    sample_random,
    save_json,
    set_global_seed,
    set_nested,
    to_numpy,
    try_confusion_matrix,
    write_csv,
)
from rc_metrics import (
    calc_effective_rank,
    calc_memory_capacity,
    second_order_effective_rank_from_impulse_modes,
)
from band_structure import plot_band, summarize_hoppings


def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
    """
    闭式岭回归解(稳定版本):
      W = (X^T X + λI)^(-1) X^T Y

    为什么要“稳定版本”:
    - 在某些超参组合下 X^T X 可能病态/接近奇异
    - 这里采用“逐步放大 λ + 失败回退 pinv”的策略,避免直接崩溃

    你作为用户一般不需要改这里；
    如果你想更快/更稳,可以:
    - 改成 Cholesky 求解(当矩阵正定时更快)
    - 或者增加迭代次数/更强的 λ 放大策略
    """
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


def plot_kernel_shape(kernel_complex: np.ndarray, save_path: Path, title: str = "") -> None:
    """
    卷积核可视化(单个 kernel):
    - 幅度 |h|
    - 相位 ∠h
    - 实部 Re(h)
    - 虚部 Im(h)

    设计目的:
    - 你在搜索时不只是看 SER,还要看“物理参数长什么样”
    - 这张图用于分析 kernel 是否变成“偏置/非对称/长记忆”等形态
    """
    k = kernel_complex
    k_size = len(k)
    idx = np.arange(k_size) - k_size // 2

    plt.figure(figsize=(14, 8))
    if title:
        plt.suptitle(title, fontsize=14)

    plt.subplot(2, 2, 1)
    plt.bar(idx, np.abs(k), color="purple", alpha=0.7)
    plt.plot(idx, np.abs(k), "ro-", alpha=0.5)
    plt.title("Magnitude |h|")
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.bar(idx, np.angle(k), color="orange", alpha=0.7)
    plt.plot(idx, np.angle(k), "ro-", alpha=0.5)
    plt.ylim(-np.pi, np.pi)
    plt.title("Phase (rad)")
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.bar(idx, np.real(k), color="blue", alpha=0.7)
    plt.title("Real Part")
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.bar(idx, np.imag(k), color="green", alpha=0.7)
    plt.title("Imag Part")
    plt.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_kernel_comparison(init_k: np.ndarray, final_k: np.ndarray, save_path: Path) -> None:
    """
    初始化卷积核 vs 训练后卷积核 对比图。
    你可以用它快速判断:训练主要改变了哪些 tap(幅度/相位/实部/虚部)。
    """
    init_k = np.asarray(init_k)
    final_k = np.asarray(final_k)
    K = min(len(init_k), len(final_k))
    init_k = init_k[:K]
    final_k = final_k[:K]
    idx = np.arange(K) - K // 2

    plt.figure(figsize=(14, 8), dpi=150)
    plt.suptitle("Kernel Comparison: Init vs Final", fontsize=14)

    plt.subplot(2, 2, 1)
    plt.plot(idx, np.abs(init_k), "o-", label="Init |h|", alpha=0.85)
    plt.plot(idx, np.abs(final_k), "s--", label="Final |h|", alpha=0.85)
    plt.title("Magnitude")
    plt.grid(True, alpha=0.35)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(idx, np.angle(init_k), "o-", label="Init ∠h", alpha=0.85)
    plt.plot(idx, np.angle(final_k), "s--", label="Final ∠h", alpha=0.85)
    plt.ylim(-np.pi, np.pi)
    plt.title("Phase (rad)")
    plt.grid(True, alpha=0.35)
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(idx, np.real(init_k), "o-", label="Init Re(h)", alpha=0.85)
    plt.plot(idx, np.real(final_k), "s--", label="Final Re(h)", alpha=0.85)
    plt.title("Real Part")
    plt.grid(True, alpha=0.35)
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(idx, np.imag(init_k), "o-", label="Init Im(h)", alpha=0.85)
    plt.plot(idx, np.imag(final_k), "s--", label="Final Im(h)", alpha=0.85)
    plt.title("Imag Part")
    plt.grid(True, alpha=0.35)
    plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_readout_weights(
    W: np.ndarray,
    save_path: Path,
    title: str = "",
    bias: Optional[np.ndarray] = None,
    is_ridge_with_bias_row: bool = False,
) -> None:
    """
    可视化最终 readout 权重：
    - ridge(level regression) 通常 W 形状为 (N+1,1)，最后一行是 bias（由拼接的 1 列产生）
      -> 用 bar plot 展示前 N 个权重，标题/角标标注 bias。
    - full(classification) 通常 weight 形状为 (C,N)，bias 为 (C,)
      -> 用热图展示 weight。
    """
    W = np.asarray(W)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # ridge: (N+1,1) 或 (N,1)
    if W.ndim == 2 and W.shape[1] == 1 and (is_ridge_with_bias_row or (bias is None and W.shape[0] >= 2)):
        w = W[:, 0].astype(np.float64)
        b = None
        if is_ridge_with_bias_row and w.size >= 2:
            b = float(w[-1])
            w = w[:-1]
        plt.figure(figsize=(10.5, 4.2), dpi=150)
        x = np.arange(w.size)
        plt.bar(x, w, width=0.85, color="tab:blue", alpha=0.9)
        plt.grid(True, alpha=0.35)
        plt.xlabel("feature index")
        plt.ylabel("weight")
        ttl = title or "Readout weights (ridge)"
        if b is not None:
            ttl += f" | bias={b:.3g}"
        plt.title(ttl)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        return

    # general: heatmap
    W2 = W.astype(np.float64)
    plt.figure(figsize=(10, 4.8), dpi=150)
    im = plt.imshow(W2, aspect="auto", origin="lower", cmap="coolwarm")
    plt.colorbar(im, fraction=0.035, pad=0.02, label="weight")
    plt.xlabel("feature index")
    plt.ylabel("output dim")
    ttl = title or "Readout weight matrix"
    if bias is not None:
        try:
            b = np.asarray(bias).astype(np.float64).ravel()
            ttl += f" | bias={np.array2string(b, precision=3, separator=',')}"
        except Exception:
            pass
    plt.title(ttl)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pm_input_comb_levels(
    p: Dict[str, Any],
    save_path: Path,
    device: torch.device,
    pam4_levels: Tuple[float, float, float, float] = (-3.0, -1.0, 1.0, 3.0),
) -> None:
    """
    可视化：PAM4 不同电平加载到 PM（pm_nonlinear）后，输入在“频率晶格(neuron_indices)”上的频梳分布。
    - 每种电平一个例子
    - 使用模型的 _inject_input（因此会遵循当前 run 的 input_energy_normalize 设置）
    """
    inj = str(p.get("injection_mode", "center")).lower()
    if inj != "pm_nonlinear":
        return

    bias = float(p.get("input_bias", 0.0))
    window_size = int(p.get("window_size", 1))
    ni = np.asarray(p.get("neuron_indices", []), dtype=int)
    if ni.size == 0:
        return

    # 临时模型：只用它的 pm 注入逻辑（rf_wave / _inject_input）
    p_tmp = dict(p)
    model = UnifiedRCNN(p_tmp).to(device)
    model.eval()

    level_vals = [float(x) for x in pam4_levels]
    combs = []
    for lev in level_vals:
        u_val = lev + bias
        cur = torch.full((window_size,), float(u_val), device=device, dtype=torch.float32)
        with torch.no_grad():
            A_input = model._inject_input(cur, debug_ctx=None)  # time-domain complex
            A_w = torch.fft.fftshift(torch.fft.fft(A_input, norm="ortho"))
        A_w_np = A_w.detach().cpu().numpy()
        power = (np.abs(A_w_np[ni]) ** 2).astype(np.float64)
        combs.append(power)

    M = np.stack(combs, axis=0)  # [4, N_virtual_neurons]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path.with_suffix(".npy"), M.astype(np.float32))

    # 画 2D heatmap（更直观对比四个电平）——线性功率（不取 log）
    plt.figure(figsize=(11, 3.8), dpi=160)
    vmin = float(np.nanpercentile(M, 5.0))
    vmax = float(np.nanpercentile(M, 95.0))
    im = plt.imshow(M, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    plt.colorbar(im, fraction=0.03, pad=0.02, label="|A_w_in|^2 on neuron_indices")
    plt.yticks(range(len(level_vals)), [f"{lv:+g}" for lv in level_vals])
    plt.xlabel("neuron index (0..N_virtual_neurons-1)")
    plt.ylabel("PAM4 level (before bias)")
    en = bool(p.get("input_energy_normalize", False))
    ttl = "PM input comb on lattice (per PAM4 level)"
    ttl += f" | input_bias={bias:g} | energy_norm={'on' if en else 'off'}"
    plt.title(ttl)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    # 再附一张 4 子图（每个电平一个例子）——针状图（不连线，不取 log）
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), dpi=160, sharex=True, sharey=True)
    axes = axes.reshape(-1)
    x = np.arange(M.shape[1], dtype=np.int64)
    for i, lv in enumerate(level_vals):
        ax = axes[i]
        # needle / stem 风格：更像频率梳
        ax.vlines(x, 0.0, M[i], colors="tab:blue", lw=1.1)
        ax.plot(x, M[i], "o", ms=2.2, color="tab:blue", alpha=0.9)
        ax.grid(True, alpha=0.35)
        ax.set_title(f"level={lv:+g} (with bias {lv+bias:+g})")
        ax.set_ylabel("|A_w_in|^2")
    for ax in axes[-2:]:
        ax.set_xlabel("neuron index")
    fig.suptitle("PM input comb (power) on neuron_indices")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(save_path.with_name(save_path.stem + "_per_level.png"))
    plt.close(fig)


def plot_loss_curves_all(all_losses: List[List[float]], labels: List[str], save_path: Path) -> None:
    """
    把所有 run 的 loss 曲线画在同一张图里(对数坐标)。

    为什么需要:
    - 你做的是“搜索”,不仅关心最终 SER,也关心训练是否稳定、是否快速收敛
    - 多条曲线叠加能直观看出哪些超参组合容易发散/收敛慢

    用户建议:
    - 如果 run 数量很多(>50),建议关闭 legend 或只画 top-K
      以免图太拥挤(你可以在这里做二次开发)
    """
    plt.figure(figsize=(10, 6), dpi=150)
    # 保持曲线/legend 的“原始顺序”(即 run 收集时的顺序)：
    # - 更适合你按 search_space 的枚举顺序去观察某几个被扫参数的影响
    for i, losses in enumerate(all_losses):
        if len(losses) == 0:
            continue
        lbl = labels[i] if i < len(labels) else f"run_{i}"
        plt.plot(losses, linewidth=1.5, alpha=0.8, label=lbl)
    plt.yscale("log")
    plt.grid(True, which="both", ls="-", alpha=0.35)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (log)")
    plt.title("All Runs: Loss Curves")
    if len(all_losses) <= 15:
        plt.legend(fontsize=8)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _is_number(x: Any) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def _sort_unique(vals: List[Any]) -> List[Any]:
    """把坐标值去重并排序：数值按数值排；否则按字符串排。"""
    uniq = list(dict.fromkeys(vals))
    if all(_is_number(v) for v in uniq):
        return sorted(uniq, key=lambda z: float(z))
    return sorted(uniq, key=lambda z: str(z))


def plot_metric_vs_hparams(
    session_dir: Path,
    preferred_metric: str,
    varying_keys: List[str],
    all_metrics: List[Dict[str, Any]],
    higher_is_better: bool = False,
) -> None:
    """
    根据“本次真的在扫的参数维度(1/2/3)”画出指标(SER/NMSE)随超参变化的可视化：
    - 1 维：折线图
    - 2 维：灰度/热力图
    - 3 维：3D 散点图

    并标记最优点：
    - 默认：preferred_metric 越小越好（SER/NMSE）
    - higher_is_better=True：越大越好（MC/有效秩等）
    """
    keys = list(varying_keys)
    if len(keys) == 0:
        return

    # 收集每个 run 的 (x1,x2,x3, metric, run_dir)
    pts: List[Dict[str, Any]] = []
    for m in all_metrics:
        if not isinstance(m, dict) or "error" in m:
            continue
        run_dir = m.get("run_dir", None)
        if not run_dir:
            continue
        run_dir_p = Path(str(run_dir))

        # 指标：优先从 metrics.json 读（更权威），否则退回 m
        metric_val = m.get(preferred_metric, None)
        met_path = run_dir_p / "metrics.json"
        if met_path.exists():
            try:
                with open(met_path, "r", encoding="utf-8") as f:
                    met = json.load(f)
                metric_val = met.get(preferred_metric, metric_val)
            except Exception:
                pass
        if metric_val is None:
            continue

        # 参数值：优先从 params.json 读，确保是“实际运行值”
        pvals = {}
        params_path = run_dir_p / "params.json"
        if params_path.exists():
            try:
                with open(params_path, "r", encoding="utf-8") as f:
                    params = json.load(f)
                for k in keys:
                    pvals[k] = get_nested(params, k, default=None)
            except Exception:
                for k in keys:
                    pvals[k] = None
        else:
            for k in keys:
                pvals[k] = None

        row = {"run_dir": str(run_dir_p), "metric": float(metric_val)}
        row.update(pvals)
        pts.append(row)

    if len(pts) == 0:
        return

    # 最优点
    best_row = max(pts, key=lambda r: float(r["metric"])) if higher_is_better else min(pts, key=lambda r: float(r["metric"]))

    # ---------------- 1D ----------------
    if len(keys) == 1:
        kx = keys[0]
        xs = [p.get(kx) for p in pts]
        ys = [float(p["metric"]) for p in pts]

        # 对 x 做排序（若 x 非数值，则按字符串排序并用序号作图）
        order = list(range(len(xs)))
        if all(_is_number(v) for v in xs):
            order.sort(key=lambda i: float(xs[i]))
            x_plot = [float(xs[i]) for i in order]
            x_tick = None
        else:
            # 类别型：用 0..n-1 作图并标注 tick
            x_sorted = _sort_unique(xs)
            x_to_i = {v: i for i, v in enumerate(x_sorted)}
            order.sort(key=lambda i: x_to_i.get(xs[i], 0))
            x_plot = [x_to_i.get(xs[i], 0) for i in order]
            x_tick = (list(range(len(x_sorted))), [str(v) for v in x_sorted])

        y_plot = [ys[i] for i in order]

        plt.figure(figsize=(9, 5), dpi=150)
        plt.plot(x_plot, y_plot, "o-", linewidth=2, alpha=0.85)
        if (not higher_is_better) and preferred_metric.lower() in ("ser", "nmse", "nmse_var"):
            plt.yscale("log")
        plt.grid(True, which="both", alpha=0.35)
        plt.xlabel(kx)
        plt.ylabel(preferred_metric)
        plt.title(f"{preferred_metric} vs {kx}")
        if x_tick is not None:
            plt.xticks(x_tick[0], x_tick[1], rotation=45, ha="right")

        # 标记最优点
        bx = best_row.get(kx)
        by = float(best_row["metric"])
        if x_tick is None:
            bx_plot = float(bx) if _is_number(bx) else x_plot[0]
        else:
            bx_plot = x_to_i.get(bx, 0)
        plt.plot([bx_plot], [by], marker="*", markersize=18, color="red", label="best")
        plt.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(session_dir / f"{preferred_metric}_vs_{kx}.png")
        plt.close()
        return

    # ---------------- 2D ----------------
    if len(keys) == 2:
        kx, ky = keys[0], keys[1]
        xs = _sort_unique([p.get(kx) for p in pts])
        ys = _sort_unique([p.get(ky) for p in pts])
        xi = {v: i for i, v in enumerate(xs)}
        yi = {v: i for i, v in enumerate(ys)}

        M = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
        # 若同一格出现多次，取更优
        for p in pts:
            x = p.get(kx)
            y = p.get(ky)
            if x not in xi or y not in yi:
                continue
            r = yi[y]
            c = xi[x]
            v = float(p["metric"])
            if np.isnan(M[r, c]) or (v > M[r, c] if higher_is_better else v < M[r, c]):
                M[r, c] = v

        plt.figure(figsize=(10, 6), dpi=150)
        # 2D：SER/NMSE 用 gray_r；RC 指标(越大越好)用 viridis 更直观
        im = plt.imshow(M, origin="lower", aspect="auto", cmap=("viridis" if higher_is_better else "gray_r"))
        plt.colorbar(im, fraction=0.046, pad=0.04, label=preferred_metric)
        plt.xlabel(kx)
        plt.ylabel(ky)
        plt.title(f"{preferred_metric} heatmap: {kx} x {ky}")
        plt.xticks(np.arange(len(xs)), [str(v) for v in xs], rotation=45, ha="right")
        plt.yticks(np.arange(len(ys)), [str(v) for v in ys])

        # 标记最优点
        bx, by = best_row.get(kx), best_row.get(ky)
        if bx in xi and by in yi:
            plt.scatter([xi[bx]], [yi[by]], marker="*", s=220, c="red", edgecolors="black", linewidths=0.6)
            plt.text(xi[bx] + 0.15, yi[by] + 0.15, "best", color="red", fontsize=10)

        plt.tight_layout()
        plt.savefig(session_dir / f"{preferred_metric}_heatmap_{kx}_x_{ky}.png")
        plt.close()
        return

    # ---------------- 3D ----------------
    if len(keys) == 3:
        kx, ky, kz = keys[0], keys[1], keys[2]
        xs = [p.get(kx) for p in pts]
        ys = [p.get(ky) for p in pts]
        zs = [p.get(kz) for p in pts]
        ms = [float(p["metric"]) for p in pts]

        # 3D 需要数值坐标；如果有类别型则映射为 index
        def _map_axis(vals: List[Any]) -> Tuple[np.ndarray, Optional[Dict[Any, int]], Optional[List[str]]]:
            if all(_is_number(v) for v in vals):
                return np.asarray([float(v) for v in vals], dtype=np.float64), None, None
            uniq = _sort_unique(vals)
            mp = {v: i for i, v in enumerate(uniq)}
            return np.asarray([mp.get(v, 0) for v in vals], dtype=np.float64), mp, [str(v) for v in uniq]

        X, mx, xticks = _map_axis(xs)
        Y, my, yticks = _map_axis(ys)
        Z, mz, zticks = _map_axis(zs)
        Mv = np.asarray(ms, dtype=np.float64)

        fig = plt.figure(figsize=(10.5, 7), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        # 颜色：metric 越小越“好”则用反色 cmap；越大越好则用正向 cmap
        norm = (Mv - np.nanmin(Mv)) / (np.nanmax(Mv) - np.nanmin(Mv) + 1e-12)
        colors = (_cm.viridis(norm) if higher_is_better else _cm.viridis_r(norm))
        ax.scatter(X, Y, Z, c=colors, s=35, alpha=0.9)
        ax.set_xlabel(kx)
        ax.set_ylabel(ky)
        ax.set_zlabel(kz)
        ax.set_title(f"{preferred_metric} 3D scatter (color=better)")

        # 标记最优点
        bx, by, bz = best_row.get(kx), best_row.get(ky), best_row.get(kz)
        bxv = float(bx) if _is_number(bx) else (mx.get(bx, 0) if mx else 0)
        byv = float(by) if _is_number(by) else (my.get(by, 0) if my else 0)
        bzv = float(bz) if _is_number(bz) else (mz.get(bz, 0) if mz else 0)
        ax.scatter([bxv], [byv], [bzv], marker="*", s=260, c="red", edgecolors="black", linewidths=0.7)
        ax.text(bxv, byv, bzv, " best", color="red")

        # 如果是类别型，给出刻度（只对映射轴设置）
        if xticks is not None:
            ax.set_xticks(list(range(len(xticks))))
            ax.set_xticklabels(xticks, rotation=30, ha="right")
        if yticks is not None:
            ax.set_yticks(list(range(len(yticks))))
            ax.set_yticklabels(yticks, rotation=30, ha="right")
        if zticks is not None:
            ax.set_zticks(list(range(len(zticks))))
            ax.set_zticklabels(zticks)

        # colorbar
        sm = plt.cm.ScalarMappable(cmap=(_cm.viridis if higher_is_better else _cm.viridis_r))
        sm.set_array(Mv)
        cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.08)
        cbar.set_label(preferred_metric)

        plt.tight_layout()
        plt.savefig(session_dir / f"{preferred_metric}_scatter3d_{kx}_{ky}_{kz}.png")
        plt.close()
        return

    # >3 维：目前不画（避免误导）；你要的话可扩展为 pairwise heatmap / PCA
    save_json(
        session_dir / f"{preferred_metric}_plot_skipped.json",
        {"reason": "varying_keys > 3 not supported for direct visualization", "varying_keys": keys},
    )


def _confusion_matrix_fallback_4(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray:
    """
    作用:在没有 sklearn 的情况下计算混淆矩阵。

    为什么需要:
    - `try_confusion_matrix()` 会在缺少 sklearn 时返回 None
    - 但你希望“每一次 run 都保存混淆矩阵”，所以这里提供一个 numpy 版本兜底

    说明:
    - 默认用于 PAM4(4 类)。若你未来扩展到更多类，可传 num_classes。
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, metric_val: float, save_path: Path, class_names: Optional[List[str]] = None, metric_name: str = "SER") -> None:
    """
    作用:把混淆矩阵画成图，并把评估指标(SER或Accuracy)标在图上。
    """
    cm = np.asarray(cm)
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(6.5, 5.5), dpi=150)
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix ({metric_name}={metric_val:.4g})")
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=0)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    # 在格子里标数字
    thresh = cm.max() * 0.5 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            plt.text(j, i, f"{val}", ha="center", va="center", fontsize=9,
                     color="white" if val > thresh else "black")

    # 角标再写一次 (防止标题被裁剪时看不到)
    plt.gcf().text(0.02, 0.02, f"{metric_name}={metric_val:.4g}", fontsize=10)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _plot_impulse_heatmap_from_spectrum(
    dbg: Dict[str, Any],
    neuron_indices: np.ndarray,
    save_path: Path,
    title: str,
    input_spectrum_col: Optional[np.ndarray] = None,
    input_col_label: str = "injection",
    log_power: bool = True,
    clip_percentiles: Tuple[float, float] = (5.0, 95.0),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    eps: float = 1e-12,
) -> None:
    """
    把 debug 的 `spectrum_over_time`（每步 A_w_conv）画成 N(神经元) x L(环路步数) 的热图，
    并可选把 t=0 的“注入频谱”作为最左侧一列。
    """
    spec = dbg.get("spectrum_over_time", None)
    if spec is None or len(spec) == 0:
        return

    ni = np.asarray(neuron_indices, dtype=int)
    ni = ni[np.argsort(ni)]
    L = len(spec)
    add_input = input_spectrum_col is not None

    M = np.empty((len(ni), L + (1 if add_input else 0)), dtype=np.float32)
    col0 = 0
    if add_input:
        A_w0 = np.asarray(input_spectrum_col)
        M[:, 0] = (np.abs(A_w0[ni]) ** 2).astype(np.float32)
        col0 = 1

    for t in range(L):
        A_w = np.asarray(spec[t])
        M[:, col0 + t] = (np.abs(A_w[ni]) ** 2).astype(np.float32)

    if log_power:
        M_show = np.log10(M + float(eps))
        cbar_label = "log10(|A_w|^2)"
    else:
        M_show = M
        cbar_label = "|A_w|^2"

    # 色标：优先用显式 vmin/vmax；否则用百分位（默认更稳健）
    if vmin is None and vmax is None:
        lo, hi = float(clip_percentiles[0]), float(clip_percentiles[1])
        lo = max(0.0, min(lo, 100.0))
        hi = max(0.0, min(hi, 100.0))
        if hi <= lo:
            lo, hi = 5.0, 95.0
        vmin2 = float(np.nanpercentile(M_show, lo))
        vmax2 = float(np.nanpercentile(M_show, hi))
    else:
        # 允许只提供一边：另一边用全局 min/max
        vmin2 = float(np.nanmin(M_show)) if vmin is None else float(vmin)
        vmax2 = float(np.nanmax(M_show)) if vmax is None else float(vmax)

    plt.figure(figsize=(11, 4), dpi=160)
    im = plt.imshow(M_show, aspect="auto", origin="lower", cmap="magma", vmin=vmin2, vmax=vmax2)
    cbar = plt.colorbar(im, fraction=0.03, pad=0.02, label=cbar_label)
    # 关闭 offset（避免 1e-5+... 这种误导性标注）
    cbar.formatter = ScalarFormatter(useOffset=False)
    cbar.update_ticks()
    plt.xlabel(f"t (0={input_col_label}, then loop steps)" if add_input else "t (loop steps)")
    plt.ylabel("Neuron (frequency grid) index")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _plot_task_neuron_power_heatmap(
    neuron_power_over_time: np.ndarray,
    save_path: Path,
    title: str,
    washout_len: int,
    train_len: int,
    input_power_col: Optional[np.ndarray] = None,
    input_col_label: str = "injection",
    log_power: bool = False,
    clip_percentiles: Tuple[float, float] = (0.0, 99.5),
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = None,
    eps: float = 1e-18,
) -> None:
    """
    任务驱动（PAM4 输入序列）下的“频率晶格演化热图”：
    - neuron_power_over_time: shape [T, N]（每一步 neuron 的功率）
    - 画成 [N, T] 热图，并在图上标注 washout/train 分界线
    - 可选在最左侧 prepend 输入频谱列（对齐你之前的“input 放在最左边一列”习惯）
    """
    X = np.asarray(neuron_power_over_time, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        return
    # [N, T]
    M = X.T
    add_input = input_power_col is not None
    if add_input:
        col = np.asarray(input_power_col, dtype=np.float64).reshape(-1)
        if col.shape[0] == M.shape[0]:
            M = np.hstack([col.reshape(-1, 1), M])

    if log_power:
        M_show = np.log10(M + float(eps))
        cbar_label = "log10(power)"
    else:
        M_show = M
        cbar_label = "power"

    if vmin is None and vmax is None:
        lo, hi = float(clip_percentiles[0]), float(clip_percentiles[1])
        lo = max(0.0, min(lo, 100.0))
        hi = max(0.0, min(hi, 100.0))
        if hi <= lo:
            lo, hi = 0.0, 99.5
        vmin2 = float(np.nanpercentile(M_show, lo))
        vmax2 = float(np.nanpercentile(M_show, hi))
    else:
        vmin2 = float(np.nanmin(M_show)) if vmin is None else float(vmin)
        vmax2 = float(np.nanmax(M_show)) if vmax is None else float(vmax)

    plt.figure(figsize=(12.2, 4.2), dpi=160)
    im = plt.imshow(M_show, aspect="auto", origin="lower", cmap="magma", vmin=vmin2, vmax=vmax2)
    cbar = plt.colorbar(im, fraction=0.03, pad=0.02, label=cbar_label)
    cbar.formatter = ScalarFormatter(useOffset=False)
    cbar.update_ticks()

    # x 轴刻度解释：若 prepend 了 input 列，则后续时间索引整体 +1
    x0 = 1 if add_input else 0
    plt.axvline(x=x0 + int(washout_len), color="cyan", lw=1.2, ls="--", alpha=0.9, label="washout_end")
    plt.axvline(x=x0 + int(washout_len + train_len), color="lime", lw=1.2, ls="--", alpha=0.9, label="train_end")

    plt.xlabel(f"t (0={input_col_label}, then symbols)" if add_input else "t (symbols)")
    plt.ylabel("Neuron (frequency grid) index")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _make_windows_1d(u: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    把 1D 输入 u[t] -> u_windows[t, :]（长度为 window_size 的滑窗）。
    - window_size=1 时：直接 (T,1)
    - window_size>1 时：用零填充的过去窗口 [u[t-w+1],...,u[t]]
    """
    u = u.view(-1)
    T = int(u.shape[0])
    w = int(max(window_size, 1))
    if w == 1:
        return u.view(T, 1)
    out = torch.zeros(T, w, device=u.device, dtype=u.dtype)
    for t in range(T):
        s = max(0, t - w + 1)
        seg = u[s : t + 1]
        out[t, -seg.shape[0] :] = seg
    return out


def _post_train_rc_analysis(
    p: Dict[str, Any],
    trained_kernel: np.ndarray,
    run_dir: Path,
    device: torch.device,
    task_u_windows: Optional[torch.Tensor] = None,
    task_washout_len: int = 0,
    task_train_len: int = 0,
) -> Dict[str, Any]:
    """
    训练完成后（kernel 已固定），额外做：
    - 单脉冲注入的频率晶格传播热图（impulse）
    - MC / 一阶有效秩 / 二阶有效秩（基于 impulse modes）
    """
    rc_metrics: Dict[str, Any] = {}
    if not bool(p.get("post_train_rc_analysis", True)):
        return rc_metrics

    # ---------------- impulse response (center single pulse) ----------------
    try:
        p_imp = copy.deepcopy(p)
        p_imp["injection_mode"] = "center"
        p_imp["input_scaling"] = float(p.get("rc_impulse_input_scaling", 1.0))
        # impulse 分析默认不做能量归一化，避免把“输入幅度/能量”这一维度压扁
        p_imp["input_energy_normalize"] = False
        p_imp["debug_save_full_spectrum_over_time"] = True
        p_imp["debug_save_last_spectrum"] = False
        p_imp["debug_save_neuron_complex_over_time"] = False
        p_imp["debug_save_neuron_power_over_time"] = False

        model_imp = UnifiedRCNN(p_imp).to(device)
        with torch.no_grad():
            model_imp.conv_kernel.copy_(torch.from_numpy(np.asarray(trained_kernel)).to(device=device, dtype=torch.complex64))
        model_imp.eval()

        # 你可以在 base_p 里设置 rc_impulse_len 来控制画多长（默认 100 步）
        L_imp = int(p.get("rc_impulse_len", 100))
        u_imp = torch.zeros(L_imp, device=device, dtype=torch.float32)
        if L_imp > 0:
            u_imp[0] = 1.0
        u_win = _make_windows_1d(u_imp, window_size=int(p.get("window_size", 1)))

        with torch.no_grad():
            _states_imp, dbg_imp = model_imp.get_states(u_win, washout_len=0, debug=True)

        # impulse rank1（PD 后功率态的有效秩）：用同一段 impulse 序列直接跑物理状态
        try:
            with torch.no_grad():
                states_imp_pd, _dbg2 = model_imp._run_reservoir_physics(u_win, washout_len=0, debug=False)
            rc_metrics["rank_state_eff_impulse_post_pd"] = float(calc_effective_rank(states_imp_pd))
        except Exception:
            pass

        # t=0 注入频谱列（中心频点单脉冲）
        ni = np.asarray(p.get("neuron_indices", []), dtype=int)
        A_w_in0 = None
        if ni.size > 0:
            A_w_in0 = np.zeros(int(p["N_points"]), dtype=np.complex64)
            center_neuron = int(len(ni) // 2)
            amp0 = float(p_imp.get("input_scaling", 1.0)) * 1.0
            A_w_in0[int(ni[center_neuron])] = np.complex64(amp0 + 0j)

        _plot_impulse_heatmap_from_spectrum(
            dbg=dbg_imp if isinstance(dbg_imp, dict) else {},
            neuron_indices=np.asarray(p["neuron_indices"], dtype=int),
            save_path=run_dir / "impulse_neuron_power_heatmap.png",
            title=f"Impulse Lattice Flow | K={p.get('conv_kernel_size')} | N={p.get('N_virtual_neurons')}",
            input_spectrum_col=A_w_in0,
            input_col_label="injection",
            # 默认用线性功率显示，更容易看出“单向传输”的主轨迹
            log_power=True,
            clip_percentiles=tuple(p.get("rc_impulse_clip_percentiles", (0.0, 100))),
            vmin=-8,
        )

        # rank2: 基于 impulse 的模态 v_tau（取 neuron_indices 上的复场）
        v_list: List[torch.Tensor] = []
        spec_list = (dbg_imp or {}).get("spectrum_over_time", None) if isinstance(dbg_imp, dict) else None
        if spec_list is not None and len(spec_list) > 0:
            idx = np.asarray(p["neuron_indices"], dtype=int)
            for A_w in spec_list:
                v = np.asarray(A_w)[idx]
                vt = torch.from_numpy(v.astype(np.complex64))
                den = torch.linalg.norm(vt) + 1e-12
                v_list.append(vt / den)
        rc_metrics["rank2_eff"] = float(second_order_effective_rank_from_impulse_modes(v_list)) if len(v_list) > 0 else None
    except Exception as e:
        save_json(run_dir / "rc_impulse_error.json", {"error": str(e)})

    # ---------------- continuous single-frequency drive (CW) ----------------
    # 每个时刻都注入中心频点（对比 impulse：持续激励下的场演化/扩散）
    try:
        p_cw = copy.deepcopy(p)
        p_cw["injection_mode"] = "center"
        p_cw["input_scaling"] = float(p.get("rc_cw_input_scaling", 1.0))
        p_cw["input_energy_normalize"] = False
        p_cw["debug_save_full_spectrum_over_time"] = True
        p_cw["debug_save_last_spectrum"] = False
        p_cw["debug_save_neuron_complex_over_time"] = False
        p_cw["debug_save_neuron_power_over_time"] = False

        model_cw = UnifiedRCNN(p_cw).to(device)
        with torch.no_grad():
            model_cw.conv_kernel.copy_(torch.from_numpy(np.asarray(trained_kernel)).to(device=device, dtype=torch.complex64))
        model_cw.eval()

        # 你可以在 base_p 里设置 rc_cw_len 来控制画多长（默认 100 步）
        L_cw = int(p.get("rc_cw_len", 100))
        u_cw = torch.ones(L_cw, device=device, dtype=torch.float32)
        u_cw_win = _make_windows_1d(u_cw, window_size=int(p.get("window_size", 1)))

        with torch.no_grad():
            _states_cw, dbg_cw = model_cw.get_states(u_cw_win, washout_len=0, debug=True)

        # t=0 注入频谱列（中心频点单频连续注入）
        ni2 = np.asarray(p.get("neuron_indices", []), dtype=int)
        A_w_cw0 = None
        if ni2.size > 0:
            A_w_cw0 = np.zeros(int(p["N_points"]), dtype=np.complex64)
            center_neuron2 = int(len(ni2) // 2)
            amp_cw = float(p_cw.get("input_scaling", 1.0)) * 1.0
            A_w_cw0[int(ni2[center_neuron2])] = np.complex64(amp_cw + 0j)

        _plot_impulse_heatmap_from_spectrum(
            dbg=dbg_cw if isinstance(dbg_cw, dict) else {},
            neuron_indices=np.asarray(p["neuron_indices"], dtype=int),
            save_path=run_dir / "cw_neuron_power_heatmap.png",
            title=f"CW Lattice Flow (center injection each step) | K={p.get('conv_kernel_size')} | N={p.get('N_virtual_neurons')}",
            input_spectrum_col=A_w_cw0,
            input_col_label="injection",
            log_power=True,
            clip_percentiles=tuple(p.get("rc_cw_clip_percentiles", p.get("rc_impulse_clip_percentiles", (0.0, 100)))),
            vmin=-8,
        )
    except Exception as e:
        save_json(run_dir / "rc_cw_error.json", {"error": str(e)})

    # ---------------- MC + rank_state_eff (random drive) ----------------
    try:
        if bool(p.get("rc_mc_enable", True)):
            washout_len = int(p.get("rc_mc_washout_len", max(int(p.get("washout_len", 200)), 50)))
            train_len = int(p.get("rc_mc_train_len", 2000))
            test_len = int(p.get("rc_mc_test_len", 2000))
            max_delay = int(p.get("rc_mc_max_delay", 10))
            ridge_lambda = float(p.get("rc_mc_ridge_lambda", 1e-4))
            washout_len = max(washout_len, max_delay)

            T_total = washout_len + train_len + test_len
            # 重要：这里默认用 center 注入（与 iq_RC_main 对齐），并关闭能量归一化，
            # 否则在 pm_nonlinear + 小 input_scaling + 能量归一下，PD 后功率态往往几乎不随输入变化，
            # 会导致 rank_state_eff “虚小”(接近 1)且与 SER 相关性很弱。
            u = (2.0 * torch.rand(T_total, device=device, dtype=torch.float32) - 1.0).float()
            u_win = _make_windows_1d(u, window_size=int(p.get("window_size", 1)))

            p_met = copy.deepcopy(p)
            p_met["injection_mode"] = str(p.get("rc_mc_injection_mode", "center")).lower()
            p_met["input_scaling"] = float(p.get("rc_mc_input_scaling", 1.0))
            p_met["input_energy_normalize"] = bool(p.get("rc_mc_input_energy_normalize", False))
            p_met["debug_save_neuron_complex_over_time"] = True
            p_met["debug_save_neuron_power_over_time"] = True
            p_met["debug_save_full_spectrum_over_time"] = False
            p_met["debug_save_last_spectrum"] = False

            model_met = UnifiedRCNN(p_met).to(device)
            with torch.no_grad():
                model_met.conv_kernel.copy_(torch.from_numpy(np.asarray(trained_kernel)).to(device=device, dtype=torch.complex64))
            model_met.eval()

            with torch.no_grad():
                _states_n, dbg_met = model_met.get_states(u_win, washout_len=washout_len, debug=True)

            power_list = (dbg_met or {}).get("neuron_power_over_time", None) if isinstance(dbg_met, dict) else None
            if power_list is None or len(power_list) == 0:
                raise RuntimeError("debug neuron_power_over_time missing; set debug_save_neuron_power_over_time=True")

            states_power = torch.from_numpy(np.asarray(power_list, dtype=np.float32))  # [T_total-washout, N]
            rc_metrics["rank_state_eff"] = float(calc_effective_rank(states_power[: min(train_len, int(states_power.shape[0]))]))

            use_train = min(train_len, int(states_power.shape[0]))
            use_test = min(test_len, max(0, int(states_power.shape[0]) - use_train))
            if use_test <= 0:
                raise RuntimeError("Not enough states for MC test segment; reduce rc_mc_train_len/test_len or increase rc_mc_*.")

            mc_total, mc_profile = calc_memory_capacity(
                states=states_power,
                raw_u=u.detach().cpu(),
                washout_len=washout_len,
                train_len=use_train,
                test_len=use_test,
                max_delay=max_delay,
                ridge_lambda=ridge_lambda,
            )
            rc_metrics["mc_total"] = float(mc_total)
            np.save(run_dir / "mc_profile.npy", np.asarray(mc_profile, dtype=np.float32))

            # pre-PD(IQ) 口径：把复场 [Re,Im] 拼成 2N 维实向量，再算 MC（与 iq_RC_main.py 一致）
            try:
                c_list = (dbg_met or {}).get("neuron_complex_over_time", None) if isinstance(dbg_met, dict) else None
                if c_list is not None and len(c_list) >= (use_train + use_test):
                    C = torch.from_numpy(np.asarray(c_list[: use_train + use_test], dtype=np.complex64))  # [T, N] complex
                    X_pre = torch.cat([C.real, C.imag], dim=1).to(torch.float32)  # [T, 2N]
                    rc_metrics["rank_state_eff_pre_pd_iq"] = float(calc_effective_rank(X_pre[:use_train]))
                    mc_pre, mc_prof_pre = calc_memory_capacity(
                        states=X_pre,
                        raw_u=u.detach().cpu(),
                        washout_len=washout_len,
                        train_len=use_train,
                        test_len=use_test,
                        max_delay=max_delay,
                        ridge_lambda=ridge_lambda,
                    )
                    rc_metrics["mc_total_pre_pd_iq"] = float(mc_pre)
                    np.save(run_dir / "mc_profile_pre_pd_iq.npy", np.asarray(mc_prof_pre, dtype=np.float32))
            except Exception as e:
                save_json(run_dir / "rc_mc_pre_pd_error.json", {"error": str(e)})
    except Exception as e:
        save_json(run_dir / "rc_mc_error.json", {"error": str(e)})

    # ---------------- rank1 on task drive (PAM4 windows) ----------------
    # 这条指标更“贴近 SER”：因为它使用与你训练/评估 SER 完全同分布的输入序列与同观测方式(PD 后功率态)。
    try:
        if task_u_windows is not None and int(task_train_len) > 0:
            p_task = copy.deepcopy(p)
            p_task["debug_save_neuron_complex_over_time"] = False
            p_task["debug_save_neuron_power_over_time"] = False
            p_task["debug_save_full_spectrum_over_time"] = False
            p_task["debug_save_last_spectrum"] = False
            model_task = UnifiedRCNN(p_task).to(device)
            with torch.no_grad():
                model_task.conv_kernel.copy_(torch.from_numpy(np.asarray(trained_kernel)).to(device=device, dtype=torch.complex64))
            model_task.eval()
            with torch.no_grad():
                states_task_pd, _dbg = model_task._run_reservoir_physics(task_u_windows, washout_len=int(task_washout_len), debug=False)
            rc_metrics["rank_state_eff_task_post_pd"] = float(calc_effective_rank(states_task_pd[: int(task_train_len)]))
    except Exception as e:
        save_json(run_dir / "rc_rank_task_error.json", {"error": str(e)})

    save_json(run_dir / "rc_metrics.json", rc_metrics)
    return rc_metrics


def plot_loop_energy_curve(loop_energy: Union[List[float], np.ndarray], save_path: Path, title: str = "") -> None:
    """
    作用:可视化“环路总体能量”随时间步的变化。

    背景/你关心的物理含义:
    - 在 UnifiedRCNN 的物理迭代里，我们在每个时间步 k 都有一个频域场 A_w_conv
    - 这里的 loop_energy[k] = sum(|A_w_conv|^2)，可以理解为“环路内信号能量/功率”指标
    - 你可以用它判断系统是否存在能量爆炸、是否进入稳态、不同超参下能量如何变化

    输出:
    - 保存为 PNG，同时上层会把原始序列保存为 .npy
    """
    e = np.asarray(loop_energy, dtype=np.float64).ravel()
    if e.size == 0:
        return

    # 为了可读性，允许对数坐标；同时对非正值做轻微修正，避免 log 报错
    e_plot = np.clip(e, a_min=1e-12, a_max=None)

    plt.figure(figsize=(10, 4), dpi=150)
    plt.plot(e_plot, linewidth=1.5)
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel("Time step k")
    plt.ylabel("Loop Energy (log)")
    plt.title(title or "Loop Energy over Time (Last Epoch Debug)")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_last_neuron_spectrum(
    last_A_w_conv: np.ndarray,
    neuron_indices: np.ndarray,
    save_path: Path,
    title: str = "",
) -> None:
    """
    作用：把“最后一个时间步”的环路频域场 A_w_conv 在虚拟神经元频点上的分布画出来。

    你关心的物理含义：
    - neuron_indices 对应你选取的频率格点（虚拟神经元）
    - 这里画的是功率 |A_w_conv[neuron_indices]|^2，能直观看出“能量集中在哪些神经元/频率上”

    输出：
    - save_path: PNG
    - 上层调用会同时保存 .npy（last_A_w_conv / last_neuron_power）
    """
    A = np.asarray(last_A_w_conv)
    idx = np.asarray(neuron_indices).astype(int)
    idx = idx[(idx >= 0) & (idx < A.shape[0])]
    if idx.size == 0:
        return
    power = np.abs(A[idx]) ** 2

    plt.figure(figsize=(10, 4), dpi=150)
    plt.plot(np.arange(len(idx)), power, "o-", linewidth=1.8, alpha=0.85)
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel("Neuron index (0..N_virtual_neurons-1)")
    plt.ylabel("Power |A_w_conv|^2 (log)")
    plt.title(title or "Last Neuron Power Distribution")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def run_one_experiment(p_in: Dict[str, Any], run_dir: Path, device: torch.device) -> Dict[str, Any]:
    """
    单次运行:训练 + 评估 + 保存。
    返回 metrics dict(会被主搜索聚合)。

    输入:
    - p_in:本次 run 的参数(base_p + overrides 合并结果)
    - run_dir:输出目录(每个超参组合一个目录)
    - device:cpu/cuda

    输出(写入 run_dir):
    - init_kernel_shape.png / final_kernel_shape.png / kernel_init_vs_final.png
    - loss_curve.png / loss_curve.npy
    - params.json / metrics.json
    - PAM4: pred_levels/pred_classes/true_classes/confusion_matrix(可选)

    设计理由:
    - “一次 run = 一套可复现产物”,避免你后续回头找不到当时参数/结果
    """
    p = build_physical_grid_and_masks(p_in)
    task = str(p.get("task", "pam4")).lower()

    # ==========================================================
    # 1) 数据生成 + 对齐(关键:decision_delay 会改变 Input/Target 对应关系)
    # ==========================================================
    if task == "fsdd":
        # 加载数据, X_np 形状为 [N_samples, seq_len]
        X_np, y_np = load_fsdd_data(p.get("fsdd_data_dir", "recordings"), num_coeffs=int(p.get("fsdd_num_coeffs", 18)))
        num_total = X_np.shape[0]
        
        # 从配置字典中读取比例，如果没写默认就是 0.8
        ratio = float(p.get("fsdd_train_ratio", 0.8)) 
        train_len = int(num_total * ratio)
        test_len = num_total - train_len
        
        train_indices = slice(0, train_len)
        test_indices = slice(train_len, num_total)
        
        # FSDD 是回合制独立样本，无需 washout，为了兼容后续计算，我们设为 0
        washout_len = 0
        
        y_tensor = torch.from_numpy(y_np).long()
        X_tensor = torch.from_numpy(X_np).float()
    elif task == "pam4":
        u, y_target_cont = generate_pam4_data(num_symbols=int(p["data_len"]), samples_per_symbol=1, snr_dB=float(p.get("snr_dB", 20)))
        # PAM4 偏置(强度探测/PM映射均适用)
        u = u + float(p.get("input_bias", 3.0))

        pam_levels, level_to_idx = pam4_levels_and_mapping()
        y_idx = np.vectorize(level_to_idx.get)(y_target_cont).astype(np.int64)
        # 统一对齐逻辑:
        # - decision_delay=d 时:输入用 u[k+d],目标用 y[k]
        #   直观解释:让系统“看见未来一小段”,从而利用物理记忆补偿 ISI(与你旧的 pm_delay 脚本一致)
        X_np, y_np = prepare_supervised_dataset(p, raw_u=u, raw_target_idx=y_idx)
        y_tensor = torch.from_numpy(y_np).long()
    
    elif task == "mackey_glass":
        # =========================================================
        # Mackey-Glass 自动化分支
        # =========================================================
        
        # 1. 唯一的控制旋钮：decision_delay
        #    如果你想预测未来 1 步，就设 decision_delay = 1
        #    如果你想预测未来 10 步，就设 decision_delay = 10
        steps = int(p.get("decision_delay", 1))
        if steps < 1: steps = 1  # 保护机制
        
        # 2. 自动计算需要生成的总长度
        #    因为预测未来会导致最后 steps 个点无法对其，需要多生成一点
        needed_len = int(p["data_len"]) + steps
        
        # 3. 生成全量数据
        raw_seq = generate_mackey_glass(data_len=needed_len, tau=17, seed=int(p.get("data_seed", 42)))
        
        # 4. 【核心自动化】根据 steps 自动切片
        #    MG任务逻辑: Input(t) -> Target(t + steps)
        #    Input:  取从 0 到 -(steps)
        #    Target: 取从 steps 到 最后
        u = raw_seq[:-steps]
        y_float = raw_seq[steps:]
        
        # 5. 归一化处理
        #u = u + float(p.get("input_bias", 0.0))
        
        # 6. 【参数消费】
        #    我们已经手动把“未来”的数据挪到了 Target 数组里。
        #    所以对于底层函数，它只需要一一对应(delay=0)即可。
        #    通过 deepcopy 屏蔽掉 decision_delay 参数，防止底层函数二次偏移。
        p_aligned = copy.deepcopy(p)
        p_aligned["decision_delay"] = 0
        
        X_np, y_np = prepare_supervised_dataset(p_aligned, raw_u=u, raw_target_idx=np.zeros_like(u), raw_target_float=y_float)
        y_tensor = torch.from_numpy(y_np).float()
    
    else:
        u, y_float = generate_narma10_data(data_len=int(p["data_len"]), seed=int(p.get("data_seed", 42)))
        X_np, y_np = prepare_supervised_dataset(p, raw_u=u, raw_target_idx=np.zeros_like(u), raw_target_float=y_float)
        y_tensor = torch.from_numpy(y_np).float()

    X_tensor = torch.from_numpy(X_np).float()

    # ==========================================================
    # 动态划分数据集与长度设定
    # ==========================================================
    num_total = X_tensor.shape[0]
    
    if task == "fsdd":
        # FSDD 是独立回合任务，不需要冲刷，按 80% 划分训练集
        washout_len = 0
        train_len = int(num_total * 0.8)
        train_indices = slice(0, train_len)
        test_indices = slice(train_len, num_total)
    else:
        # PAM4 和 NARMA10 连续序列的旧逻辑
        washout_len = int(p.get("washout_len", 250))
        train_len = int(p.get("train_len", 5000))
        required = washout_len + train_len + 1
        if num_total <= required:
            raise ValueError(f"Data shortage: total={num_total}, required>{required}. Increase data_len or reduce washout/train_len.")
        train_indices = slice(washout_len, washout_len + train_len)
        test_indices = slice(washout_len + train_len, num_total)

    # ==========================================================
    # 2) 模型构建(UnifiedRCNN 内部会按 injection_mode/boundary/kernel_init 走不同分支)
    #    新增需求:保存“初始化卷积核形状”(模型刚创建时的 kernel)
    # ==========================================================
    model = UnifiedRCNN(p).to(device)
    init_kernel = to_numpy(model.get_conv_kernel())
    np.save(run_dir / "init_kernel_complex.npy", init_kernel)
    plot_kernel_shape(init_kernel, run_dir / "init_kernel_shape.png", title="Init Kernel Shape")
    # PM 输入频梳：展示 PAM4 四个电平加载到 PM 深度后的输入频谱（在 neuron_indices 上）
    try:
        plot_pm_input_comb_levels(
            p=p,
            save_path=run_dir / "pm_input_comb_levels.png",
            device=device,
        )
    except Exception:
        pass
    # 能带/跳跃项（初始化核）
    try:
        # 同时输出两种口径：
        # - logU：更物理的离散时间/Floquet 准能带（适用于“非接近单位矩阵”的 shift/单向耦合）
        # - linear：仅做小扰动近似的线性哈密顿量（用于对照）
        plot_band(init_kernel, save_path=run_dir / "band_init_logU.png", title="Band (init kernel)", method="logU")
        plot_band(init_kernel, save_path=run_dir / "band_init_linear.png", title="Band (init kernel)", method="linear", hamiltonian_factor=-1j)
        summarize_hoppings(init_kernel, save_path=run_dir / "hoppings_init.json")
    except Exception:
        pass

    # ==========================================================
    # 3) 训练
    # - ridge:只训练 conv_kernel；读出层用闭式岭回归 W_out(PAM4 在 ridge 下按“电平回归”训练)
    # - full:读出层 + 物理核一起 BP(分两阶段:先训 readout,再全参)
    # ==========================================================
    train_mode = str(p.get("train_mode", "ridge")).lower()
    ridge_lambda = float(p.get("ridge_lambda", 1e-5))
    conv_lr = float(p.get("conv_lr", 5e-3))
    lr_readout = float(p.get("learning_rate", 1e-3))
    phase2_epochs = int(p.get("phase2_epochs", 100))
    phase1_epochs = int(p.get("phase1_epochs", 50))

    X_dev = X_tensor.to(device, non_blocking=True)
    y_train_dev = y_tensor[train_indices].to(device, non_blocking=True)

    # ==========================================================
    # 训练加速(重要)：
    # 你会发现每个 epoch 都要跑一次物理环路 `_run_reservoir_physics`，这是最耗时的部分。
    # 但训练阶段(无论 ridge 还是 full)，我们每个 epoch 只用到：
    # - washout_len 之后的前 train_len 个状态(或对应的 pred_train)
    #
    # 因此没必要把整段 data_len 都模拟一遍(那会把每个 epoch 的耗时白白放大)。
    #
    # 做法：
    # - 训练时只模拟长度 sim_train_total = washout_len + train_len
    # - 评估/画图(SER/混淆矩阵/最终能量曲线)仍然用全量 X_dev，保证指标不变
    #
    # 你也可以在 base_p 里手动覆盖：
    #   p['train_sim_total'] = washout_len + train_len + extra
    # 用于你想让训练阶段看到更多“未来样本”的情况(一般不需要)。
    # ==========================================================
    sim_train_total = int(p.get("train_sim_total", washout_len + train_len))
    sim_train_total = max(sim_train_total, washout_len + train_len)
    sim_train_total = min(sim_train_total, int(X_dev.shape[0]))
    X_dev_train = X_dev[:sim_train_total]

    epoch_losses: List[float] = []

    if task == "pam4":
        criterion = nn.CrossEntropyLoss()
        pam_levels_t = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=device, dtype=torch.float32)
    else:
        criterion = nn.MSELoss()

    if train_mode == "ridge":
        # freeze all except conv_kernel
        for param in model.parameters():
            param.requires_grad = False
        model.conv_kernel.requires_grad = True

        optimizer = torch.optim.Adam([{"params": model.conv_kernel, "lr": conv_lr}], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(20, phase2_epochs // 3), gamma=0.5)

        # ridge 特征是否标准化:
        # - True:更接近“线性回归/岭回归”的常见做法,数值稳定性好
        # - False:保留绝对能量尺度(某些物理设置下可能更好)
        standardize_states = bool(p.get("ridge_standardize_states", True))

        for epoch in range(phase2_epochs):
            model.train()
            optimizer.zero_grad()

            # 训练阶段只跑必要长度，显著提速
            if task == "fsdd":
                # 神操作：直接传入全量张量 [train_len, 18, 1]，让 GPU 瞬间算完所有样本！
                X_batch = X_dev_train.unsqueeze(-1) # 增加 Window=1 维度
                
                # states_train 出来的形状直接是 [train_len, 18, N_neurons]
                states_train = model.get_states(X_batch, washout_len=0) 
                
                # 将特征在时空维度上完全展平: [train_len, 18 * N_neurons]
                states_train = states_train.reshape(train_len, -1)
            else:
                # 原始连续任务逻辑
                states_all = model.get_states(X_dev_train, washout_len)
                states_train = states_all[:train_len, :]

            if standardize_states:
                mu = states_train.mean(dim=0, keepdim=True)
                sigma = states_train.std(dim=0, keepdim=True) + 1e-6
                Xs = (states_train - mu) / sigma
            else:
                Xs = states_train

            ones = torch.ones(Xs.shape[0], 1, device=device, dtype=Xs.dtype)
            X_ridge = torch.cat([Xs, ones], dim=1)

            if task == "fsdd":
                import torch.nn.functional as F
                # 转换为 10 分类的 One-Hot [train_len, 10]
                Y = F.one_hot(y_train_dev, num_classes=10).float() 
                
                # 岭回归，W_out 形状将是 [144+1, 10]
                # 我们必须把 X_ridge.detach()，只把它当做常数矩阵去求 W_out！
                with torch.no_grad():
                    W_out = ridge_closed_form(X_ridge.detach(), Y, ridge_lambda)
                
                # 2. 现在 W_out 是一个不带梯度的固定权重矩阵了！
                #我们用带梯度的、来自光学模型的 X_ridge 去乘以它，得到预测。
                pred_scores = X_ridge @ W_out

                # 3. 计算 Loss。此时的梯度链极其清爽：
                #Loss -> pred_scores -> X_ridge -> BN -> 光学演化 -> 卷积核
                loss = torch.mean((pred_scores - Y) ** 2)
            
            elif task == "pam4":
                # 重要约定:ridge 模式下把 PAM4 作为“电平回归”问题
                # - 训练:预测连续电平值 [-3,-1,1,3]
                # - 评估:把连续输出量化到最近电平 -> 类别索引 -> 计算 SER
                y_levels = pam_levels_t[y_train_dev]  # (train_len,)
                Y = y_levels.unsqueeze(1)             # (train_len,1)
                W_out = ridge_closed_form(X_ridge, Y, ridge_lambda)
                pred = (X_ridge @ W_out).squeeze(1)
                loss = torch.mean((pred - y_levels) ** 2)
            else:
                Y = y_train_dev.unsqueeze(1)
                W_out = ridge_closed_form(X_ridge, Y, ridge_lambda)
                pred = (X_ridge @ W_out).squeeze(1)
                loss = torch.mean((pred - y_train_dev) ** 2)

            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))

    elif train_mode == "full":
        # Phase1: readout only
        for param in model.parameters():
            param.requires_grad = False
        for param in model.readout.parameters():
            param.requires_grad = True

        opt1 = torch.optim.Adam([{"params": model.readout.parameters(), "lr": lr_readout}], weight_decay=1e-4)
        for epoch in range(phase1_epochs):
            model.train()
            opt1.zero_grad()
            # 训练阶段只跑必要长度，显著提速
            pred_all = model(X_dev_train, washout_len)
            pred_train = pred_all[:train_len]
            if task == "pam4":
                loss = criterion(pred_train, y_train_dev)
            else:
                loss = criterion(pred_train, y_train_dev)
            loss.backward()
            opt1.step()
            epoch_losses.append(float(loss.item()))

        # Phase2: all params
        for param in model.parameters():
            param.requires_grad = True
        opt2 = torch.optim.Adam(
            [
                {"params": [model.conv_kernel], "lr": conv_lr},
                {"params": model.readout.parameters(), "lr": lr_readout},
                {"params": model.norm_layer.parameters(), "lr": lr_readout},
            ],
            weight_decay=1e-4,
        )
        for epoch in range(phase2_epochs):
            model.train()
            opt2.zero_grad()
            # 训练阶段只跑必要长度，显著提速
            pred_all = model(X_dev_train, washout_len)
            pred_train = pred_all[:train_len]
            if task == "pam4":
                loss = criterion(pred_train, y_train_dev)
            else:
                loss = criterion(pred_train, y_train_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt2.step()
            epoch_losses.append(float(loss.item()))
    else:
        raise ValueError(f"Unknown train_mode: {train_mode}")

    # save loss
    np.save(run_dir / "loss_curve.npy", np.asarray(epoch_losses, dtype=np.float64))
    plt.figure(figsize=(8, 4), dpi=150)
    plt.plot(epoch_losses, linewidth=2)
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (log)")
    plt.title("Loss Curve")
    plt.tight_layout()
    plt.savefig(run_dir / "loss_curve.png")
    plt.close()

    # ==========================================================
    # 3.5) 额外可视化：最后一个 epoch 对应的“环路总体能量曲线”
    # - 这里用 debug=True 重新跑一次物理前向，拿到 loop_energy_over_time
    # - 这等价于“训练结束时(最后 epoch 后)系统在整段序列上的能量演化”
    # ==========================================================
    try:
        model.eval()
        with torch.no_grad():
            # debug=True：拿到能量曲线 +（可选）最后一帧频谱，用于你观察环路内部信号分布
            _states_dbg, dbg = model.get_states(X_dev, washout_len, debug=True)
        if isinstance(dbg, dict) and "loop_energy_over_time" in dbg:
            loop_energy = dbg["loop_energy_over_time"]
            np.save(run_dir / "loop_energy_over_time.npy", np.asarray(loop_energy, dtype=np.float64))
            plot_loop_energy_curve(
                loop_energy,
                save_path=run_dir / "loop_energy_over_time.png",
                title=f"Loop Energy over Time (mode={p.get('injection_mode')}, init={p.get('kernel_init', {}).get('type', 'unknown')})",
            )

        # ==========================================================
        # 3.6) 新增可视化：最后一圈（最后一个时间步）的“神经元频点信号分布”
        # - 保存 last_A_w_conv（全频谱 complex）
        # - 保存/绘制 neuron_indices 上的功率分布（你要观察的“环路内部信号分布情况”）
        # ==========================================================
        if isinstance(dbg, dict) and dbg.get("last_A_w_conv", None) is not None:
            last_A_w_conv = np.asarray(dbg["last_A_w_conv"])
            np.save(run_dir / "last_A_w_conv_complex.npy", last_A_w_conv)

            neuron_idx = np.asarray(p.get("neuron_indices", []), dtype=int)
            if neuron_idx.size > 0:
                last_neuron_power = np.abs(last_A_w_conv[neuron_idx]) ** 2
                np.save(run_dir / "last_neuron_power.npy", last_neuron_power.astype(np.float64))
                plot_last_neuron_spectrum(
                    last_A_w_conv,
                    neuron_indices=neuron_idx,
                    save_path=run_dir / "last_neuron_power.png",
                    title=f"Last Neuron Power (mode={p.get('injection_mode')}, init={p.get('kernel_init', {}).get('type', 'unknown')})",
                )
    except Exception as e:
        # 不让可视化影响主流程；记录错误便于你追踪
        save_json(run_dir / "loop_energy_error.json", {"error": str(e)})

    # ---------- evaluation ----------
    # ==========================================================
    # 4) 评估(PAM4:SER；NARMA10:NMSE)
    # ==========================================================
    model.eval()
    metrics: Dict[str, Any] = {"task": task, "train_mode": train_mode}
    readout_W_np: Optional[np.ndarray] = None
    readout_bias_np: Optional[np.ndarray] = None
    readout_is_ridge_bias_row = False

    with torch.no_grad():
        if train_mode == "ridge":
            # ---------------------------------------------------------
            # Step 1: 获取全量 states_all (训练+测试的特征)
            # ---------------------------------------------------------
            if task == "fsdd":
                X_batch_all = X_dev.unsqueeze(-1)
                states_all_3d = model.get_states(X_batch_all, washout_len=0)
                # 展平: [3000, 18 * N_neurons]
                states_all = states_all_3d.reshape(X_dev.shape[0], -1) 
            else:
                # PAM4 / NARMA10 原逻辑：连续推断
                states_all = model.get_states(X_dev, washout_len)
            
            # ---------------------------------------------------------
            # Step 2: 划分数据集与特征标准化 (所有任务共用逻辑)
            # ---------------------------------------------------------
            states_train = states_all[:train_len, :]
            states_test = states_all[train_len:, :]

            if bool(p.get("ridge_standardize_states", True)):
                mu = states_train.mean(dim=0, keepdim=True)
                sigma = states_train.std(dim=0, keepdim=True) + 1e-6
                Xs_train = (states_train - mu) / sigma
                Xs_test = (states_test - mu) / sigma
            else:
                Xs_train = states_train
                Xs_test = states_test

            # 拼接常数项偏置 (加一列 1)
            ones_train = torch.ones(Xs_train.shape[0], 1, device=device, dtype=Xs_train.dtype)
            X_ridge_train = torch.cat([Xs_train, ones_train], dim=1)
            ones_test = torch.ones(Xs_test.shape[0], 1, device=device, dtype=Xs_test.dtype)
            X_ridge_test = torch.cat([Xs_test, ones_test], dim=1)

            # ---------------------------------------------------------
            # Step 3: 根据任务计算闭式解，并进行评估
            # ---------------------------------------------------------
            if task == "fsdd":
                import torch.nn.functional as F
                # 转换训练标签为 One-Hot，训练 Readout
                Y_train = F.one_hot(y_train_dev, num_classes=10).float()
                W_out = ridge_closed_form(X_ridge_train, Y_train, ridge_lambda)
                
                readout_W_np = W_out.detach().cpu().numpy()
                readout_is_ridge_bias_row = True
                
                # 在测试集预测
                pred_test_scores = (X_ridge_test @ W_out).detach().cpu().numpy()
                pred_idx = np.argmax(pred_test_scores, axis=1) # 10分类取最大分数
                y_true = y_tensor[test_indices].numpy()
                
                # 计算准确率和错误率
                accuracy = float(np.mean(pred_idx == y_true))
                metrics["accuracy"] = accuracy
                metrics["error_rate"] = 1.0 - accuracy 
                
                np.save(run_dir / "fsdd_pred_classes.npy", pred_idx)
                np.save(run_dir / "fsdd_true_classes.npy", y_true)
                
                # 画混淆矩阵
                cm = try_confusion_matrix(y_true, pred_idx, num_classes=10)
                if cm is None:
                    cm = _confusion_matrix_fallback_4(y_true, pred_idx, num_classes=10)
                np.save(run_dir / "fsdd_confusion_matrix.npy", cm)
                
                class_names = [str(i) for i in range(10)]
                plot_confusion_matrix(cm, metric_val=accuracy, save_path=run_dir / "fsdd_confusion_matrix.png", class_names=class_names, metric_name="Accuracy")
                
            elif task == "pam4":
                y_levels = pam_levels_t[y_train_dev]
                Y = y_levels.unsqueeze(1)
                W_out = ridge_closed_form(X_ridge_train, Y, ridge_lambda)
                
                readout_W_np = W_out.detach().cpu().numpy()
                readout_is_ridge_bias_row = True
                
                pred_test_levels = (X_ridge_test @ W_out).squeeze(1).detach().cpu().numpy()
                pred_idx = quantize_to_pam4_indices(pred_test_levels)
                y_true = y_tensor[test_indices].numpy().astype(int)
                ser = float(np.mean(pred_idx != y_true))
                metrics["ser"] = ser
                
                np.save(run_dir / "pam4_pred_levels.npy", pred_test_levels)
                np.save(run_dir / "pam4_pred_classes.npy", pred_idx)
                np.save(run_dir / "pam4_true_classes.npy", y_true)
                
                cm = try_confusion_matrix(y_true, pred_idx)
                if cm is None:
                    cm = _confusion_matrix_fallback_4(y_true, pred_idx, num_classes=4)
                np.save(run_dir / "pam4_confusion_matrix.npy", cm)
                
                class_names = ["-3", "-1", "+1", "+3"]
                plot_confusion_matrix(cm, metric_val=ser, save_path=run_dir / "pam4_confusion_matrix.png", class_names=class_names, metric_name="SER")
                
            else:
                # NARMA10 / Mackey-Glass
                Y = y_train_dev.unsqueeze(1)
                W_out = ridge_closed_form(X_ridge_train, Y, ridge_lambda)
                
                readout_W_np = W_out.detach().cpu().numpy()
                readout_is_ridge_bias_row = True
                
                pred_test = (X_ridge_test @ W_out).squeeze(1).detach().cpu().numpy()
                y_true = y_tensor[test_indices].numpy()
                err = pred_test - y_true
                mse = float(np.mean(err ** 2))
                var_y = float(np.var(y_true))
                metrics["nmse_var"] = float(mse / (var_y + 1e-12))
                
                task_prefix = str(p.get("task", "narma10")).lower()
                np.save(run_dir / f"{task_prefix}_pred.npy", pred_test)
                np.save(run_dir / f"{task_prefix}_true.npy", y_true)
                
                # 可视化结果
                try:
                    vis_len = min(len(y_true), 200)
                    plt.figure(figsize=(12, 5), dpi=150)
                    plt.plot(np.arange(vis_len), y_true[:vis_len], 'k-', lw=1.5, alpha=0.6, label="Target")
                    plt.plot(np.arange(vis_len), pred_test[:vis_len], 'r--', lw=1.5, alpha=0.9, label="Prediction")
                    nmse_val = metrics.get("nmse_var", 0.0)
                    plt.title(f"{task_prefix.upper()} Prediction (First {vis_len} steps) | NMSE={nmse_val:.5g}", fontsize=12)
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(run_dir / f"{task_prefix}_comparison.png")
                    plt.close()
                except Exception as e:
                    print(f"[Warn] Plot comparison failed: {e}")
        else:
            pred_all = model(X_dev, washout_len)
            pred_test = pred_all[train_len:]
            y_true = y_tensor[test_indices].numpy()
            if task == "pam4":
                pred_idx = torch.argmax(pred_test, dim=1).detach().cpu().numpy().astype(int)
                y_true = y_true.astype(int)
                metrics["ser"] = float(np.mean(pred_idx != y_true))
                np.save(run_dir / "pam4_pred_classes.npy", pred_idx)
                np.save(run_dir / "pam4_true_classes.npy", y_true)
                ser = float(metrics["ser"])
                cm = try_confusion_matrix(y_true, pred_idx)
                if cm is None:
                    cm = _confusion_matrix_fallback_4(y_true, pred_idx, num_classes=4)
                np.save(run_dir / "pam4_confusion_matrix.npy", cm)
                class_names = ["-3", "-1", "+1", "+3"]
                plot_confusion_matrix(cm, ser=ser, save_path=run_dir / "pam4_confusion_matrix.png", class_names=class_names)
            else:
                pred_test = pred_test.detach().cpu().numpy()
                err = pred_test - y_true
                mse = float(np.mean(err ** 2))
                var_y = float(np.var(y_true))
                metrics["nmse_var"] = float(mse / (var_y + 1e-12))
                np.save(run_dir / "narma10_pred.npy", pred_test)
                np.save(run_dir / "narma10_true.npy", y_true)
                #narma10 预测结果可视化
                try:
                    vis_len = min(len(y_true), 200)
                    plt.figure(figsize=(12, 5), dpi=150)
                    plt.plot(np.arange(vis_len), y_true[:vis_len], 'k-', lw=1.5, alpha=0.6, label="Target")
                    plt.plot(np.arange(vis_len), pred_test[:vis_len], 'r--', lw=1.5, alpha=0.9, label="Prediction")
                    nmse_val = metrics.get("nmse_var", 0.0)
                    plt.title(f"NARMA10 Prediction (First {vis_len} steps) | NMSE={nmse_val:.5g}", fontsize=12)
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(run_dir / "narma10_comparison.png")
                    plt.close()
                except Exception as e:
                    print(f"[Warn] Plot narma10 comparison failed: {e}")

            # full 模式下，readout 就是 model.readout 的权重
            try:
                readout_W_np = model.readout.weight.detach().cpu().numpy()
                readout_bias_np = model.readout.bias.detach().cpu().numpy()
                readout_is_ridge_bias_row = False
            except Exception:
                pass

    # 保存 readout 权重（每次 run 一份）
    try:
        if readout_W_np is not None:
            np.save(run_dir / "readout_W.npy", np.asarray(readout_W_np))
            if readout_bias_np is not None:
                np.save(run_dir / "readout_b.npy", np.asarray(readout_bias_np))
            plot_readout_weights(
                readout_W_np,
                save_path=run_dir / "readout_W.png",
                title=f"Readout weights | mode={train_mode} | task={task}",
                bias=readout_bias_np,
                is_ridge_with_bias_row=bool(readout_is_ridge_bias_row),
            )
    except Exception as e:
        save_json(run_dir / "readout_weights_error.json", {"error": str(e)})

    # ---------- kernel save ----------
    # ==========================================================
    # 5) 保存最终 kernel(用于你后续分析不同超参对“物理卷积核形状”的影响)
    # ==========================================================
    kernel = to_numpy(model.get_conv_kernel())
    np.save(run_dir / "final_kernel_complex.npy", kernel)
    plot_kernel_shape(kernel, run_dir / "final_kernel_shape.png", title="Final Kernel Shape")
    plot_kernel_comparison(init_kernel, kernel, run_dir / "kernel_init_vs_final.png")
    # 能带/跳跃项（训练后核）
    try:
        plot_band(kernel, save_path=run_dir / "band_final_logU.png", title="Band (final kernel)", method="logU")
        plot_band(kernel, save_path=run_dir / "band_final_linear.png", title="Band (final kernel)", method="linear", hamiltonian_factor=-1j)
        summarize_hoppings(kernel, save_path=run_dir / "hoppings_final.json")
    except Exception:
        pass

    # ==========================================================
    # 6) 训练后 RC 指标 + impulse 可视化（你提出的新需求）
    # - 不影响原有 SER/NMSE 主流程：失败会被记录到 run_dir/*.json
    # ==========================================================
    try:
        rc_met = _post_train_rc_analysis(
            p=p,
            trained_kernel=kernel,
            run_dir=run_dir,
            device=device,
            task_u_windows=X_dev,
            task_washout_len=washout_len,
            task_train_len=train_len,
        )
        for k, v in rc_met.items():
            metrics[k] = v
    except Exception as e:
        save_json(run_dir / "post_train_rc_error.json", {"error": str(e)})

    # ==========================================================
    # 6.5) 任务(PAM4)驱动下的频率晶格演化热图（新增）
    # - 用当前 run 的真实输入序列 X_dev（包含 washout）跑物理环路
    # - 记录每一步 neuron_power_over_time（PD 后功率），画成 N x T 热图
    # ==========================================================
    try:
        if task == "pam4":
            p_tv = copy.deepcopy(p)
            p_tv["debug_save_neuron_power_over_time"] = True
            p_tv["debug_save_neuron_complex_over_time"] = False
            p_tv["debug_save_full_spectrum_over_time"] = False
            p_tv["debug_save_last_spectrum"] = False
            model_tv = UnifiedRCNN(p_tv).to(device)
            with torch.no_grad():
                model_tv.conv_kernel.copy_(torch.from_numpy(np.asarray(kernel)).to(device=device, dtype=torch.complex64))
            model_tv.eval()

            # 为了包含 washout，物理仿真用 washout_len=0，然后在图上标线
            with torch.no_grad():
                _states_all, dbg_tv = model_tv._run_reservoir_physics(X_dev, washout_len=0, debug=True)
            p_list = (dbg_tv or {}).get("neuron_power_over_time", None) if isinstance(dbg_tv, dict) else None
            if p_list is not None and len(p_list) > 0:
                P = np.asarray(p_list, dtype=np.float64)  # [T, N]

                # 输入列：第一个 symbol 的注入频谱在 neuron_indices 上的功率（放在最左边）
                input_col = None
                try:
                    with torch.no_grad():
                        A_input0 = model_tv._inject_input(X_dev[0, :], debug_ctx=None)
                        A_w0 = torch.fft.fftshift(torch.fft.fft(A_input0, norm="ortho")).detach().cpu().numpy()
                    ni = np.asarray(p.get("neuron_indices", []), dtype=int)
                    if ni.size > 0:
                        input_col = (np.abs(A_w0[ni]) ** 2).astype(np.float64)
                except Exception:
                    input_col = None

                _plot_task_neuron_power_heatmap(
                    neuron_power_over_time=P,
                    save_path=run_dir / "task_neuron_power_heatmap.png",
                    title=f"Task Lattice Flow (PAM4 drive) | K={p.get('conv_kernel_size')} | N={p.get('N_virtual_neurons')}",
                    washout_len=int(p.get("washout_len", 0)),
                    train_len=int(p.get("train_len", 0)),
                    input_power_col=input_col,
                    input_col_label="injection",
                    log_power=True,
                    clip_percentiles=tuple(p.get("task_heatmap_clip_percentiles", (0.0, 100))),
                    vmin=-6,
                    vmax=p.get("task_heatmap_vmax", None),
                )
    except Exception as e:
        save_json(run_dir / "task_heatmap_error.json", {"error": str(e)})

    # ---------- persist p + metrics ----------
    metrics["final_kernel_l2"] = float(np.sqrt(np.sum(np.abs(kernel) ** 2)))
    metrics["init_kernel_l2"] = float(np.sqrt(np.sum(np.abs(init_kernel) ** 2)))
    save_json(run_dir / "params.json", p)
    save_json(run_dir / "metrics.json", metrics)
    out = dict(metrics)
    out.update({"run_dir": str(run_dir), "loss_len": len(epoch_losses), "final_loss": float(epoch_losses[-1]) if epoch_losses else None})
    return out


def snr_len_policy(snr_db: float) -> int:
    """
    参考 iq_main_delay_loop_final.py 的经验规则:
    SNR 越高,SER 越低 -> 需要更长的序列才能稳定估计 SER。

    用户建议:
    - 如果你觉得计算量太大,可在 base_p 里设置 snr_sweep_len 强制固定长度
    - 或者把 snr_sweep_values 变稀疏(例如步长 4dB)
    """
    if snr_db <= 14:
        return 15000
    if snr_db <= 20:
        return 50000
    if snr_db <= 24:
        return 200000
    if snr_db <= 28:
        return 500000
    return 1000000


def run_snr_sweep(best_p: Dict[str, Any], session_dir: Path, device: torch.device) -> None:
    """
    SNR 扫描(建议在其它超参已经调到 best 后再做):
    - 每个 SNR 点都会重新训练一次(因为噪声水平改变会影响最优 kernel)
    - 输出目录:IQ_results_unified/<session>/snr_sweep/

    为什么不建议把 SNR 当作普通 search_space:
    - SNR 扫描往往需要很长 data_len(尤其高 SNR),计算量远高于一般超参搜索
    - 通常流程:先在固定 SNR=20 找 best 超参,再固定 best 超参去扫 SNR 曲线
    """
    task = str(best_p.get("task", "pam4")).lower()
    if task != "pam4":
        print("[Warn] SNR sweep is designed for PAM4 SER. Skip (task != pam4).")
        return

    sweep_dir = ensure_dir(session_dir / "snr_sweep")
    # 默认扫描点(参考旧脚本)
    snr_values = np.asarray(best_p.get("snr_sweep_values", np.arange(8, 33, 2)), dtype=float)
    ser_results: List[float] = []

    for snr in snr_values:
        p_snr = copy.deepcopy(best_p)
        p_snr["snr_dB"] = float(snr)

        # 一般高 SNR 需要更长的数据长度估计 SER；也允许用户手动覆盖
        fixed_len = p_snr.get("snr_sweep_len", None)
        p_snr["data_len"] = int(fixed_len) if fixed_len is not None else int(snr_len_policy(float(snr)))

        run_dir = ensure_dir(sweep_dir / f"snr_{int(snr):02d}dB")
        try:
            m = run_one_experiment(p_snr, run_dir=run_dir, device=device)
            ser = float(m.get("ser", 1.0))
        except Exception as e:
            save_json(run_dir / "error.json", {"error": str(e)})
            ser = 1.0
        ser_results.append(ser)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.save(sweep_dir / "snr_scan_x.npy", snr_values)
    np.save(sweep_dir / "snr_scan_y.npy", np.asarray(ser_results, dtype=np.float64))

    # 画 SER vs SNR(参考 iq_main_delay_loop_final.py)
    plt.figure(figsize=(10, 7), dpi=150)
    plt.semilogy(snr_values, ser_results, "bo-", linewidth=2, markersize=7, label="UnifiedRCNN")
    plt.axhline(y=3.8e-3, color="gray", linestyle="--", alpha=0.5, label="HD-FEC Limit")
    plt.grid(True, which="both", ls="-", alpha=0.4)
    plt.xlabel("SNR (dB)")
    plt.ylabel("SER")
    plt.title(
        "PAM4 Equalization: SER vs SNR\n"
        f"(mode={best_p.get('injection_mode')}, delay={best_p.get('decision_delay')}, kernel={best_p.get('conv_kernel_size')})"
    )
    plt.legend()
    for i, ser in enumerate(ser_results):
        if ser > 0 and (i % 2 == 0 or ser < 1e-3):
            plt.text(snr_values[i], ser * 1.3, f"{ser:.1e}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(sweep_dir / "00_ser_vs_snr.png")
    plt.close()


def main():
    # ==========================================================
    # 用户可直接修改的配置区(强烈建议只改这里)
    # ==========================================================
    base_seed = 42
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ==========================================================
    # 随机种子策略(你这次提出的“公平对比”关键点)
    # - "same":   所有 run 都使用同一个 seed(推荐用于比较 boundary/injection 等单因素影响)
    #             优点：交换 run 顺序不会改变数据/初始化随机性；差异更能归因于超参本身
    #             缺点：无法估计“不同 seed 下的方差/鲁棒性”
    # - "per_run":每个 run 用不同 seed(base_seed + run_index)，用于评估随机性与鲁棒性
    # ==========================================================
    seed_policy = "per_run"  # "same" | "per_run"

    # ---- 基础参数(单次跑/搜索共用)----
    base_p: Dict[str, Any] = {
        "task": "fsdd",  # 'pam4' or 'narma10' or 'mackey_glass' or 'fsdd'
        "fsdd_data_dir": "recordings", # FSDD 音频所在文件夹
        "fsdd_num_coeffs": 18,         # 单个样本长度 (MFCC维度)
        "prediction_steps": 1, #mackey_glass任务需要的参数，表示预测步数
        "data_len": 3200,
        "snr_dB": 20,       # PAM4 SNR
        "input_bias": 3.0,  # PAM4 偏置
        "mzm_bias": 0.785,  #当使用相位调制进行掩膜时，输入强度调制器偏置（参考论文）
        "input_pm_mask_index": 7.9,     #当使用相位调制进行掩膜时，掩膜调制深度

        # 注入模式:'center' | 'masked' | 'pm_nonlinear' | 'intensity_pm_mask'
        "injection_mode": "center",
        # 边界模式:'circular'(roll,周期边界)| 'linear'(非循环边界,更接近有限物理系统)
        "boundary_mode": "linear",

        # 物理网格
        "N_points": 2**11,
        "N_virtual_neurons": 8,
        "f_mod": 10e9,
        "f_mod_index_step": 10,
        "beta2_loop_total": 1e-25,

        # 输入/环路
        "window_size": 1,
        "input_scaling": 1.03,
        "leak_rate": 1.0,

        # ----------------------------------------------------------
        # 激光线宽/相位噪声（Wiener 相位随机游走）
        # - enable=False:保持理想激光（无相位噪声）
        # - linewidth_hz: 激光线宽（Hz），例如 1e5=100kHz，1e6=1MHz
        # - dt:默认使用 dt*N_points 作为“一个环路步”的时间（由 build_physical_grid_and_masks 给出）
        #   若你有真实环路周期 T_loop，可显式设置 laser_phase_noise_dt=T_loop
        # ----------------------------------------------------------
        "laser_phase_noise_enable": True,
        "laser_linewidth_hz": 3e5,          # 300 kHz
        "laser_phase_noise_dt": 10e-9,      # 10 ns (你的环路周期)
        # 相位噪声作用对象：
        # - "state":   只作用在回环场（默认，等价于把注入当作相位参考 -> 模拟“相对相位漂移”）
        # - "injection":只作用在注入场（相当于回环场当参考）
        # - "both_common":两者同相位旋转（整体相位，强度探测下几乎不影响）
        # - "both_independent":两者独立相位噪声（模拟“独立激光/不完全相干”）
        "laser_phase_noise_mode": "state",

        # ----------------------------------------------------------
        # 注入信号能量归一化(你提出的新需求)
        # - 若为 True：每个时间步生成的 A_input 会被整体缩放到满足 sum(|A_input|^2)=input_energy_target
        # - 目的：避免 N_points=1024 时“总能量天然是 1024 量级”造成能量曲线尺度困惑
        # - 默认建议：先开着用于分析；若你要严格复刻旧脚本的绝对幅度标定，可关掉
        # ----------------------------------------------------------
        "input_energy_normalize": False,
        "input_energy_target": 1.0,

        # 卷积核
        "conv_kernel_size": 3,
        "kernel_l1_normalize": True,  # random init 推荐 True；svd init 推荐 False

        # 决策延迟(ISI对齐)
        "decision_delay": 2,

        # 训练设置
        "train_mode": "ridge",  # 'ridge' or 'full'
        "washout_len": 320,
        "train_len": 1800,     #用于PAM4信道均衡或混沌序列预测等任务的训练样本数
        "fsdd_train_ratio": 0.8,  # 专属于 FSDD 的训练集比例
        "phase1_epochs": 50,     # full 用
        "phase2_epochs": 0,     # ridge/full 都用
        "learning_rate": 1e-3,   # readout lr(full)
        "conv_lr": 5e-3,         # kernel lr
        "ridge_lambda": 1e-5,
        "ridge_standardize_states": True,

        # masked 注入下的 mask 固定种子(保证搜索公平)
        "mask_seed": 123,
        "phase_seed": 456,

        # kernel 初始化配置(可在搜索里扫 slope)
        "kernel_init": {
            "type": "random",  # 'random' | 'svd_toeplitz'
            "target_rho": 0.96,
            "delay_slope": 3.0,
            "random_phase_scale": 0.0,
            "n_fft": 2048,
        },

        # ----------------------------------------------------------
        # SNR 扫描开关(默认 False:因为计算量很大)
        # 若设为 True:会在 search 完成并选出 best 后,用 best 参数扫 snr
        # ----------------------------------------------------------
        "do_snr_sweep": False,
        # 你可自行指定扫描点(参考 iq_main_delay_loop_final.py)
        "snr_sweep_values": list(np.arange(8, 33, 4)),
        # 若想强制固定长度,可设置 snr_sweep_len=50000；否则按 snr_len_policy 自适应
        # "snr_sweep_len": 50000,
    }

    # ---- 搜索开关与空间 ----
    do_search = True
    search_mode = "grid"  # 'grid' or 'random'
    random_samples = 20   # random 时生效

    # 你可以把以前所有脚本的搜索项都放进来(key 支持 a.b 写 kernel_init.delay_slope 这种嵌套)
    search_space: Dict[str, List[Any]] = {
        # 典型 PM 搜索项
        "N_virtual_neurons": [1],
        "conv_kernel_size": [1],
        "input_scaling": [0.5],
        "decision_delay": [1],
        "leak_rate": [0.25],
        "ridge_lambda": [1e-2],
        # 初始化类型也纳入扫描：对比 svd_toeplitz vs random 的效果
        # 说明：
        # - 当 type='random' 时，kernel_init.target_rho / delay_slope / n_fft 等字段会被忽略
        # - random 初始化通常更“自由”但可能更不稳定；如遇发散可考虑把 base_p['kernel_l1_normalize']=True 或降低 conv_lr
        "kernel_init.type": ["svd_toeplitz"],
        # 初始化不对称性 slope
        "kernel_init.delay_slope": [0],
        # 边界模式也可扫"circular", "linear"
        "boundary_mode": ["linear"],
        # 注入模式也可扫(注意:masked 需要 mask；pm_nonlinear 需要 rf_wave)
        "injection_mode": ["pm_nonlinear"],
        
        "input_pm_mask_index": [5], #这个参数表示在相位调制掩膜模式下，掩膜调制深度
        
        # 激光线宽/相位噪声开关也纳入搜索空间（你提出的新需求）
        "laser_phase_noise_enable": [False],
        #一个虚假的参数，为了保持同一参数下不同random初始化卷积核的使用
        "repeat_idx": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30], 
    }

    # ---- 输出目录 ----
    results_root = ensure_dir(Path("IQ_RCNN") / "IQ_results_unified")
    session_dir = ensure_dir(results_root / now_run_id("search"))
    save_json(session_dir / "base_params.json", base_p)
    save_json(session_dir / "search_space.json", search_space)

    # ==========================================================
    # 执行(每个 run 都会生成一个子目录 run_XXXX)
    # ==========================================================
    set_global_seed(base_seed)
    all_metrics: List[Dict[str, Any]] = []
    all_losses: List[List[float]] = []
    labels: List[str] = []

    # 把“本次 run 的 legend”压缩成一个简短字符串。
    # 你提出的新需求：legend 只显示“本次真的在扫的参数”，也就是：
    # - search_space 中候选列表长度 > 1 的 key
    # - 对于某些条件超参(例如 random 初始化下 kernel_init.delay_slope 不生效)，仍然可以在 legend 标成 ignored
    #
    # 这样当你只研究某 1~2 个参数时，legend 就只会出现那 1~2 个参数，不会被一堆固定参数淹没。
    def _fmt_num(x: Any) -> str:
        try:
            xf = float(x)
            # 对 very small/very large 用科学计数；其余用紧凑格式
            if xf != 0.0 and (abs(xf) < 1e-3 or abs(xf) >= 1e3):
                return f"{xf:.1e}"
            return f"{xf:g}"
        except Exception:
            return str(x)

    def _short_key_name(k: str) -> str:
        """
        把 dotted key 映射成更短的 legend 名称(可按你习惯继续扩展)。
        """
        mapping = {
            "boundary_mode": "boundary",
            "injection_mode": "inj",
            "train_mode": "mode",
            "conv_kernel_size": "K",
            "decision_delay": "d",
            "input_scaling": "scale",
            "leak_rate": "leak",
            "ridge_lambda": "lam",
            "kernel_init.type": "init",
            "kernel_init.target_rho": "rho",
            "kernel_init.delay_slope": "slope",
            "kernel_init.random_phase_scale": "phase",
            "laser_phase_noise_enable": "pn",
            "laser_linewidth_hz": "lw",
            "laser_phase_noise_dt": "dtpn",
            "laser_phase_noise_mode": "pnmode",
        }
        return mapping.get(k, k)

    def _build_loss_legend(p_run: Dict[str, Any], cfg_overrides: Dict[str, Any], varying_keys: List[str]) -> str:
        """
        只把“变化的 key”写进 legend:
        - varying_keys 由 search_space 自动推断(len(vals)>1)
        - value 优先用 cfg_overrides(本次 run 的覆盖项)，其次用 p_run(完整参数)
        - 对 random 初始化下无效的 kernel_init.* 显示为 ignored(避免你误以为它在起作用)
        """
        if len(varying_keys) == 0:
            return "single"

        # 当前初始化类型(用于条件判断)
        kcfg = p_run.get("kernel_init", {}) if isinstance(p_run.get("kernel_init", {}), dict) else {}
        ktype = str(kcfg.get("type", "random")).lower()

        parts: List[str] = []
        for k in varying_keys:
            name = _short_key_name(k)

            # 条件超参处理：random 初始化下，kernel_init.*(除 type 外)无效
            if k.startswith("kernel_init.") and k != "kernel_init.type" and ktype == "random":
                parts.append(f"{name}=ignored")
                continue

            v = cfg_overrides.get(k, None)
            if v is None:
                # overrides 里没有就用 p_run 的最终值(例如你以后做“随机搜索但只在部分 run 覆盖”的情况)
                try:
                    v = get_nested(p_run, k)
                except Exception:
                    v = p_run.get(k, None)

            parts.append(f"{name}={_fmt_num(v)}")

        return " | ".join(parts)

    if not do_search:
        run_dir = ensure_dir(session_dir / "single_run")
        m = run_one_experiment(base_p, run_dir=run_dir, device=device)
        all_metrics.append(m)
        losses = np.load(run_dir / "loss_curve.npy").tolist()
        all_losses.append(losses)
        labels.append("single")
    else:
        if search_mode == "grid":
            configs = list(iter_grid(search_space))
        elif search_mode == "random":
            configs = list(sample_random(search_space, n_samples=random_samples, seed=base_seed + 999))
        else:
            raise ValueError(f"Unknown search_mode: {search_mode}")

        # 自动识别“本次真的在扫的参数”：只取候选列表长度 > 1 的 key
        # 说明：这完全符合你描述的习惯——长度为 1 的就视为固定参数，不进入 legend。
        varying_keys: List[str] = [k for k, vals in search_space.items() if isinstance(vals, list) and len(vals) > 1]

        # ----------------------------------------------------------
        # 自动化“条件超参”去重：
        # 你现在的 search_space 里会同时扫：
        #   - kernel_init.type = ['svd_toeplitz','random']
        #   - kernel_init.delay_slope = [0..3]
        # 但对 random 初始化来说，delay_slope(以及其它 kernel_init 子参数)都不会生效，
        # 如果直接做笛卡尔积会产生很多“重复且无意义”的 random 组合。
        #
        # 这里的策略是：
        # - 若 kernel_init.type == 'random'：丢弃 cfg 中除 kernel_init.type 之外的所有 kernel_init.* keys
        # - 然后按“归一化后的 cfg”做去重(保留首次出现的顺序)
        #
        # 结果：你会得到 “7次 svd(slope) + 1次 random” 这种最符合物理含义的对比，
        # 并且仍然在同一个 session 里画 loss_curves_all.png 方便比较。
        # ----------------------------------------------------------
        def _normalize_cfg_for_dedup(cfg: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(cfg)
            ktype = str(out.get("kernel_init.type", "")).lower()
            if ktype == "random":
                for kk in list(out.keys()):
                    if kk.startswith("kernel_init.") and kk != "kernel_init.type":
                        out.pop(kk, None)
            # 相位噪声关闭时，其它相位噪声参数视为无效，避免产生重复且无意义的组合
            pn = out.get("laser_phase_noise_enable", None)
            if pn is False:
                for kk in ["laser_linewidth_hz", "laser_phase_noise_dt", "laser_phase_noise_mode"]:
                    out.pop(kk, None)
            return out

        if search_mode == "grid":
            uniq: List[Dict[str, Any]] = []
            seen = set()
            for cfg in configs:
                norm = _normalize_cfg_for_dedup(cfg)
                key = json.dumps(norm, sort_keys=True, ensure_ascii=False)
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(cfg)  # 保留原 cfg(但 random 的多余字段后面会被 p_run 清理)
            configs = uniq

        save_json(session_dir / "planned_runs.json", {"count": len(configs), "mode": search_mode})

        for i, cfg in enumerate(configs):
            # 每个 run 的随机种子策略(避免“谁先跑谁差”的顺序效应)
            run_seed = base_seed if seed_policy == "same" else (base_seed + i)
            set_global_seed(int(run_seed))
            p_run = copy.deepcopy(base_p)
            for k, v in cfg.items():
                set_nested(p_run, k, v)

            # 对 random 初始化：把 kernel_init 子参数清理掉，只保留 type，避免 params.json 里出现“看似生效但其实无用”的字段
            try:
                ktype = str(p_run.get("kernel_init", {}).get("type", "")).lower() if isinstance(p_run.get("kernel_init", {}), dict) else ""
                if ktype == "random":
                    p_run["kernel_init"] = {"type": "random"}
            except Exception:
                pass

            run_dir = ensure_dir(session_dir / f"run_{i:04d}")
            save_json(run_dir / "run_overrides.json", cfg)

            try:
                m = run_one_experiment(p_run, run_dir=run_dir, device=device)
            except Exception as e:
                m = {"error": str(e), "run_dir": str(run_dir)}
                save_json(run_dir / "error.json", m)

            all_metrics.append(m)
            # loss curve 也尽量收集(即使失败也跳过)
            try:
                losses = np.load(run_dir / "loss_curve.npy").tolist()
                all_losses.append(losses)
                labels.append(_build_loss_legend(p_run, cfg_overrides=cfg, varying_keys=varying_keys))
            except Exception:
                pass

            # 清理显存
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # aggregate plot
        plot_loss_curves_all(all_losses, labels, session_dir / "loss_curves_all.png")

    # ==========================================================
    # 结果汇总:JSON + CSV(你要的“结果汇总表”)
    # - all_metrics.json:完整结构化记录
    # - results_summary.csv:每个 run 一行,便于 Excel/Origin 直接筛选排序
    # ==========================================================
    save_json(session_dir / "all_metrics.json", all_metrics)

    # 生成 CSV 汇总:优先用 base_p 中最常用的超参作为列(其余可按需扩展)
    summary_rows: List[Dict[str, Any]] = []
    preferred_cols = [
        "run_index",
        "error",
        "task",
        "train_mode",
        "injection_mode",
        "boundary_mode",
        "conv_kernel_size",
        "input_scaling",
        "decision_delay",
        "leak_rate",
        "ridge_lambda",
        "kernel_init.type",
        "kernel_init.target_rho",
        "kernel_init.delay_slope",
        "kernel_init.random_phase_scale",
        "ser",
        "nmse_var",
        "final_loss",
        "init_kernel_l2",
        "final_kernel_l2",
        "loss_len",
        "run_dir",
    ]

    for i, m in enumerate(all_metrics):
        row: Dict[str, Any] = {"run_index": i}
        # error run
        if "error" in m:
            row["error"] = m.get("error")
            row["run_dir"] = m.get("run_dir")
            summary_rows.append(row)
            continue

        run_dir = Path(str(m.get("run_dir")))
        row["run_dir"] = str(run_dir)

        # params(以 params.json 为准,保证写入的是“实际运行参数”,而不是 base_p)
        params_path = run_dir / "params.json"
        if params_path.exists():
            import json as _json
            with open(params_path, "r", encoding="utf-8") as f:
                params = _json.load(f)
            flatp = flatten_dict(params)
            # 把常用列写出来
            for k in preferred_cols:
                if k in ("run_index", "error", "ser", "nmse_var", "final_loss", "final_kernel_l2", "loss_len", "run_dir", "task", "train_mode"):
                    continue
                if k in flatp:
                    row[k] = flatp[k]

        # metrics(以 metrics.json 为准)
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            import json as _json
            with open(metrics_path, "r", encoding="utf-8") as f:
                met = _json.load(f)
            # 常用指标
            row["task"] = met.get("task")
            row["train_mode"] = met.get("train_mode")
            if "ser" in met:
                row["ser"] = met.get("ser")
            if "nmse_var" in met:
                row["nmse_var"] = met.get("nmse_var")
            if "final_kernel_l2" in met:
                row["final_kernel_l2"] = met.get("final_kernel_l2")
            if "init_kernel_l2" in met:
                row["init_kernel_l2"] = met.get("init_kernel_l2")

        # final loss / loss len(从主返回的 m 里取,速度更快)
        row["final_loss"] = m.get("final_loss")
        row["loss_len"] = m.get("loss_len")
        summary_rows.append(row)

    write_csv(session_dir / "results_summary.csv", summary_rows, fieldnames=preferred_cols)

# ==========================================================
    # 给一个“最优”摘要并绘制超参散点图
    # ==========================================================
    task_name = str(base_p.get("task", "pam4")).lower()
    best = None
    higher_is_better_for_task = False # 记录画图时颜色越亮代表越好还是越差

    if task_name == "fsdd":
        preferred_metric = "accuracy"
        best_val = -float("inf")
        higher_is_better_for_task = True # 准确率越大越好
        for m in all_metrics:
            if "accuracy" in m and m["accuracy"] is not None and m["accuracy"] > best_val:
                best_val = m["accuracy"]
                best = m
        criterion_str = "max_accuracy"
        
    elif task_name == "pam4":
        preferred_metric = "ser"
        best_val = float("inf")
        for m in all_metrics:
            if "ser" in m and m["ser"] is not None and m["ser"] < best_val:
                best_val = m["ser"]
                best = m
        criterion_str = "min_ser"
        
    else:
        preferred_metric = "nmse_var"
        best_val = float("inf")
        for m in all_metrics:
            if "nmse_var" in m and m["nmse_var"] is not None and m["nmse_var"] < best_val:
                best_val = m["nmse_var"]
                best = m
        criterion_str = "min_nmse_var"

    # 保存 best.json
    best_params = None
    if isinstance(best, dict) and best.get("run_dir"):
        rp = Path(str(best["run_dir"]))
        pp = rp / "params.json"
        if pp.exists():
            try:
                import json as _json
                with open(pp, "r", encoding="utf-8") as f:
                    best_params = _json.load(f)
            except Exception:
                best_params = None
    save_json(session_dir / "best.json", {"criterion": criterion_str, "best_metrics": best, "best_params": best_params})

    # ==========================================================
    # 额外可视化：指标(SER/NMSE)随超参变化（1D/2D/3D）
    # - 只使用“本次真的在扫的参数”(varying_keys)
    # - 并标记最优点，便于你快速定位最佳超参组合
    # ==========================================================
    try:
        # varying_keys 在 search 分支中定义；若未搜索则尝试从 search_space 推断
        try:
            _vk = varying_keys  # type: ignore[name-defined]
        except Exception:
            _vk = [k for k, vals in search_space.items() if isinstance(vals, list) and len(vals) > 1]  # type: ignore[name-defined]
        plot_metric_vs_hparams(session_dir=session_dir, preferred_metric=preferred_metric, varying_keys=_vk, all_metrics=all_metrics, higher_is_better=False)
        # 训练后 kernel 的 RC 指标随扫参变化（越大越好）
        for mk in [
            "mc_total",
            "mc_total_pre_pd_iq",
            "rank_state_eff",
            "rank_state_eff_pre_pd_iq",
            "rank_state_eff_task_post_pd",
            "rank_state_eff_impulse_post_pd",
            "rank2_eff",
        ]:
            try:
                plot_metric_vs_hparams(session_dir=session_dir, preferred_metric=mk, varying_keys=_vk, all_metrics=all_metrics, higher_is_better=True)
            except Exception:
                pass
    except Exception as e:
        save_json(session_dir / "metric_vs_hparams_error.json", {"error": str(e)})

    # ==========================================================
    # SNR 扫描(可选)
    # 通常应当在超参调到 best 后再执行(否则会非常耗时)
    # ==========================================================
    if bool(base_p.get("do_snr_sweep", False)):
        # 优先用 best run 的 params.json(确保扫的是“真实最优那次”的参数)
        best_params = None
        if isinstance(best, dict) and best.get("run_dir"):
            best_run_dir = Path(str(best["run_dir"]))
            params_path = best_run_dir / "params.json"
            if params_path.exists():
                import json as _json
                with open(params_path, "r", encoding="utf-8") as f:
                    best_params = _json.load(f)

        if best_params is None:
            best_params = base_p

        # 允许用户在 base_p 里指定 sweep 点 / 固定长度
        best_params["snr_sweep_values"] = base_p.get("snr_sweep_values", list(np.arange(8, 33, 2)))
        if "snr_sweep_len" in base_p:
            best_params["snr_sweep_len"] = base_p["snr_sweep_len"]

        run_snr_sweep(best_params, session_dir=session_dir, device=device)

    print(f"[Done] Results saved to: {session_dir}")


if __name__ == "__main__":
    main()


