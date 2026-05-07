"""
iq_RC_main.py

RC(Reservoir Computing) 主入口（对应你的新需求）：
- 结构尽量沿用 `iq_unified_main.py`:session/run 目录、search_space 扫参、params/metrics 落盘。
- 不训练卷积核(conv_kernel)：模型初始化后锁死物理层。
- 不再输入 PAM4:默认只注入“中心频率的单脉冲”(impulse)用于提取 v_tau。
- 读出层只用岭回归：用随机驱动序列计算 Memory Capacity 等 RC 指标（可关）。

输出目录：
IQ_RCNN/IQ_results_RC/search_YYYYMMDD_HHMMSS/
  run_0000/
    params.json
    metrics.json
    init_kernel_complex.npy
    impulse_neuron_power_heatmap.png
  ...
  results_summary.csv
  best.json
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from iq_data_utils import generate_pam4_data
from iq_unified_model import UnifiedRCNN
from iq_unified_utils import (
    build_physical_grid_and_masks,
    ensure_dir,
    flatten_dict,
    get_nested,
    iter_grid,
    now_run_id,
    pam4_levels_and_mapping,
    prepare_supervised_dataset,
    quantize_to_pam4_indices,
    save_json,
    set_global_seed,
    set_nested,
    try_confusion_matrix,
    write_csv,
)

from rc_metrics import (
    calc_effective_rank,
    calc_memory_capacity,
    second_order_effective_rank_from_impulse_modes,
)


def ridge_closed_form(X: torch.Tensor, Y: torch.Tensor, base_lambda: float) -> torch.Tensor:
    """稳定的岭回归闭式解：W=(X^T X + λI)^-1 X^T Y"""
    lam = max(float(base_lambda), 1e-12)
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)
    eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    XtX = X.t() @ X
    rhs = X.t() @ Y
    for _ in range(5):
        try:
            return torch.linalg.solve(XtX + lam * eye, rhs)
        except Exception:
            lam *= 10.0
    return torch.linalg.pinv(XtX + lam * eye) @ rhs


def _confusion_matrix_fallback_4(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, ser: float, save_path: Path, class_names: List[str] | None = None) -> None:
    """
    轻量版本：不依赖 sklearn，只用 matplotlib 绘制混淆矩阵，并标注 SER。
    """
    cm = np.asarray(cm)
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(6.5, 5.5), dpi=150)
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix (SER={ser:.4g})")
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=0)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    thresh = cm.max() * 0.5 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            plt.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if val > thresh else "black",
            )

    plt.gcf().text(0.02, 0.02, f"SER={ser:.4g}", fontsize=10)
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
    uniq = list(dict.fromkeys(vals))
    if all(_is_number(v) for v in uniq):
        return sorted(uniq, key=lambda z: float(z))
    return sorted(uniq, key=lambda z: str(z))


def plot_metric_vs_hparams_rc(
    session_dir: Path,
    metric_key: str,
    varying_keys: List[str],
    all_metrics: List[Dict[str, Any]],
    higher_is_better: bool,
) -> None:
    keys = list(varying_keys)
    if len(keys) == 0:
        return

    pts: List[Dict[str, Any]] = []
    for m in all_metrics:
        if not isinstance(m, dict) or "error" in m:
            continue
        run_dir = m.get("run_dir", None)
        if not run_dir:
            continue
        run_dir_p = Path(str(run_dir))

        metric_val = m.get(metric_key, None)
        met_path = run_dir_p / "metrics.json"
        if met_path.exists():
            try:
                with open(met_path, "r", encoding="utf-8") as f:
                    met = json.load(f)
                metric_val = met.get(metric_key, metric_val)
            except Exception:
                pass
        if metric_val is None:
            continue

        params_path = run_dir_p / "params.json"
        pvals: Dict[str, Any] = {}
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

    best_row = max(pts, key=lambda r: float(r["metric"])) if higher_is_better else min(pts, key=lambda r: float(r["metric"]))

    # ---------------- 1D ----------------
    if len(keys) == 1:
        kx = keys[0]
        xs = [p.get(kx) for p in pts]
        ys = [float(p["metric"]) for p in pts]

        order = list(range(len(xs)))
        if all(_is_number(v) for v in xs):
            order.sort(key=lambda i: float(xs[i]))
            x_plot = [float(xs[i]) for i in order]
            x_tick = None
        else:
            x_sorted = _sort_unique(xs)
            x_to_i = {v: i for i, v in enumerate(x_sorted)}
            order.sort(key=lambda i: x_to_i.get(xs[i], 0))
            x_plot = [x_to_i.get(xs[i], 0) for i in order]
            x_tick = (list(range(len(x_sorted))), [str(v) for v in x_sorted])

        y_plot = [ys[i] for i in order]

        plt.figure(figsize=(9, 5), dpi=150)
        plt.plot(x_plot, y_plot, "o-", linewidth=2, alpha=0.9)
        plt.grid(True, which="both", alpha=0.35)
        plt.xlabel(kx)
        plt.ylabel(metric_key)
        plt.title(f"{metric_key} vs {kx}")
        if x_tick is not None:
            plt.xticks(x_tick[0], x_tick[1], rotation=45, ha="right")

        bx = best_row.get(kx)
        by = float(best_row["metric"])
        if x_tick is None:
            bx_plot = float(bx) if _is_number(bx) else x_plot[0]
        else:
            bx_plot = x_to_i.get(bx, 0)
        plt.plot([bx_plot], [by], marker="*", markersize=18, color="red", label="best")
        plt.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(session_dir / f"{metric_key}_vs_{kx}.png")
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
        im = plt.imshow(M, origin="lower", aspect="auto", cmap=("viridis" if higher_is_better else "gray_r"))
        plt.colorbar(im, fraction=0.046, pad=0.04, label=metric_key)
        plt.xlabel(kx)
        plt.ylabel(ky)
        plt.title(f"{metric_key} heatmap: {kx} x {ky}")
        plt.xticks(np.arange(len(xs)), [str(v) for v in xs], rotation=45, ha="right")
        plt.yticks(np.arange(len(ys)), [str(v) for v in ys])

        bx, by = best_row.get(kx), best_row.get(ky)
        if bx in xi and by in yi:
            plt.scatter([xi[bx]], [yi[by]], marker="*", s=220, c="red", edgecolors="black", linewidths=0.6)
            plt.text(xi[bx] + 0.15, yi[by] + 0.15, "best", color="red", fontsize=10)

        plt.tight_layout()
        plt.savefig(session_dir / f"{metric_key}_heatmap_{kx}_x_{ky}.png")
        plt.close()
        return

    # ---------------- 3D ----------------
    if len(keys) == 3:
        import matplotlib.cm as _cm

        kx, ky, kz = keys[0], keys[1], keys[2]
        xs = [p.get(kx) for p in pts]
        ys = [p.get(ky) for p in pts]
        zs = [p.get(kz) for p in pts]
        ms = [float(p["metric"]) for p in pts]

        def _map_axis(vals: List[Any]) -> Tuple[np.ndarray, Dict[Any, int] | None, List[str] | None]:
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
        norm = (Mv - np.nanmin(Mv)) / (np.nanmax(Mv) - np.nanmin(Mv) + 1e-12)
        colors = (_cm.viridis(norm) if higher_is_better else _cm.viridis_r(norm))
        ax.scatter(X, Y, Z, c=colors, s=35, alpha=0.9)
        ax.set_xlabel(kx)
        ax.set_ylabel(ky)
        ax.set_zlabel(kz)
        ax.set_title(f"{metric_key} 3D scatter (color=better)")

        bx, by, bz = best_row.get(kx), best_row.get(ky), best_row.get(kz)
        bxv = float(bx) if _is_number(bx) else (mx.get(bx, 0) if mx else 0)
        byv = float(by) if _is_number(by) else (my.get(by, 0) if my else 0)
        bzv = float(bz) if _is_number(bz) else (mz.get(bz, 0) if mz else 0)
        ax.scatter([bxv], [byv], [bzv], marker="*", s=260, c="red", edgecolors="black", linewidths=0.7)
        ax.text(bxv, byv, bzv, " best", color="red")

        if xticks is not None:
            ax.set_xticks(list(range(len(xticks))))
            ax.set_xticklabels(xticks, rotation=30, ha="right")
        if yticks is not None:
            ax.set_yticks(list(range(len(yticks))))
            ax.set_yticklabels(yticks, rotation=30, ha="right")
        if zticks is not None:
            ax.set_zticks(list(range(len(zticks))))
            ax.set_zticklabels(zticks)

        sm = plt.cm.ScalarMappable(cmap=(_cm.viridis if higher_is_better else _cm.viridis_r))
        sm.set_array(Mv)
        cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.08)
        cbar.set_label(metric_key)

        plt.tight_layout()
        plt.savefig(session_dir / f"{metric_key}_scatter3d_{kx}_{ky}_{kz}.png")
        plt.close()
        return

def _plot_impulse_heatmap_from_spectrum(
    dbg: Dict[str, Any],
    neuron_indices: np.ndarray,
    save_path: Path,
    title: str,
    input_spectrum_col: np.ndarray | None = None,
    input_col_label: str = "input@t0",
    log_power: bool = True,
    clip_percentiles: Tuple[float, float] = (5.0, 95.0),
    eps: float = 1e-12,
) -> None:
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

    lo, hi = float(clip_percentiles[0]), float(clip_percentiles[1])
    lo = max(0.0, min(lo, 100.0))
    hi = max(0.0, min(hi, 100.0))
    if hi <= lo:
        lo, hi = 5.0, 95.0
    vmin = float(np.nanpercentile(M_show, lo))
    vmax = float(np.nanpercentile(M_show, hi))

    plt.figure(figsize=(11, 4), dpi=160)
    im = plt.imshow(M_show, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    plt.colorbar(im, fraction=0.03, pad=0.02, label=cbar_label)
    if add_input:
        plt.xlabel(f"t (0={input_col_label}, then loop steps)")
    else:
        plt.xlabel("t (impulse step)")
    plt.ylabel("Neuron (frequency grid) index")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _plot_kernel_mag_phase(kernel: np.ndarray, save_path: Path, title: str = "") -> None:
    k = np.asarray(kernel).ravel().astype(np.complex64)
    mag = np.abs(k)
    phase = np.angle(k)
    x = np.arange(len(k))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=160, sharex=True)
    ax1.bar(x, mag, width=0.8, color="tab:blue", alpha=0.9)
    ax1.set_ylabel("|h[k]|")
    ax1.grid(True, alpha=0.35)

    ax2.plot(x, phase, "o-", linewidth=1.4, color="tab:orange")
    ax2.set_ylabel("∠h[k] (rad)")
    ax2.set_xlabel("k")
    ax2.grid(True, alpha=0.35)

    fig.suptitle(title or "Conv Kernel (magnitude / phase)")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return float("nan")
    x = x - np.mean(x)
    y = y - np.mean(y)
    den = (np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y))) + 1e-12
    return float(np.sum(x * y) / den)


def _spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return float("nan")

    def _rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
        sorted_a = a[order]
        i = 0
        while i < a.size:
            j = i
            while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
                j += 1
            if j > i:
                mean_rank = np.mean(ranks[order[i : j + 1]])
                ranks[order[i : j + 1]] = mean_rank
            i = j + 1
        return ranks

    return _pearsonr(_rankdata(x), _rankdata(y))


def plot_ser_vs_metric_scatter(
    session_dir: Path,
    all_metrics: List[Dict[str, Any]],
    metric_key: str,
    save_name: str | None = None,
) -> None:
    pts = []
    for m in all_metrics:
        if not isinstance(m, dict) or "error" in m:
            continue
        ser = m.get("ser", None)
        val = m.get(metric_key, None)
        if ser is None or val is None:
            continue
        pts.append((float(val), float(ser)))
    if len(pts) < 3:
        return

    x = np.asarray([p[0] for p in pts], dtype=np.float64)
    y = np.asarray([p[1] for p in pts], dtype=np.float64)
    pr = _pearsonr(x, y)
    sr = _spearmanr(x, y)

    plt.figure(figsize=(8.5, 5.5), dpi=150)
    plt.scatter(x, y, s=40, alpha=0.85)
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel(metric_key)
    plt.ylabel("SER (log)")
    plt.title(f"SER vs {metric_key} | Pearson={pr:.3f}, Spearman={sr:.3f}")
    plt.tight_layout()
    out = save_name or f"ser_vs_{metric_key}_scatter.png"
    plt.savefig(session_dir / out)
    plt.close()


def _toeplitz_sigma_max_from_kernel(h: np.ndarray, N_sys: int) -> float:
    """
    用 UnifiedRCNN 初始化同款 Toeplitz 构造方式，估计线性耦合的最大奇异值 sigma_max。
    这和 leak_rate 无关；它描述的是“卷积耦合算子”的增益上界。
    """
    h = np.asarray(h).astype(np.complex64).ravel()
    K = int(h.shape[0])
    k_center = K // 2
    T = np.zeros((N_sys, N_sys), dtype=np.complex64)
    for i in range(N_sys):
        for j in range(N_sys):
            idx = k_center + (i - j)
            if 0 <= idx < K:
                T[i, j] = h[idx]
    try:
        s = np.linalg.svd(T, compute_uv=False)
        return float(np.max(s))
    except Exception:
        return float(np.linalg.norm(T))


def run_one_rc(p_in: Dict[str, Any], run_dir: Path, device: torch.device) -> Dict[str, Any]:
    """
    单次 RC 评估：
    - 初始化 kernel(按 p_in.kernel_init)
    - 冻结 conv_kernel
    - impulse:提取 v_tau -> 二阶有效秩
    - random drive(可选):MC + 状态有效秩（读出层岭回归）
    """
    p = build_physical_grid_and_masks(p_in)

    model = UnifiedRCNN(p).to(device)
    model.eval()
    # 锁死物理层：不训练卷积核
    model.conv_kernel.requires_grad = False

    # 保存 kernel
    init_kernel = model.get_conv_kernel().detach().cpu().numpy()
    np.save(run_dir / "init_kernel_complex.npy", init_kernel)
    try:
        _plot_kernel_mag_phase(init_kernel, save_path=run_dir / "init_kernel_mag_phase.png", title="Init conv_kernel")
    except Exception:
        pass

    # ------- impulse response (center frequency pulse) -------
    max_delay = int(p.get("rc_max_delay", 10))
    L_imp = int(p.get("impulse_len", max_delay + 5))
    u_imp = torch.zeros(L_imp, int(p.get("window_size", 1)), device=device, dtype=torch.float32)
    u_imp[0, :] = 1.0

    # 为了拿到全频谱复数态，打开 debug_save_full_spectrum_over_time
    p_dbg = dict(p)
    p_dbg["debug_save_full_spectrum_over_time"] = True
    p_dbg["debug_save_last_spectrum"] = True
    model_dbg = UnifiedRCNN(p_dbg).to(device)
    model_dbg.eval()
    model_dbg.conv_kernel.data = model.get_conv_kernel().data.clone()
    model_dbg.conv_kernel.requires_grad = False

    with torch.no_grad():
        _states_imp, dbg_imp = model_dbg.get_states(u_imp, washout_len=0, debug=True)
        # 注入态（用于 t=0 的单脉冲可视化）：对第一个 window 生成 A_input，再 FFT 回频域
        A_input0 = model_dbg._inject_input(u_imp[0, :], debug_ctx=None)
        A_w_in0 = torch.fft.fftshift(torch.fft.fft(A_input0, norm="ortho")).detach().cpu().numpy()

    v_list: List[torch.Tensor] = []
    spec = None if not isinstance(dbg_imp, dict) else dbg_imp.get("spectrum_over_time", None)
    if spec is not None and len(spec) > 0:
        k_take = min(max_delay, len(spec))
        ni = model_dbg.neuron_indices.detach().cpu()
        for k in range(k_take):
            full = torch.from_numpy(np.asarray(spec[k])).to(device)
            v_list.append(full[ni])

    rank2 = second_order_effective_rank_from_impulse_modes(v_list) if len(v_list) > 0 else 0.0

    # 画一个 impulse 传播热力图（可视化 v_tau 能量怎么在频率晶格里扩散）
    try:
        _plot_impulse_heatmap_from_spectrum(
            dbg=dbg_imp if isinstance(dbg_imp, dict) else {},
            neuron_indices=np.asarray(p["neuron_indices"], dtype=int),
            save_path=run_dir / "impulse_neuron_power_heatmap.png",
            title=f"Impulse Lattice Flow | K={p.get('conv_kernel_size')} | N={p.get('N_virtual_neurons')}",
            input_spectrum_col=A_w_in0,
            input_col_label="injection",
            clip_percentiles=tuple(p.get("heatmap_clip_percentiles", (5.0, 95.0))),
        )
    except Exception:
        pass

    # ------- random drive for RC metrics (optional) -------
    do_random_drive = bool(p.get("rc_do_random_drive", True))
    rank_state = None
    mc_total = None
    mc_profile = None

    if do_random_drive:
        washout_len = int(p.get("washout_len", 50))
        train_len = int(p.get("train_len", 500))
        test_len = int(p.get("rc_test_len", 500))

        # 为了 MC 对齐，washout 必须 >= max_delay
        if washout_len < max_delay:
            washout_len = max_delay

        L = washout_len + train_len + test_len + 1
        u_rand = (2.0 * torch.rand(L, 1, device=device) - 1.0).float()

        # 我们需要两套表征：
        # - Post-PD: |A_w|^2 (更像“平方检波后的 PD 输出”，且这里不走 BN，保持物理量尺度)
        # - Pre-PD : 复场 A_w (如果你能做相干检测拿到 I/Q，则特征可用 [Re,Im] 拼接)
        p_met = dict(p)
        p_met["debug_save_neuron_complex_over_time"] = True
        p_met["debug_save_neuron_power_over_time"] = False
        model_met = UnifiedRCNN(p_met).to(device)
        model_met.eval()
        model_met.conv_kernel.data = model.get_conv_kernel().data.clone()
        model_met.conv_kernel.requires_grad = False

        with torch.no_grad():
            states_post_pd, dbg_met = model_met._run_reservoir_physics(u_rand, washout_len=washout_len, debug=True)

        # Post-PD: [train_len+test_len, N]
        rank_state_post_pd = calc_effective_rank(states_post_pd[:train_len])
        mc_total_post_pd, mc_profile_post_pd = calc_memory_capacity(
            states=states_post_pd,
            raw_u=u_rand,
            washout_len=washout_len,
            train_len=train_len,
            test_len=test_len,
            max_delay=max_delay,
            ridge_lambda=float(p.get("ridge_lambda", 1e-4)),
        )
        np.save(run_dir / "mc_profile_post_pd.npy", np.asarray(mc_profile_post_pd, dtype=np.float64))

        # Pre-PD (I/Q): [train_len+test_len, 2N]
        rank_state_pre_pd = None
        mc_total_pre_pd = None
        mc_profile_pre_pd = None
        try:
            c_list = None if not isinstance(dbg_met, dict) else dbg_met.get("neuron_complex_over_time", None)
            if c_list is not None and len(c_list) >= (train_len + test_len):
                C = torch.from_numpy(np.asarray(c_list[: train_len + test_len])).to(device)  # complex64/128
                X_pre = torch.cat([C.real, C.imag], dim=1).to(torch.float32)
                rank_state_pre_pd = calc_effective_rank(X_pre[:train_len])
                mc_total_pre_pd, mc_profile_pre_pd = calc_memory_capacity(
                    states=X_pre,
                    raw_u=u_rand,
                    washout_len=washout_len,
                    train_len=train_len,
                    test_len=test_len,
                    max_delay=max_delay,
                    ridge_lambda=float(p.get("ridge_lambda", 1e-4)),
                )
                np.save(run_dir / "mc_profile_pre_pd.npy", np.asarray(mc_profile_pre_pd, dtype=np.float64))
        except Exception:
            pass

        # 兼容旧字段：默认把 post-PD 作为主口径
        rank_state = rank_state_post_pd
        mc_total = mc_total_post_pd
        mc_profile = mc_profile_post_pd

    # ------- PAM4 equalization task (fixed reservoir, ridge readout only) -------
    do_pam4 = bool(p.get("rc_do_pam4_task", True))
    ser = None
    if do_pam4:
        pam4_len = int(p.get("pam4_data_len", 12000))
        pam4_snr = float(p.get("pam4_snr_dB", 20.0))
        pam4_bias = float(p.get("pam4_input_bias", 3.0))
        pam4_delay = int(p.get("pam4_decision_delay", int(p.get("decision_delay", 2))))
        pam4_washout = int(p.get("pam4_washout_len", 320))
        pam4_train_len = int(p.get("pam4_train_len", 5000))
        ridge_lam = float(p.get("pam4_ridge_lambda", float(p.get("ridge_lambda", 1e-5))))

        # 1) data
        u_raw, y_cont = generate_pam4_data(num_symbols=pam4_len, samples_per_symbol=1, snr_dB=pam4_snr)
        u_raw = u_raw + pam4_bias
        pam_levels, level_to_idx = pam4_levels_and_mapping()
        y_idx = np.vectorize(level_to_idx.get)(y_cont).astype(np.int64)

        # 2) align (decision_delay + window_size)
        p_task = dict(p)
        p_task["task"] = "pam4"
        p_task["data_len"] = pam4_len
        p_task["decision_delay"] = pam4_delay
        X_np, y_np = prepare_supervised_dataset(p_task, raw_u=u_raw, raw_target_idx=y_idx)
        X = torch.from_numpy(X_np).float().to(device)
        y = torch.from_numpy(y_np).long().to(device)

        # 3) run reservoir once (fixed kernel)
        if X.shape[0] <= pam4_washout + pam4_train_len + 1:
            raise ValueError(
                f"PAM4 data shortage: valid={X.shape[0]}, need>{pam4_washout + pam4_train_len + 1}. Increase pam4_data_len or reduce pam4_washout_len/pam4_train_len."
            )

        model.eval()
        with torch.no_grad():
            states_all = model.get_states(X, washout_len=pam4_washout, debug=False)  # ~identity BN in eval

        states_train = states_all[:pam4_train_len, :]
        states_test = states_all[pam4_train_len:, :]
        y_train = y[:pam4_train_len]
        y_test = y[pam4_train_len:].detach().cpu().numpy().astype(int)

        # 4) ridge readout (level regression) -> quantize -> SER
        pam_levels_t = torch.tensor(pam_levels, device=device, dtype=torch.float32)
        y_levels = pam_levels_t[y_train].unsqueeze(1)  # [T,1]
        ones_tr = torch.ones(states_train.shape[0], 1, device=device, dtype=states_train.dtype)
        ones_te = torch.ones(states_test.shape[0], 1, device=device, dtype=states_test.dtype)
        Xtr = torch.cat([states_train, ones_tr], dim=1)
        Xte = torch.cat([states_test, ones_te], dim=1)
        W = ridge_closed_form(Xtr, y_levels, ridge_lam)
        pred_levels = (Xte @ W).squeeze(1).detach().cpu().numpy()
        pred_idx = quantize_to_pam4_indices(pred_levels)

        Lmin = min(len(pred_idx), len(y_test))
        ser = float(np.mean(pred_idx[:Lmin] != y_test[:Lmin]))

        # save minimal artifacts for auditing
        np.save(run_dir / "pam4_pred_levels.npy", pred_levels.astype(np.float64))
        np.save(run_dir / "pam4_pred_classes.npy", pred_idx.astype(np.int64))
        np.save(run_dir / "pam4_true_classes.npy", y_test.astype(np.int64))
        cm = try_confusion_matrix(y_test[:Lmin], pred_idx[:Lmin])
        if cm is None:
            cm = _confusion_matrix_fallback_4(y_test[:Lmin], pred_idx[:Lmin], num_classes=4)
        np.save(run_dir / "pam4_confusion_matrix.npy", cm)
        # 画混淆矩阵（每个 run 一张图）
        try:
            plot_confusion_matrix(
                cm,
                ser=ser,
                save_path=run_dir / "pam4_confusion_matrix.png",
                class_names=["-3", "-1", "+1", "+3"],
            )
        except Exception:
            pass

    # ------- kernel linear gain (Toeplitz sigma_max) -------
    sigma_max = _toeplitz_sigma_max_from_kernel(init_kernel, N_sys=int(p.get("N_virtual_neurons", 64)))

    # 备注：rank_state_eff/mc_total 默认指 post-PD（功率）口径，另外补充 pre-PD(I/Q) 口径
    metrics: Dict[str, Any] = {
        "rank2_eff": float(rank2),
        "rank_state_eff": None if rank_state is None else float(rank_state),  # post-PD 默认口径
        "mc_total": None if mc_total is None else float(mc_total),  # post-PD 默认口径
        "ser": None if ser is None else float(ser),
        "kernel_sigma_max_toeplitz": float(sigma_max),
    }
    # 如果 random-drive 部分算出了两套口径，会在局部变量里留着
    if do_random_drive:
        # 这些名字在上面 random-drive 分支里定义；没定义就忽略
        try:
            metrics["rank_state_eff_post_pd"] = float(rank_state_post_pd)  # type: ignore[name-defined]
            metrics["mc_total_post_pd"] = float(mc_total_post_pd)  # type: ignore[name-defined]
        except Exception:
            pass
        try:
            metrics["rank_state_eff_pre_pd_iq"] = None if rank_state_pre_pd is None else float(rank_state_pre_pd)  # type: ignore[name-defined]
            metrics["mc_total_pre_pd_iq"] = None if mc_total_pre_pd is None else float(mc_total_pre_pd)  # type: ignore[name-defined]
        except Exception:
            pass

    # 落盘
    save_json(run_dir / "params.json", p)
    save_json(run_dir / "metrics.json", metrics)
    return metrics | {"run_dir": str(run_dir)}


def main() -> None:
    base_seed = 42
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- base params (尽量保持 unified 风格) ----------------
    base_p: Dict[str, Any] = {
        "task": "narma10",  # RC 指标不需要分类；这里只是让 UnifiedRCNN 的 readout 维度=1（不会用于训练）

        # 物理网格
        "N_points": 2**10,
        "N_virtual_neurons": 64,
        "f_mod": 10e9,
        "f_mod_index_step": 10,
        "beta2_loop_total": 1e-25,

        # 注入：中心频率脉冲
        "injection_mode": "center",
        "boundary_mode": "linear",
        "window_size": 1,
        "input_scaling": 1,
        "leak_rate": 0.95,

        # kernel
        "conv_kernel_size": 11,
        "kernel_l1_normalize": False,  # svd init 通常不需要
        "kernel_init": {
            "type": "svd_toeplitz",
            "target_rho": 0.96,
            "delay_slope": 2.0,
            "random_phase_scale": 0.02,
            "n_fft": 2048,
        },

        # RC metrics
        "rc_max_delay": 20,
        "impulse_len": 20,
        "rc_do_random_drive": True,
        "rc_test_len": 600,
        "washout_len": 50,
        "train_len": 600,
        "ridge_lambda": 1e-4,

        # heatmap contrast
        "heatmap_clip_percentiles": (5.0, 95.0),

        # ---------------- PAM4 task (fixed reservoir, ridge readout) ----------------
        "rc_do_pam4_task": True,
        "pam4_data_len": 12000,
        "pam4_snr_dB": 20.0,
        "pam4_input_bias": 3.0,
        "pam4_decision_delay": 2,
        "pam4_washout_len": 320,
        "pam4_train_len": 5000,
        "pam4_ridge_lambda": 1e-5,
    }

    # ---------------- search space ----------------
    do_search = True
    search_space: Dict[str, List[Any]] = {
        "kernel_init.delay_slope": list(np.linspace(0.0, 3.0, 13)),
        "kernel_init.target_rho": [0.92],
        "kernel_init.random_phase_scale": [0.0],
        # 你想要的话也可以扫这些：
        # "conv_kernel_size": [7, 11, 15],
        # "leak_rate": [0.7, 0.85, 0.95],
        # "boundary_mode": ["linear", "circular"],
    }

    # ---------------- output dirs ----------------
    results_root = ensure_dir(Path("IQ_RCNN") / "IQ_results_RC")
    session_dir = ensure_dir(results_root / now_run_id("search"))
    save_json(session_dir / "base_params.json", base_p)
    save_json(session_dir / "search_space.json", search_space)

    set_global_seed(base_seed)

    configs = list(iter_grid(search_space)) if do_search else [dict()]
    all_metrics: List[Dict[str, Any]] = []

    for i, cfg in enumerate(configs):
        # 固定 seed：保证不同 kernel 初始化对比时不受其它随机因素影响
        set_global_seed(base_seed)

        p_run = copy.deepcopy(base_p)
        for k, v in cfg.items():
            set_nested(p_run, k, v)

        run_dir = ensure_dir(session_dir / f"run_{i:04d}")
        save_json(run_dir / "run_overrides.json", cfg)

        try:
            m = run_one_rc(p_run, run_dir=run_dir, device=device)
        except Exception as e:
            m = {"error": str(e), "run_dir": str(run_dir)}
            save_json(run_dir / "error.json", m)
        all_metrics.append(m)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_json(session_dir / "all_metrics.json", all_metrics)

    # ---------------- summary csv ----------------
    rows: List[Dict[str, Any]] = []
    fieldnames = [
        "run_index",
        "error",
        "kernel_init.delay_slope",
        "kernel_init.target_rho",
        "kernel_init.random_phase_scale",
        "conv_kernel_size",
        "N_virtual_neurons",
        "leak_rate",
        "rank2_eff",
        "rank_state_eff",
        "rank_state_eff_post_pd",
        "rank_state_eff_pre_pd_iq",
        "mc_total",
        "mc_total_post_pd",
        "mc_total_pre_pd_iq",
        "ser",
        "kernel_sigma_max_toeplitz",
        "run_dir",
    ]

    for i, m in enumerate(all_metrics):
        row: Dict[str, Any] = {"run_index": i, "run_dir": m.get("run_dir")}
        if "error" in m:
            row["error"] = m.get("error")
            rows.append(row)
            continue

        run_dir = Path(str(m.get("run_dir")))
        params_path = run_dir / "params.json"
        if params_path.exists():
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            flat = flatten_dict(params)
            for k in fieldnames:
                if k in ("run_index", "error", "rank2_eff", "rank_state_eff", "mc_total", "kernel_sigma_max_toeplitz", "run_dir"):
                    continue
                if k in flat:
                    row[k] = flat[k]

        # metrics from dict
        row["rank2_eff"] = m.get("rank2_eff")
        row["rank_state_eff"] = m.get("rank_state_eff")
        row["rank_state_eff_post_pd"] = m.get("rank_state_eff_post_pd")
        row["rank_state_eff_pre_pd_iq"] = m.get("rank_state_eff_pre_pd_iq")
        row["mc_total"] = m.get("mc_total")
        row["mc_total_post_pd"] = m.get("mc_total_post_pd")
        row["mc_total_pre_pd_iq"] = m.get("mc_total_pre_pd_iq")
        row["ser"] = m.get("ser")
        row["kernel_sigma_max_toeplitz"] = m.get("kernel_sigma_max_toeplitz")
        rows.append(row)

    write_csv(session_dir / "results_summary.csv", rows, fieldnames=fieldnames)

    # ---------------- visualize RC metrics vs hyperparams ----------------
    varying_keys = [k for k, vals in search_space.items() if isinstance(vals, list) and len(vals) > 1]
    varying_keys = list(varying_keys)[:3]  # 只画 1/2/3 维；>3 维先截断，避免误导
    try:
        if len(varying_keys) > 0:
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="rank2_eff",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="rank_state_eff",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="rank_state_eff_post_pd",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="rank_state_eff_pre_pd_iq",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="mc_total",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="mc_total_post_pd",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="mc_total_pre_pd_iq",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=True,
            )
            # SER：越小越好
            plot_metric_vs_hparams_rc(
                session_dir=session_dir,
                metric_key="ser",
                varying_keys=varying_keys,
                all_metrics=all_metrics,
                higher_is_better=False,
            )
    except Exception as e:
        save_json(session_dir / "rc_metric_vs_hparams_error.json", {"error": str(e), "varying_keys": varying_keys})

    # ---------------- correlation: SER vs RC metrics ----------------
    try:
        plot_ser_vs_metric_scatter(session_dir, all_metrics, metric_key="rank2_eff")
        plot_ser_vs_metric_scatter(session_dir, all_metrics, metric_key="rank_state_eff_post_pd")
        plot_ser_vs_metric_scatter(session_dir, all_metrics, metric_key="rank_state_eff_pre_pd_iq")
        plot_ser_vs_metric_scatter(session_dir, all_metrics, metric_key="mc_total_post_pd")
        plot_ser_vs_metric_scatter(session_dir, all_metrics, metric_key="mc_total_pre_pd_iq")
    except Exception as e:
        save_json(session_dir / "ser_vs_metrics_scatter_error.json", {"error": str(e)})

    # ---------------- best.json (默认按 rank2_eff 最大) ----------------
    best = None
    best_val = -1.0
    for m in all_metrics:
        if "error" in m:
            continue
        v = m.get("rank2_eff", None)
        if v is None:
            continue
        if float(v) > best_val:
            best_val = float(v)
            best = m
    save_json(session_dir / "best.json", {"criterion": "max_rank2_eff", "best_metrics": best})

    print(f"[Done] Results saved to: {session_dir}")


if __name__ == "__main__":
    main()

