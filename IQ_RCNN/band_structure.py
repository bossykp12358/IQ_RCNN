"""
band_structure.py

把“频率合成维度的卷积核(平移不变耦合)”映射成 1D 晶格模型的能带/色散可视化。

核心假设（与你的物理直觉一致）：
- 一个站点/一个轨道（single-band）的一维晶格；
- 耦合是 Toeplitz / 平移不变：H_{n,n+m} = J_m
- 对周期边界/无限长晶格，Bloch 本征值：
    E(k) = sum_m J_m * exp(i k m)

注意：
- 你的卷积核通常是复数且不一定满足 Hermitian (J_-m = conj(J_m))，
  所以 E(k) 可能是复数。我们会同时画 Re/Im。
- 你提到“要除以 i”：常见约定是演化算子 U = exp(-i H Δt)，
  若你的线性耦合算子更接近 “-iH” 的离散实现，则可取 H = (-1j) * J。
  这里用 `hamiltonian_factor` 控制该约定，默认 -1j（对应“除以 i”）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Literal

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


@dataclass
class BandResult:
    k: np.ndarray               # (Nk,)
    E: np.ndarray               # (Nk,) complex
    J: Dict[int, complex]       # hopping dictionary: m -> J_m
    hamiltonian_factor: complex


def kernel_to_hoppings(kernel: np.ndarray) -> Dict[int, complex]:
    """
    kernel[k] 以中心对齐（idx = arange(K) - K//2）映射到 hopping J_m:
      m = idx[i]  (m=0 是在位能；m=±1 是最近邻跳跃；...)
    """
    k = np.asarray(kernel).ravel().astype(np.complex128)
    K = int(k.shape[0])
    idx = np.arange(K) - (K // 2)
    J: Dict[int, complex] = {}
    for i, m in enumerate(idx):
        J[int(m)] = complex(k[i])
    return J


def bloch_symbol_from_hoppings(
    J: Dict[int, complex],
    Nk: int = 512,
    k_range: Tuple[float, float] = (-np.pi, np.pi),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Toeplitz/卷积算子的 Bloch 符号：
      U(k) = sum_m J_m * exp(i k m)

    若你的“卷积一步”本身就是离散时间演化算子 U，则应基于 U(k) 取对数得到准能带。
    """
    k0, k1 = float(k_range[0]), float(k_range[1])
    k = np.linspace(k0, k1, int(Nk), endpoint=True, dtype=np.float64)
    U = np.zeros_like(k, dtype=np.complex128)
    for m, Jm in J.items():
        U += complex(Jm) * np.exp(1j * k * float(m))
    return k, U


def bloch_dispersion_from_hoppings(
    J: Dict[int, complex],
    Nk: int = 512,
    k_range: Tuple[float, float] = (-np.pi, np.pi),
    hamiltonian_factor: complex = -1j,
) -> BandResult:
    k0, k1 = float(k_range[0]), float(k_range[1])
    k = np.linspace(k0, k1, int(Nk), endpoint=True, dtype=np.float64)
    E = np.zeros_like(k, dtype=np.complex128)
    for m, Jm in J.items():
        E += (hamiltonian_factor * Jm) * np.exp(1j * k * float(m))
    return BandResult(k=k, E=E, J=J, hamiltonian_factor=hamiltonian_factor)


def floquet_quasienergy_from_symbol(
    U: np.ndarray,
    unwrap_phase: bool = True,
) -> np.ndarray:
    """
    从单步算子符号 U(k) 得到准能带 H(k)：
      H(k) = i * log(U(k))   （Δt=1 约定）

    unwrap_phase=True 会对 arg(U) 做 unwrap，使“单向 shift”呈现线性 k 依赖（固定群速度）。
    """
    U = np.asarray(U).astype(np.complex128)
    mag = np.abs(U)
    ang = np.angle(U)
    if unwrap_phase:
        ang = np.unwrap(ang)
    logU = np.log(mag + 1e-18) + 1j * ang
    return (1j * logU).astype(np.complex128)


def plot_band(
    kernel: np.ndarray,
    save_path: Path,
    title: str = "",
    Nk: int = 512,
    hamiltonian_factor: complex = -1j,
    method: Literal["linear", "logU"] = "logU",
    show_imag: bool = True,
    show_complex_plane: bool = True,
    equal_aspect_complex_plane: bool = True,
    u_mag_mode: Literal["abs", "relative"] = "relative",
) -> None:
    """
    输出：
    - save_path: 复能带 E(k) 的 Re/Im 曲线（以及可选的复平面轨迹）
    """
    J = kernel_to_hoppings(kernel)
    k, U = bloch_symbol_from_hoppings(J, Nk=Nk)
    if method == "linear":
        res = bloch_dispersion_from_hoppings(J, Nk=Nk, hamiltonian_factor=hamiltonian_factor)
    else:
        E = floquet_quasienergy_from_symbol(U, unwrap_phase=True)
        res = BandResult(k=k, E=E, J=J, hamiltonian_factor=1j)

    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Re/Im vs k
    fig, ax = plt.subplots(1, 1, figsize=(9.5, 4.6), dpi=150)
    ax.plot(res.k, res.E.real, lw=2.2, label="Re(E)")
    if show_imag:
        ax.plot(res.k, res.E.imag, lw=2.0, ls="--", label="Im(E)")
    ax.grid(True, alpha=0.35)
    ax.set_xlabel("k (rad)")
    ax.set_ylabel("E(k)")
    # 关闭 offset（避免 1e-8 + 0.96 这种误导性标注）
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ttl = title or "Band structure from kernel"
    if method == "linear":
        ttl += f" | linear: H = ({hamiltonian_factor}) * J"
    else:
        ttl += " | Floquet: H = i*log(U(k))"
    ax.set_title(ttl)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)

    # 2) complex plane trajectory
    if show_complex_plane:
        fig2, ax2 = plt.subplots(1, 1, figsize=(5.4, 5.4), dpi=150)
        ax2.plot(res.E.real, res.E.imag, lw=1.8)
        ax2.scatter([res.E.real[0]], [res.E.imag[0]], c="red", s=35, label="k start")
        ax2.grid(True, alpha=0.35)
        ax2.set_xlabel("Re(E)")
        ax2.set_ylabel("Im(E)")
        ax2.set_title((title or "Band in complex plane") + " (E(k))")
        ax2.legend()
        # 复平面强制等比例坐标（避免轴尺度不一致导致轨迹形状误判）
        if equal_aspect_complex_plane:
            ax2.set_aspect("equal", adjustable="box")
            xr = float(np.max(res.E.real) - np.min(res.E.real) + 1e-18)
            yr = float(np.max(res.E.imag) - np.min(res.E.imag) + 1e-18)
            r = 0.5 * max(xr, yr)
            cx = 0.5 * float(np.max(res.E.real) + np.min(res.E.real))
            cy = 0.5 * float(np.max(res.E.imag) + np.min(res.E.imag))
            ax2.set_xlim(cx - r, cx + r)
            ax2.set_ylim(cy - r, cy + r)
        fig2.tight_layout()
        fig2.savefig(save_path.with_name(save_path.stem + "_complex_plane.png"))
        plt.close(fig2)

    # 当采用 logU 时，同时保存 U(k) 的幅相，便于你判断是否接近“纯相位因子 e^{-ik}”
    if method == "logU":
        fig3, (axm, axp) = plt.subplots(2, 1, figsize=(9.5, 5.8), dpi=150, sharex=True)
        mag = np.abs(U)
        if u_mag_mode == "relative":
            mag_ref = float(np.mean(mag)) + 1e-18
            mag_show = (mag / mag_ref) - 1.0
            axm.plot(k, mag_show, lw=2.0)
            axm.set_ylabel("|U|/mean(|U|) - 1")
        else:
            axm.plot(k, mag, lw=2.0)
            axm.set_ylabel("|U(k)|")
        axm.grid(True, alpha=0.35)
        axm.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ph = np.unwrap(np.angle(U))
        axp.plot(k, ph, lw=2.0)
        axp.set_ylabel("unwrap(arg U(k))")
        axp.set_xlabel("k (rad)")
        axp.grid(True, alpha=0.35)
        axp.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        fig3.suptitle((title or "U(k) symbol") + " | U(k)=Σ J_m e^{ikm}")
        fig3.tight_layout()
        fig3.savefig(save_path.with_name(save_path.stem + "_U_symbol.png"))
        plt.close(fig3)


def summarize_hoppings(kernel: np.ndarray, save_path: Path) -> None:
    """
    把在位能/跳跃项打印到 json，便于你对照“左右耦合/在位能”的物理解释。
    """
    J = kernel_to_hoppings(kernel)
    out = {str(m): {"real": float(np.real(v)), "imag": float(np.imag(v))} for m, v in sorted(J.items(), key=lambda kv: kv[0])}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


