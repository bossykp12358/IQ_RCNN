"""
iq_unified_model.py(统一版模型)

这个文件实现一个“统一物理模型” UnifiedRCNN,用来替代旧工程中:
- iq_model.py(center/masked 注入)
- iq_model_pm.py(pm_nonlinear 注入)
- iq_model_pm_svd.py(SVD 初始化 + 非循环边界)

统一的好处:
- main 只需要改 `p` 里的参数,就能切换不同模式,不必换脚本/换模型文件
- 超参搜索时可以把 injection_mode/boundary_mode/kernel_init 等一起纳入 search_space

## 推荐用户修改位置(一般不改这个文件)
你最常改的是 `iq_unified_main.py` 里的 `base_p`:
- injection_mode: 'center' | 'masked' | 'pm_nonlinear'
- boundary_mode: 'circular' | 'linear'
- kernel_init: {'type': 'random'/'svd_toeplitz', 'target_rho', 'delay_slope', ...}
只有当你要改“物理方程/注入方式/卷积实现细节”时,才建议修改本文件。
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional


class UnifiedRCNN(nn.Module):
    """
    统一版 RCNN 模型(不修改旧代码,独立新文件)。

    你可以把它理解为:“一个可配置的物理储备池(reservoir)+ 一个数字读出层(readout)”。

    ### 支持的模式
    - 注入模式 injection_mode:
      - 'center':仅把输入注入中心频点(最简单、最直观)
      - 'masked':输入经随机 mask 分散注入多个频点(传统 RC 的输入编码思路)
      - 'pm_nonlinear':相位调制注入 exp(j*m*sin(wt)),通过边带产生多频点激励(非线性注入)
    - 边界模式 boundary_mode:
      - 'circular':用 torch.roll 做循环移位(周期边界,“绕一圈”)
      - 'linear':用 _linear_shift 做线性移位(非循环边界,更贴近有限系统)
    - 初始化 kernel_init:
      - 'random':中心脉冲 + 小噪声(旧模型风格,训练更“自由”但可能不稳定)
      - 'svd_toeplitz':谱域设计 + Toeplitz + SVD 缩放到 target_rho(更稳、更接近临界稳定)

    ### p(参数字典)里最关键的字段(用户通常在 main 里改)
    - N_points, N_virtual_neurons, f_mod, f_mod_index_step, beta2_loop_total
    - conv_kernel_size, leak_rate, input_scaling
    - injection_mode, boundary_mode
    - kernel_init: {type, target_rho, delay_slope, random_phase_scale, n_fft}
    """

    def __init__(self, p: dict):
        super().__init__()
        self.p = dict(p)

        # ---------- basic ----------
        # 任务类型(决定 readout 输出维度 & loss)
        self.task = str(self.p.get("task", "pam4")).lower()
        self.is_classification = (self.task == "pam4")
        self.N_points = int(self.p["N_points"])
        self.N_neurons = int(self.p["N_virtual_neurons"])
        self.conv_size = int(self.p.get("conv_kernel_size", 7))
        # leak_rate 越接近 1,环路记忆越长；过大可能导致状态难以“忘记”旧信息
        self.leak_rate = float(self.p.get("leak_rate", 0.95))
        # input_scaling 在 PM 模式下等价于调制深度 m；在 center/masked 下等价于注入幅度缩放
        self.input_scaling = float(self.p.get("input_scaling", 1.0))
        self.injection_mode = str(self.p.get("injection_mode", "center")).lower()
        self.boundary_mode = str(self.p.get("boundary_mode", "circular")).lower()

        # ---------- kernel ----------
        # conv_kernel 是核心“物理可训练参数”:频域卷积核(复数)
        self.conv_kernel = nn.Parameter(torch.zeros(self.conv_size, dtype=torch.complex64))
        self._init_conv_kernel()

        # fixed loop gain (compat)
        self.register_buffer("G0_const", torch.tensor(1.0, dtype=torch.float32))

        # ---------- readout + norm ----------
        # readout:数字读出层(线性分类/回归)
        out_dim = 4 if self.is_classification else 1
        self.readout = nn.Linear(self.N_neurons, out_dim)
        # norm_layer:BatchNorm 用于稳定特征分布(比 LayerNorm 更保留样本间幅度差异)
        self.norm_layer = nn.BatchNorm1d(self.N_neurons)

        # ---------- buffers ----------
        # t/omega/neuron_indices 由 build_physical_grid_and_masks() 统一生成
        self.register_buffer("t", torch.from_numpy(np.asarray(self.p["t"], dtype=np.float32)).float())
        self.register_buffer("omega", torch.from_numpy(np.asarray(self.p["omega"], dtype=np.float64)).to(torch.complex64))
        self.register_buffer("neuron_indices", torch.from_numpy(np.asarray(self.p["neuron_indices"], dtype=np.int64)).long())

        # masks(masked 用)
        self.register_buffer(
            "input_mask_matrix",
            torch.from_numpy(np.asarray(self.p.get("input_mask_matrix"), dtype=np.float32)).float(),
        )
        self.register_buffer(
            "fixed_phase_mask",
            torch.from_numpy(np.asarray(self.p.get("fixed_phase_mask"), dtype=np.complex64)).to(torch.complex64),
        )

        beta2 = float(self.p.get("beta2_loop_total", 1e-26))
        dispersion_op = torch.exp(1j * beta2 / 2.0 * (self.omega ** 2))
        self.register_buffer("dispersion_op", dispersion_op.to(torch.complex64))

        # PM 模式 RF 载波
        if self.injection_mode == "pm_nonlinear":
            step = int(self.p["f_mod_index_step"])
            t_idx = torch.arange(self.N_points, dtype=torch.float32)
            # 关键:RF 波形频率用 step 对齐离散频域的频点间隔,保证边带落在 neuron_indices 的频点上
            rf_wave = torch.sin(2 * np.pi * step * t_idx / float(self.N_points))
            self.register_buffer("rf_wave", rf_wave)
        
        # PM 模式 或 强度掩膜模式 都需要 RF 载波
        if self.injection_mode in ["pm_nonlinear", "intensity_pm_mask"]: # <<<< 修改点 1
            step = int(self.p["f_mod_index_step"])
            t_idx = torch.arange(self.N_points, dtype=torch.float32)
            # 这里的 rf_wave 对应论文中的 PM1 驱动信号 sin(Omega * t)
            rf_wave = torch.sin(2 * np.pi * step * t_idx / float(self.N_points))
            self.register_buffer("rf_wave", rf_wave)
            
        # 新增：获取输入端 PM 的固定调制深度 (仅 intensity_pm_mask 模式使用)
        self.input_pm_mask_index = float(self.p.get("input_pm_mask_index", 3.0)) # <<<< 修改点 2
    # ------------------ init ------------------
    def _init_conv_kernel(self) -> None:
        # kernel_init 用嵌套 dict 配置,便于在 main 的 search_space 里用
        # "kernel_init.delay_slope" 这种 key 去扫初始化不对称性(线性相位斜率)
        kcfg = self.p.get("kernel_init", {}) if isinstance(self.p.get("kernel_init", {}), dict) else {}
        kind = str(kcfg.get("type", "random")).lower()

        if kind in ("svd", "svd_toeplitz", "toeplitz_svd"):
            target_rho = float(kcfg.get("target_rho", 0.96))
            delay_slope = float(kcfg.get("delay_slope", float(self.p.get("init_delay_slope", 1.5))))
            # 默认设为 0：用于“严格公平对比”，避免不同 run 因随机相位扰动产生额外差异
            random_phase_scale = float(kcfg.get("random_phase_scale", 0.0))
            n_fft = int(kcfg.get("n_fft", 2048))
            h = self._svd_toeplitz_init(
                N_sys=self.N_neurons,
                K=self.conv_size,
                target_rho=target_rho,
                delay_slope=delay_slope,
                random_phase_scale=random_phase_scale,
                n_fft=n_fft,
            )
            with torch.no_grad():
                self.conv_kernel.data = h.to(torch.complex64)
            return

        # random init (兼容旧模型的“中心脉冲 + 噪声”)
        # 说明:这种初始化更像“从接近单位脉冲开始”,让训练先学到相邻神经元耦合
        with torch.no_grad():
            mid = self.conv_size // 2
            init_real = torch.zeros(self.conv_size, dtype=torch.float32)
            init_real[mid] = 0.5
            init_real += 0.5 * torch.randn(self.conv_size)
            init_imag = 0.25 * torch.randn(self.conv_size)
            self.conv_kernel.data = torch.complex(init_real, init_imag).to(torch.complex64)

    @staticmethod
    def _svd_toeplitz_init(
        N_sys: int,
        K: int,
        target_rho: float,
        delay_slope: float,
        random_phase_scale: float,
        n_fft: int,
    ) -> torch.Tensor:
        """
        频域全通(Mag=1) + 线性相位(不对称) + 随机相位扰动
        -> IFFT -> 截取 K 点
        -> 构造 N_sys x N_sys Toeplitz(非循环边界)
        -> SVD 求 sigma_max -> 缩放到 target_rho

        直观意义:
        - Toeplitz 矩阵近似刻画“神经元之间的线性耦合”
        - target_rho 控制最大奇异值(等价于控制线性系统的增益/稳定性边缘)
        - delay_slope 控制核的非对称性(等价于引入群延迟/方向性记忆)
        """
        device = torch.device("cpu")
        mag = torch.ones(n_fft, dtype=torch.float32, device=device)
        k_idx = torch.arange(n_fft, dtype=torch.float32, device=device) - n_fft // 2
        omega = k_idx * (2 * np.pi / float(n_fft))
        linear_phase = -delay_slope * omega
        random_phase = torch.randn(n_fft, device=device) * random_phase_scale
        total_phase = linear_phase + random_phase
        H = mag * torch.exp(1j * total_phase)
        H = torch.fft.ifftshift(H)
        h_full = torch.fft.ifft(H)
        h_full = torch.fft.fftshift(h_full)

        center = n_fft // 2
        start = center - K // 2
        h_trunc = h_full[start : start + K].to(torch.complex64)

        # Toeplitz construction
        T = torch.zeros((N_sys, N_sys), dtype=torch.complex64)
        k_center = K // 2
        for i in range(N_sys):
            for j in range(N_sys):
                idx = k_center + (i - j)
                if 0 <= idx < K:
                    T[i, j] = h_trunc[idx]

        # sigma_max
        try:
            sigma_max = torch.linalg.svdvals(T)[0].item()
        except Exception:
            sigma_max = torch.norm(T).item()

        scale = (target_rho / sigma_max) if sigma_max > 1e-9 else 1.0
        return h_trunc * scale

    # ------------------ helpers ------------------
    @staticmethod
    def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
        if z.is_complex():
            return torch.complex(torch.nan_to_num(z.real), torch.nan_to_num(z.imag))
        return torch.nan_to_num(z)

    @staticmethod
    def _linear_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
        """
        线性移位(非循环边界):
        - 移出边界的部分丢弃
        - 空出来的部分补零

        为什么需要:
        - torch.roll 是“循环移位”,会把最右边卷到最左边(周期边界)
        - 有些物理系统更像有限长度/有限耦合,因此使用线性移位更合理
        """
        if shift == 0:
            return x
        N = x.shape[0]
        out = torch.zeros_like(x)
        if shift > 0:
            if shift < N:
                out[shift:] = x[:-shift]
        else:
            s = abs(shift)
            if s < N:
                out[:-s] = x[s:]
        return out

    def get_conv_kernel(self) -> torch.Tensor:
        return self.conv_kernel

    def get_G0_dB(self) -> torch.Tensor:
        return self.G0_const

    # ------------------ core physics ------------------
    def _inject_input(self, current_window: torch.Tensor, debug_ctx: Optional[dict]):
        """
        返回 A_input (time domain complex), 并在 debug_ctx 中记录 projected_inputs.

        三种注入模式说明:
        - pm_nonlinear:相位调制注入,E(t)=exp(j*m*sin(wt)),通过边带把能量撒到多个频点
        - center:仅把输入注入中心频点(最简单)
        - masked:把输入经 mask 分散到多个 neuron_indices(更像传统 RC 输入编码)

        用户怎么调:
        - 主要调 p['injection_mode'] 与 p['input_scaling']
        - pm_nonlinear 下 input_scaling 相当于调制深度 m,存在“过小无非线性/过大混叠”的最佳区间
        """
        device = self.conv_kernel.device

        # ==========================================================
        # 注入信号能量归一化（可选）
        # 你提出的需求：希望“注入信号的能量归一”，避免因为 N_points=1024 导致
        # sum(|A_in|^2) 自然是 O(1024) 的量级，从而让能量曲线看起来“很大”。
        #
        # 说明：
        # - 这里做的是：把 A_input 缩放到满足 sum(|A_input|^2) = target
        # - 默认关闭（为了兼容旧实验尺度）；你可以在 main 的 base_p 里打开：
        #     p["input_energy_normalize"] = True
        #     p["input_energy_target"] = 1.0
        #
        # 注意：
        # - 这会改变“绝对幅度尺度”，但不会改变频谱形状（只是整体缩放）。
        # - 如果你想保留“输入幅度随 u 变化”的物理意义，请谨慎对 center/masked 模式使用。
        # ==========================================================
        do_in_norm = bool(self.p.get("input_energy_normalize", False))
        in_target = float(self.p.get("input_energy_target", 1.0))

        def _maybe_normalize_energy(A_in: torch.Tensor) -> torch.Tensor:
            if (not do_in_norm) or (in_target <= 0.0):
                return A_in
            # 用 sum(|A|^2) 作为“总能量”定义；避免除零
            e = torch.sum(torch.abs(A_in) ** 2).clamp(min=1e-12)
            scale = torch.sqrt(torch.tensor(in_target, device=A_in.device, dtype=torch.float32) / e.real.to(torch.float32))
            return A_in * scale.to(A_in.dtype)

        if self.injection_mode == "pm_nonlinear":
            u_val = current_window.mean()
            m_t = self.input_scaling * u_val
            phase_mod_signal = torch.exp(1j * m_t * self.rf_wave)
            A_w = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm="ortho"))
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w), norm="ortho")
            if debug_ctx is not None:
                debug_ctx["projected_inputs"].append(float(m_t.item()))
            A_input = A_input.to(torch.complex64)
            return _maybe_normalize_energy(A_input)

        if self.injection_mode == "center":
            A_w_in = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
            center_neuron = len(self.neuron_indices) // 2
            u_t = current_window.mean()
            A_w_in[self.neuron_indices[center_neuron]] = (self.input_scaling * u_t).to(torch.complex64)
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_in), norm="ortho")
            if debug_ctx is not None:
                debug_ctx["projected_inputs"].append(float(u_t.item()))
            return _maybe_normalize_energy(A_input)
        
        # 相位调制掩膜模式(参考论文中的掩膜方式)
        if self.injection_mode == "intensity_pm_mask":
            # 论文物理过程复现：
            # 1. 强度调制 (MZM): E = E0 * sin(gamma * u + bias)
            #    这里 input_scaling 对应 gamma，input_bias 对应 bias (通常设为 pi/4)
            u_val = current_window.mean()
            
            # MZM 传输函数 (Intensity/Amplitude Modulation)
            # 注意：论文里是 sin(gamma*u + pi/4)。
            # 我们用 complex 形式表示光场振幅。
            bias = float(self.p.get("mzm_bias", np.pi/4)) # 默认为正交偏置点
            amplitude = torch.sin(self.input_scaling * u_val + bias)
            
            # 2. 相位掩膜 (Fixed PM): * exp(j * m_mask * sin(Omega * t))
            #    这是一个固定的频率梳形状，amplitude 只是整体缩放它
            mask_phase = torch.exp(1j * self.input_pm_mask_index * self.rf_wave)
            
            # 3. 组合
            E_time = amplitude.to(torch.complex64) * mask_phase
            
            # 4. 转到频域以便后续处理 (UnifiedRCNN 接口要求返回时域信号，但在内部逻辑里它会被FFT)
            # 这里直接返回时域复信号 E_time 即可，后续 logic 会处理
            # 为了与其他模式统一，这里做一次 FFT 再 IFFT (虽然有点多余，但为了 debug 记录一致性)
            A_w = torch.fft.fftshift(torch.fft.fft(E_time, norm="ortho"))
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w), norm="ortho")
            
            if debug_ctx is not None:
                # 记录一下输入幅度，看看是不是线性的
                debug_ctx["projected_inputs"].append(float(amplitude.item()))
                
            return _maybe_normalize_energy(A_input)
        
        # masked
        input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window)
        A_w_in = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        A_w_in[self.neuron_indices] = (input_freq_amplitudes.to(torch.complex64) * self.fixed_phase_mask.squeeze())
        A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_in), norm="ortho")
        if debug_ctx is not None:
            debug_ctx["projected_inputs"].append(input_freq_amplitudes.detach().cpu().numpy())
        return _maybe_normalize_energy(A_input)

    def _run_reservoir_physics(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        """
        核心物理环路迭代:
        1) 生成注入 A_input(由 injection_mode 决定)
        2) A = leak*A + A_input(leaky integrator)
        3) FFT 到频域并施加色散算子 dispersion_op
        4) 用 conv_kernel 在频域做耦合(circular/linear 边界)
        5) 取 neuron_indices 上的功率 |A_w|^2 作为 reservoir states

        输出:
        - States: shape = [num_total_samples - washout_len, N_virtual_neurons]
        - debug_data: 可选(用于画图/排查数值)
        """
        device = self.conv_kernel.device
        num_total = u_windows_all.shape[0]

        conv_kernel = self.get_conv_kernel()
        # 是否做 L1 归一:
        # - random 初始化:推荐归一以防一次卷积就放大导致数值爆炸
        # - svd_toeplitz 初始化:通常不需要(已经按 target_rho 控制了谱范数)
        kcfg = self.p.get("kernel_init", {}) if isinstance(self.p.get("kernel_init", {}), dict) else {}
        kind = str(kcfg.get("type", "random")).lower()
        do_l1 = bool(self.p.get("kernel_l1_normalize", kind not in ("svd", "svd_toeplitz", "toeplitz_svd")))
        if do_l1:
            safe_den = torch.sum(torch.abs(conv_kernel)).clamp(min=1.0)
            conv_eff = conv_kernel / safe_den
        else:
            conv_eff = conv_kernel

        step = int(self.p["f_mod_index_step"])
        half = self.conv_size // 2

        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        states = []

        debug_data = None
        if debug:
            # debug 存储策略（避免内存爆炸）：
            # - debug_save_last_spectrum: True 时保存最后一个时间步的 A_w_conv（全频点）
            # - debug_save_full_spectrum_over_time: True 时保存每个时间步的全频谱（非常占内存，默认 False）
            debug_save_last = bool(self.p.get("debug_save_last_spectrum", True))
            debug_save_full = bool(self.p.get("debug_save_full_spectrum_over_time", False))
            # RC 指标用：保存 neuron_indices 上的复场（PD 前）/功率（PD 后）
            debug_save_neuron_complex = bool(self.p.get("debug_save_neuron_complex_over_time", False))
            debug_save_neuron_power = bool(self.p.get("debug_save_neuron_power_over_time", False))
            debug_data = {
                "projected_inputs": [],
                "loop_energy_over_time": [],
                "debug_save_last_spectrum": debug_save_last,
                "debug_save_full_spectrum_over_time": debug_save_full,
                "debug_save_neuron_complex_over_time": debug_save_neuron_complex,
                "debug_save_neuron_power_over_time": debug_save_neuron_power,
            }
            if debug_save_full:
                debug_data["spectrum_over_time"] = []  # 每步全频谱（谨慎打开）
            if debug_save_last:
                debug_data["last_A_w_conv"] = None  # 最后一帧全频谱（complex ndarray）
            if debug_save_neuron_complex:
                debug_data["neuron_complex_over_time"] = []  # 每步 neuron_indices 上的复场（PD 前）
            if debug_save_neuron_power:
                debug_data["neuron_power_over_time"] = []  # 每步 neuron_indices 上的功率（PD 后，未 BN）

        # ==========================================================
        # 激光线宽/相位噪声（Wiener 过程）
        # - 物理直觉：上一圈回来的场与当前注入场来自不同“时刻”的激光相位，
        #   相位差在一个环路时延内发生随机游走 -> 叠加干涉会受影响（PD 后也会体现）。
        # - 模型：每个环路步 k，对“存量场 A”施加一次全局相位旋转 exp(j*Δφ_k)，
        #         Δφ_k ~ N(0, 2π*Δν*Δt)
        #   其中 Δν 是线宽(Hz)，Δt 是一个环路步对应的时间(秒)。
        #
        # 参数：
        # - laser_phase_noise_enable: bool
        # - laser_linewidth_hz: float（Hz）
        # - laser_phase_noise_dt: float（秒；不设则用 dt*N_points 估计一个“窗口/周期”时长）
        # ==========================================================
        do_pn = bool(self.p.get("laser_phase_noise_enable", False))
        linewidth_hz = float(self.p.get("laser_linewidth_hz", 0.0))
        pn_mode = str(self.p.get("laser_phase_noise_mode", "state")).lower()
        dt0 = float(self.p.get("dt", 0.0))
        dt_step = float(self.p.get("laser_phase_noise_dt", (dt0 * float(self.N_points) if dt0 > 0 else 0.0)))
        if (not np.isfinite(dt_step)) or dt_step <= 0.0:
            dt_step = 0.0
        sigma_phi = float(np.sqrt(max(0.0, 2.0 * np.pi * linewidth_hz * dt_step))) if (do_pn and linewidth_hz > 0.0 and dt_step > 0.0) else 0.0
        if debug and debug_data is not None and sigma_phi > 0.0:
            debug_data["laser_phase_noise_sigma"] = sigma_phi
            debug_data["laser_phase_noise_mode"] = pn_mode
            debug_data["laser_phase_over_time"] = []
            if pn_mode == "both_independent":
                debug_data["laser_phase_inj_over_time"] = []

        for k in range(num_total):
            cur = u_windows_all[k, :]
            A_input = self._inject_input(cur, debug_data if debug else None)
            A_input = UnifiedRCNN._nan_to_num_complex(A_input)

            # 相位噪声：可作用在回环场/注入场（默认只作用在回环场，等价于把注入当作相位参考）
            if sigma_phi > 0.0:
                if pn_mode == "both_independent":
                    dphi_a = torch.randn((), device=device, dtype=torch.float32) * float(sigma_phi)
                    dphi_inj = torch.randn((), device=device, dtype=torch.float32) * float(sigma_phi)
                    A = A * torch.exp(1j * dphi_a).to(torch.complex64)
                    A_input = A_input * torch.exp(1j * dphi_inj).to(torch.complex64)
                    if debug and debug_data is not None:
                        debug_data["laser_phase_over_time"].append(float(dphi_a.item()))
                        debug_data["laser_phase_inj_over_time"].append(float(dphi_inj.item()))
                else:
                    dphi = torch.randn((), device=device, dtype=torch.float32) * float(sigma_phi)
                    ph = torch.exp(1j * dphi).to(torch.complex64)
                    if pn_mode == "injection":
                        A_input = A_input * ph
                    elif pn_mode == "both_common":
                        A = A * ph
                        A_input = A_input * ph
                    else:
                        # "state"（默认）
                        A = A * ph
                    if debug and debug_data is not None:
                        debug_data["laser_phase_over_time"].append(float(dphi.item()))

            A = UnifiedRCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm="ortho"))
            A_w = UnifiedRCNN._nan_to_num_complex(A_w * self.dispersion_op)

            # frequency mixing by kernel
            # boundary_mode:
            # - circular:torch.roll(周期边界,频点“绕一圈”回到另一端)
            # - linear:线性移位(移出部分丢弃、空位补零,更接近有限系统)
            A_w_conv = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                if self.boundary_mode == "linear":
                    # 注意：这里不要复用 buffer 做 in-place 写入，否则会破坏 autograd 的版本追踪，
                    # 从而触发 “one of the variables needed for gradient computation has been modified by an inplace operation”。
                    # 训练阶段需要对 conv_kernel 反传，所以这里宁愿分配新 tensor，也要保证梯度正确。
                    shifted = UnifiedRCNN._linear_shift(A_w, int(offset))
                else:
                    shifted = torch.roll(A_w, shifts=int(offset))
                A_w_conv = A_w_conv + conv_eff[i] * shifted
            A_w_conv = UnifiedRCNN._nan_to_num_complex(A_w_conv)

            A = torch.fft.ifft(torch.fft.ifftshift(A_w_conv), norm="ortho")
            A = UnifiedRCNN._nan_to_num_complex(A)

            if k >= washout_len:
                neuron_c = A_w_conv[self.neuron_indices]
                neuron_p = torch.abs(neuron_c) ** 2
                states.append(neuron_p)
                if debug:
                    if debug_data.get("debug_save_neuron_complex_over_time", False):
                        debug_data["neuron_complex_over_time"].append(neuron_c.detach().cpu().numpy())
                    if debug_data.get("debug_save_neuron_power_over_time", False):
                        debug_data["neuron_power_over_time"].append(neuron_p.detach().cpu().numpy())

            if debug:
                debug_data["loop_energy_over_time"].append(float(torch.sum(torch.abs(A_w_conv) ** 2).item()))
                if debug_data.get("debug_save_full_spectrum_over_time", False):
                    debug_data["spectrum_over_time"].append(A_w_conv.detach().cpu().numpy())
                if debug_data.get("debug_save_last_spectrum", False):
                    # 只保存“最后一帧”（不断覆盖，内存 O(N_points)）
                    debug_data["last_A_w_conv"] = A_w_conv.detach().cpu().numpy()

        States = torch.stack(states)
        States = torch.nan_to_num(States)
        return States, debug_data

    # ------------------ public ------------------
    def forward(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        """
        前向传播(full 模式会用到):
        states -> BN -> readout

        注意:
        - ridge 模式通常用 get_states(),因为 readout 权重由闭式解得到
        """
        states, dbg = self._run_reservoir_physics(u_windows_all, washout_len, debug=debug)
        states_n = self.norm_layer(states)
        y = self.readout(states_n)
        if not self.is_classification:
            y = y.squeeze(-1)
        return (y, dbg) if debug else y

    def get_states(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        """
        仅返回 reservoir 状态(BN 后),用于 ridge 回归求 W_out。

        设计理由:
        - ridge 模式下 readout 不通过梯度训练
        - 但 conv_kernel 仍通过 loss 反传更新,所以 states 仍需可导
        """
        states, dbg = self._run_reservoir_physics(u_windows_all, washout_len, debug=debug)
        states_n = self.norm_layer(states)
        return (states_n, dbg) if debug else states_n


