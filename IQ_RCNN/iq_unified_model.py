"""
iq_unified_model.py(统一版模型 - 支持 Batch 并行的高性能版本)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import torch.nn.functional as F


class UnifiedRCNN(nn.Module):
    def __init__(self, p: dict):
        super().__init__()
        self.p = dict(p)

        self.task = str(self.p.get("task", "pam4")).lower()
        self.is_classification = (self.task in ["pam4", "fsdd"])
        self.N_points = int(self.p["N_points"])
        self.N_neurons = int(self.p["N_virtual_neurons"])
        self.conv_size = int(self.p.get("conv_kernel_size", 7))
        self.leak_rate = float(self.p.get("leak_rate", 0.95))
        self.input_scaling = float(self.p.get("input_scaling", 1.0))
        self.injection_mode = str(self.p.get("injection_mode", "center")).lower()
        self.boundary_mode = str(self.p.get("boundary_mode", "circular")).lower()

        # 卷积核约束模式: "free"(IQ, 默认) | "pm_bessel"(纯 PM， 贝塞尔系数)
        self.kernel_constraint_mode = str(self.p.get("kernel_constraint_mode", "free")).lower()

        self.conv_kernel = nn.Parameter(torch.zeros(self.conv_size, dtype=torch.complex64))

        # PM 模式: 仅调制深度 m 为可训练参数 (控制卷积核形状)
        if self.kernel_constraint_mode == "pm_bessel":
            pm_init_depth = float(self.p.get("pm_init_depth", 3.0))
            self.pm_modulation_depth = nn.Parameter(torch.tensor(pm_init_depth, dtype=torch.float32))
            # scale 作为固定超参, 不参与训练
            self.pm_global_scale = float(self.p.get("pm_global_scale", 1.0))
        else:
            self.pm_modulation_depth = None
            self.pm_global_scale = 1.0

        self._init_conv_kernel()

        self.register_buffer("G0_const", torch.tensor(1.0, dtype=torch.float32))

        # readout 与 norm_layer
        if self.task == "fsdd":
            out_dim = 10 
        else:
            out_dim = 4 if self.task == "pam4" else 1
            
        self.readout = nn.Linear(self.N_neurons, out_dim)
        self.norm_layer = nn.BatchNorm1d(self.N_neurons)

        self.register_buffer("t", torch.from_numpy(np.asarray(self.p["t"], dtype=np.float32)).float())
        self.register_buffer("omega", torch.from_numpy(np.asarray(self.p["omega"], dtype=np.float64)).to(torch.complex64))
        self.register_buffer("neuron_indices", torch.from_numpy(np.asarray(self.p["neuron_indices"], dtype=np.int64)).long())

        self.register_buffer("input_mask_matrix", torch.from_numpy(np.asarray(self.p.get("input_mask_matrix"), dtype=np.float32)).float())
        self.register_buffer("fixed_phase_mask", torch.from_numpy(np.asarray(self.p.get("fixed_phase_mask"), dtype=np.complex64)).to(torch.complex64))

        beta2 = float(self.p.get("beta2_loop_total", 1e-26))
        dispersion_op = torch.exp(1j * beta2 / 2.0 * (self.omega ** 2))
        self.register_buffer("dispersion_op", dispersion_op.to(torch.complex64))

        if self.injection_mode in ["pm_nonlinear", "intensity_pm_mask"]:
            step = int(self.p["f_mod_index_step"])
            t_idx = torch.arange(self.N_points, dtype=torch.float32)
            rf_wave = torch.sin(2 * np.pi * step * t_idx / float(self.N_points))
            self.register_buffer("rf_wave", rf_wave)
            
        self.input_pm_mask_index = float(self.p.get("input_pm_mask_index", 3.0))

    def _init_conv_kernel(self) -> None:
        if self.kernel_constraint_mode == "pm_bessel":
            # PM 模式: kernel 由 _get_pm_bessel_kernel() 动态计算, 这里只做初始化占位
            with torch.no_grad():
                h = self._get_pm_bessel_kernel()
                self.conv_kernel.data = h.to(torch.complex64)
            return

        kcfg = self.p.get("kernel_init", {}) if isinstance(self.p.get("kernel_init", {}), dict) else {}
        kind = str(kcfg.get("type", "random")).lower()

        if kind in ("svd", "svd_toeplitz", "toeplitz_svd"):
            target_rho = float(kcfg.get("target_rho", 0.96))
            delay_slope = float(kcfg.get("delay_slope", float(self.p.get("init_delay_slope", 1.5))))
            random_phase_scale = float(kcfg.get("random_phase_scale", 0.0))
            n_fft = int(kcfg.get("n_fft", 2048))
            h = self._svd_toeplitz_init(
                N_sys=self.N_neurons, K=self.conv_size, target_rho=target_rho,
                delay_slope=delay_slope, random_phase_scale=random_phase_scale, n_fft=n_fft
            )
            with torch.no_grad():
                self.conv_kernel.data = h.to(torch.complex64)
            return

        with torch.no_grad():
            mid = self.conv_size // 2
            init_real = torch.zeros(self.conv_size, dtype=torch.float32)
            init_real[mid] = 0.5
            init_real += 0.5 * torch.randn(self.conv_size)
            init_imag = 0.25 * torch.randn(self.conv_size)
            self.conv_kernel.data = torch.complex(init_real, init_imag).to(torch.complex64)

    @staticmethod
    def _bessel_jn(n_max: int, x: torch.Tensor) -> torch.Tensor:
        """
        可微分的整数阶第一类贝塞尔函数 J_0(x) 到 J_{n_max}(x).

        基于积分表示: J_n(x) = (1/pi) * int_0^pi cos(n*tau - x*sin(tau)) d_tau
        使用 trapezoidal 数值积分, 完全可微, 精度 ~1e-8.
        """
        n_int = 1200
        tau = torch.linspace(0.0, np.pi, n_int, device=x.device, dtype=torch.float64)
        dt = tau[1] - tau[0]

        x64 = x.to(dtype=torch.float64).clamp(min=0.0)
        jn = torch.zeros(n_max + 1, device=x.device, dtype=torch.float64)

        sin_tau = torch.sin(tau)
        for n in range(n_max + 1):
            integrand = torch.cos(float(n) * tau - x64 * sin_tau)
            jn[n] = (0.5 * (integrand[:-1] + integrand[1:]) * dt).sum() / np.pi

        # 处理 x ≈ 0 的退化: J_0(0) = 1, J_n(0) = 0
        tiny = (x64 < 1e-10).to(torch.float64)
        jn[0] = jn[0] * (1.0 - tiny) + tiny * 1.0
        if n_max >= 1:
            jn[1:] = jn[1:] * (1.0 - tiny)

        return jn.to(torch.float32)

    def _get_pm_bessel_kernel(self) -> torch.Tensor:
        """
        计算纯 PM 约束下的卷积核: h_k = pm_global_scale * J_{|k|}(m), J_{-n} = (-1)^n J_n.

        仅有 1 个可训练参数: pm_modulation_depth (调制深度 m), 控制卷积核形状.
        pm_global_scale 为固定超参, 不参与训练.

        物理对应: E_out = E_in * e^{i*m*sin(omega_m*t)} = E_in * sum_k J_k(m) e^{i*k*omega_m*t}
        """
        m = self.pm_modulation_depth.clamp(min=0.01, max=25.0)
        half = self.conv_size // 2
        n_max = half
        jn = self._bessel_jn(n_max, m)  # [n_max+1]: J_0 ... J_{n_max}
        scale = self.pm_global_scale

        kernel = torch.zeros(self.conv_size, dtype=torch.complex64, device=m.device)
        for i in range(self.conv_size):
            k = i - half          # 物理阶数: -half ... +half
            n = abs(k)
            Jn = jn[n]            # J_{|k|}(m)
            if k < 0 and n % 2 == 1:
                Jn = -Jn          # J_{-n} = (-1)^n J_n
            kernel[i] = scale * Jn.to(torch.complex64)

        return kernel

    @staticmethod
    def _svd_toeplitz_init(N_sys: int, K: int, target_rho: float, delay_slope: float, random_phase_scale: float, n_fft: int) -> torch.Tensor:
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

        T = torch.zeros((N_sys, N_sys), dtype=torch.complex64)
        k_center = K // 2
        for i in range(N_sys):
            for j in range(N_sys):
                idx = k_center + (i - j)
                if 0 <= idx < K:
                    T[i, j] = h_trunc[idx]
        try:
            sigma_max = torch.linalg.svdvals(T)[0].item()
        except Exception:
            sigma_max = torch.norm(T).item()
        scale = (target_rho / sigma_max) if sigma_max > 1e-9 else 1.0
        return h_trunc * scale

    @staticmethod
    def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
        if z.is_complex():
            return torch.complex(torch.nan_to_num(z.real), torch.nan_to_num(z.imag))
        return torch.nan_to_num(z)

    @staticmethod
    def _linear_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
        # 支持批量维度：对最后一维做平移
        if shift == 0: return x
        out = torch.zeros_like(x)
        if shift > 0:
            out[..., shift:] = x[..., :-shift]
        else:
            s = abs(shift)
            out[..., :-s] = x[..., s:]
        return out

    def get_conv_kernel(self) -> torch.Tensor:
        if self.kernel_constraint_mode == "pm_bessel":
            return self._get_pm_bessel_kernel()
        return self.conv_kernel

    def _inject_input(self, current_window: torch.Tensor, debug_ctx: Optional[dict]):
        device = self.conv_kernel.device
        
        # 兼容单序列与批处理
        is_1d = current_window.ndim == 1
        if is_1d:
            current_window = current_window.unsqueeze(0) # 变为 [1, W]
            
        B, W = current_window.shape
        u_val = current_window.mean(dim=1, keepdim=True) # 形状 [B, 1]

        do_in_norm = bool(self.p.get("input_energy_normalize", False))
        in_target = float(self.p.get("input_energy_target", 1.0))

        def _maybe_normalize_energy(A_in: torch.Tensor) -> torch.Tensor:
            if (not do_in_norm) or (in_target <= 0.0):
                return A_in
            e = torch.sum(torch.abs(A_in) ** 2, dim=-1, keepdim=True).clamp(min=1e-12)
            scale = torch.sqrt(torch.tensor(in_target, device=A_in.device, dtype=torch.float32) / e.real.to(torch.float32))
            return A_in * scale.to(A_in.dtype)

        if self.injection_mode == "pm_nonlinear":
            m_t = self.input_scaling * u_val # [B, 1]
            phase_mod_signal = torch.exp(1j * m_t * self.rf_wave.unsqueeze(0)) # [B, N_points]
            A_w = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm="ortho", dim=-1), dim=-1)
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w, dim=-1), norm="ortho", dim=-1).to(torch.complex64)
            
        elif self.injection_mode == "center":
            A_w_in = torch.zeros((B, self.N_points), dtype=torch.complex64, device=device)
            center_neuron = len(self.neuron_indices) // 2
            A_w_in[:, self.neuron_indices[center_neuron]] = (self.input_scaling * u_val.squeeze(1)).to(torch.complex64)
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_in, dim=-1), norm="ortho", dim=-1)
            
        elif self.injection_mode == "intensity_pm_mask":
            bias = float(self.p.get("mzm_bias", np.pi/4))
            amplitude = torch.sin(self.input_scaling * u_val + bias) # [B, 1]
            mask_phase = torch.exp(1j * self.input_pm_mask_index * self.rf_wave.unsqueeze(0)) # [1, N_points]
            E_time = amplitude.to(torch.complex64) * mask_phase # [B, N_points]
            A_w = torch.fft.fftshift(torch.fft.fft(E_time, norm="ortho", dim=-1), dim=-1)
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w, dim=-1), norm="ortho", dim=-1)
            
        else:
            # masked: current_window [B, W], mask [N_neurons, W] -> F.linear is [B, W] @ [W, N_neurons] = [B, N_neurons]
            input_freq_amplitudes = self.input_scaling * F.linear(current_window, self.input_mask_matrix)
            A_w_in = torch.zeros((B, self.N_points), dtype=torch.complex64, device=device)
            A_w_in[:, self.neuron_indices] = input_freq_amplitudes.to(torch.complex64) * self.fixed_phase_mask.squeeze().unsqueeze(0)
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_in, dim=-1), norm="ortho", dim=-1)

        res = _maybe_normalize_energy(A_input)
        if is_1d:
            res = res.squeeze(0) # 还原单序列输出
        return res

    def _run_reservoir_physics(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        device = self.conv_kernel.device
        
        # 兼容单序列 [T, W] 和 批量 [B, T, W]
        is_batched = u_windows_all.ndim == 3
        if not is_batched:
            u_windows_all = u_windows_all.unsqueeze(0) # 升维到 [1, T, W]
            
        B, num_total, W = u_windows_all.shape

        conv_kernel = self.get_conv_kernel()
        if self.kernel_constraint_mode == "pm_bessel":
            do_l1 = bool(self.p.get("kernel_l1_normalize", False))
        else:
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

        # 光场初始化为带 Batch 维度
        A = torch.zeros((B, self.N_points), dtype=torch.complex64, device=device)
        states = []
        
        # ====== 恢复完整的 Debug 数据收集机制 ======
        debug_data = None
        if debug:
            debug_data = {
                "projected_inputs": [],
                "loop_energy_over_time": [],
                "neuron_complex_over_time": [] if self.p.get("debug_save_neuron_complex_over_time") else None,
                "neuron_power_over_time": [] if self.p.get("debug_save_neuron_power_over_time") else None,
                "spectrum_over_time": [] if self.p.get("debug_save_full_spectrum_over_time") else None,
                "last_A_w_conv": None
            }

        do_pn = bool(self.p.get("laser_phase_noise_enable", False))
        linewidth_hz = float(self.p.get("laser_linewidth_hz", 0.0))
        pn_mode = str(self.p.get("laser_phase_noise_mode", "state")).lower()
        dt0 = float(self.p.get("dt", 0.0))
        dt_step = float(self.p.get("laser_phase_noise_dt", (dt0 * float(self.N_points) if dt0 > 0 else 0.0)))
        if (not np.isfinite(dt_step)) or dt_step <= 0.0: dt_step = 0.0
        sigma_phi = float(np.sqrt(max(0.0, 2.0 * np.pi * linewidth_hz * dt_step))) if (do_pn and linewidth_hz > 0.0 and dt_step > 0.0) else 0.0

        for k in range(num_total):
            cur = u_windows_all[:, k, :] # [B, W]
            
            # 为了兼容旧的画图逻辑，如果开启了debug，暂存输入
            ctx = debug_data if (debug and not is_batched) else None
            A_input = self._inject_input(cur, ctx)
            A_input = UnifiedRCNN._nan_to_num_complex(A_input)

            if sigma_phi > 0.0:
                if pn_mode == "both_independent":
                    dphi_a = torch.randn((B, 1), device=device, dtype=torch.float32) * float(sigma_phi)
                    dphi_inj = torch.randn((B, 1), device=device, dtype=torch.float32) * float(sigma_phi)
                    A = A * torch.exp(1j * dphi_a).to(torch.complex64)
                    A_input = A_input * torch.exp(1j * dphi_inj).to(torch.complex64)
                else:
                    dphi = torch.randn((B, 1), device=device, dtype=torch.float32) * float(sigma_phi)
                    ph = torch.exp(1j * dphi).to(torch.complex64)
                    if pn_mode == "injection": A_input = A_input * ph
                    elif pn_mode == "both_common": A = A * ph; A_input = A_input * ph
                    else: A = A * ph

            A = UnifiedRCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm="ortho", dim=-1), dim=-1)
            A_w = UnifiedRCNN._nan_to_num_complex(A_w * self.dispersion_op.unsqueeze(0))

            A_w_conv = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                if self.boundary_mode == "linear":
                    shifted = UnifiedRCNN._linear_shift(A_w, int(offset))
                else:
                    shifted = torch.roll(A_w, shifts=int(offset), dims=-1)
                A_w_conv = A_w_conv + conv_eff[i] * shifted
            A_w_conv = UnifiedRCNN._nan_to_num_complex(A_w_conv)

            A = torch.fft.ifft(torch.fft.ifftshift(A_w_conv, dim=-1), norm="ortho", dim=-1)
            A = UnifiedRCNN._nan_to_num_complex(A)

            if k >= washout_len:
                neuron_c = A_w_conv[:, self.neuron_indices] # [B, N_neurons]
                neuron_p = torch.abs(neuron_c) ** 2
                states.append(neuron_p)
                
                # ====== 恢复 Debug 记录 (兼容单序列降维) ======
                if debug:
                    save_c = neuron_c.squeeze(0) if not is_batched else neuron_c
                    save_p = neuron_p.squeeze(0) if not is_batched else neuron_p
                    if debug_data["neuron_complex_over_time"] is not None:
                        debug_data["neuron_complex_over_time"].append(save_c.detach().cpu().numpy())
                    if debug_data["neuron_power_over_time"] is not None:
                        debug_data["neuron_power_over_time"].append(save_p.detach().cpu().numpy())

            if debug:
                e = torch.sum(torch.abs(A_w_conv)**2, dim=-1)
                save_e = e.squeeze(0) if not is_batched else e
                debug_data["loop_energy_over_time"].append(float(save_e.mean().item()))
                
                if debug_data["spectrum_over_time"] is not None:
                    save_spec = A_w_conv.squeeze(0) if not is_batched else A_w_conv
                    debug_data["spectrum_over_time"].append(save_spec.detach().cpu().numpy())
                    
                if bool(self.p.get("debug_save_last_spectrum", True)):
                    save_last = A_w_conv.squeeze(0) if not is_batched else A_w_conv
                    debug_data["last_A_w_conv"] = save_last.detach().cpu().numpy()

        States = torch.stack(states, dim=1) # [B, T_valid, N_neurons]
        States = torch.nan_to_num(States)

        # 如果原来是单序列进入，出去的时候降维回去保持兼容
        if not is_batched:
            States = States.squeeze(0) # 还原为 [T_valid, N_neurons]
            
        return States, debug_data

    def get_states(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        states, dbg = self._run_reservoir_physics(u_windows_all, washout_len, debug=debug)
        
        # BatchNorm1d 需要在通道维度(神经元)进行标准化。
        # 如果是 [B, T, N] 这种 3D 张量，需转换成 [B, N, T] 给 BN1d
        if states.ndim == 3:
            states_n = self.norm_layer(states.transpose(1, 2)).transpose(1, 2)
        else:
            states_n = self.norm_layer(states)
            
        return (states_n, dbg) if debug else states_n

    def forward(self, u_windows_all: torch.Tensor, washout_len: int, debug: bool = False):
        states_n, dbg = self.get_states(u_windows_all, washout_len, debug=True)
        y = self.readout(states_n)
        if not self.is_classification:
            y = y.squeeze(-1)
        return (y, dbg) if debug else y