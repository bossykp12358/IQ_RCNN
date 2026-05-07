# iq_model_pm_svd_waveshaper.py
# 基于 iq_model_pm_svd.py 的“稳定物理环路”实现，增加更贴近实验的观测模型：
# - waveshaper 分组频点
# - 每组 IFFT 回时域
# - PD 平方律探测 |E(t)|^2（组内自然互拍/串扰）
# - 每周期采样并拼接成特征
#
# 说明：
# - 为了不影响你已有的基线模型与历史实验，iq_model_pm_svd.py 保持尽量不改动；
#   本文件专门承载“实验观测接口”的变化。

import torch
import torch.nn as nn
import numpy as np


class IQ_RCNN(nn.Module):
    def __init__(self, p):
        super().__init__()

        # 保存参数
        self.p = p
        self.leak_rate = float(p.get("leak_rate", 0.96))
        self.input_scaling = p["input_scaling"]
        self.N_points = p["N_points"]  # 仿真网格大小 (e.g., 1024)
        self.N_neurons = p["N_virtual_neurons"]  # 频率格点“神经元”数 (e.g., 64)
        self.conv_size = p.get("conv_kernel_size", 13)

        # --- 1. 核心初始化：SVD 优化非对称核 ---
        self.conv_kernel = nn.Parameter(torch.zeros(self.conv_size, dtype=torch.complex64))
        self.init_toeplitz_kernel(
            target_rho=0.96,
            delay_slope=p.get("init_delay_slope", 1.5),
            random_phase=0.05,
        )

        # 固定增益常数 (增益已融合进 kernel)
        self.register_buffer("G0_const", torch.tensor(1.0, dtype=torch.float32))

        # --- 2. 观测模型(读出特征的定义) ---
        # 默认：逐频点功率 |A_w_convolved[neuron_indices]|^2 -> 维度=N_virtual_neurons
        # 新增：group_pd_time（贴近实验）
        # - G 组 waveshaper 选通频点
        # - IFFT 回一个周期时域 E_g(t)
        # - PD 平方律得到 i_g(t)=|E_g(t)|^2（组内自然互拍/串扰）
        # - 每周期采样 L 点拼接成特征，维度=G*L
        self.observation_mode = str(p.get("observation_mode", "group_pd_time")).lower()
        self.pd_num_groups = int(p.get("pd_num_groups", 4))
        self.pd_samples_per_group = int(p.get("pd_samples_per_group", 16))
        self.pd_num_groups = max(self.pd_num_groups, 1)
        self.pd_samples_per_group = max(self.pd_samples_per_group, 1)

        # 采样点：默认在一个周期等间隔采样 L 点
        pd_sample_indices = p.get("pd_sample_indices", None)
        if pd_sample_indices is None:
            idx = np.linspace(0, self.N_points, self.pd_samples_per_group, endpoint=False)
            pd_sample_indices = idx.astype(int).tolist()
        self.register_buffer("pd_sample_indices", torch.tensor(pd_sample_indices, dtype=torch.long))

        # 组掩膜：shape=[G,N_points]
        # 默认：把 neuron_indices 均分到 G 组；也支持显式传 p['pd_group_neuron_indices']
        group_bins = p.get("pd_group_neuron_indices", None)
        masks = torch.zeros((self.pd_num_groups, self.N_points), dtype=torch.float32)
        if group_bins is not None:
            for gi in range(min(self.pd_num_groups, len(group_bins))):
                bins = np.asarray(group_bins[gi], dtype=int)
                bins = bins[(bins >= 0) & (bins < self.N_points)]
                if bins.size > 0:
                    masks[gi, torch.from_numpy(bins).long()] = 1.0
        else:
            ni = torch.from_numpy(np.asarray(p["neuron_indices"], dtype=int)).long()
            chunks = torch.chunk(ni, self.pd_num_groups)
            for gi, ch in enumerate(chunks):
                if ch.numel() > 0:
                    masks[gi, ch] = 1.0
        self.register_buffer("pd_group_masks", masks)

        # --- 3. 读出层 ---
        self.is_classification = (str(p.get("task", "")).lower() == "pam4")
        self.readout_out_dim = 4 if self.is_classification else 1
        if self.observation_mode == "group_pd_time":
            self.feature_dim = int(self.pd_num_groups * self.pd_samples_per_group)
        else:
            self.feature_dim = int(self.N_neurons)
        self.readout = nn.Linear(self.feature_dim, self.readout_out_dim)

        # --- 4. 归一化层 ---
        self.norm_layer = nn.BatchNorm1d(self.feature_dim)

        # --- 5. 缓冲区注册 ---
        self.register_buffer("t", torch.from_numpy(p["t"]).float())
        self.register_buffer("omega", torch.from_numpy(p["omega"]).cfloat())

        # 兼容性 Mask (PM模式不使用，但为了防报错保留)
        self.register_buffer("input_mask_matrix", torch.zeros(1))
        self.register_buffer("fixed_phase_mask", torch.zeros(1))

        self.register_buffer("neuron_indices", torch.from_numpy(p["neuron_indices"]).long())

        # 色散算子
        dispersion_op = torch.exp(1j * p["beta2_loop_total"] / 2 * self.omega**2)
        self.register_buffer("dispersion_op", dispersion_op)

        # PM 模式 RF 载波预计算
        if p.get("injection_mode") == "pm_nonlinear":
            t_idx = torch.arange(p["N_points"], dtype=torch.float32)
            rf_wave = torch.sin(2 * np.pi * p["f_mod_index_step"] * t_idx / p["N_points"])
            self.register_buffer("rf_wave", rf_wave)

    def init_toeplitz_kernel(self, target_rho=0.96, delay_slope=1.5, random_phase=0.05):
        """
        基于动态等距 (Dynamical Isometry) 的初始化:
        1) 频域设计全通(Mag=1) + 线性相位(不对称)
        2) IFFT 转时域并截取中心 K 点
        3) 构造托普利兹矩阵并计算 SVD
        4) 重缩放以补偿截断和非循环边界带来的能量损失
        """
        with torch.no_grad():
            K = self.conv_size
            N_fft = 2048

            mag = torch.ones(N_fft, dtype=torch.float32)
            k_idx = torch.arange(N_fft, dtype=torch.float32) - N_fft // 2
            omega = k_idx * (2 * np.pi / N_fft)

            phase = -delay_slope * omega
            phase += random_phase * torch.randn(N_fft)

            H_ideal = mag * torch.exp(1j * phase)
            H_ideal = torch.fft.ifftshift(H_ideal)

            h_full = torch.fft.ifft(H_ideal)
            h_full = torch.fft.fftshift(h_full)

            center = N_fft // 2
            start = center - K // 2
            h_trunc = h_full[start : start + K]

            N_sys = self.N_neurons
            T = torch.zeros((N_sys, N_sys), dtype=torch.complex64)
            k_center = K // 2
            for i in range(N_sys):
                for j in range(N_sys):
                    diff = i - j
                    kernel_idx = k_center + diff
                    if 0 <= kernel_idx < K:
                        T[i, j] = h_trunc[kernel_idx]

            try:
                sigma_max = torch.linalg.svdvals(T)[0].item()
            except Exception:
                sigma_max = torch.norm(T).item()

            scale_factor = (target_rho / sigma_max) if (sigma_max > 1e-9) else 1.0
            h_final = h_trunc * scale_factor
            self.conv_kernel.data = h_final.to(torch.complex64)
            print(f"SVD Init: Size={K}, Slope={delay_slope}, Orig_Sigma={sigma_max:.3f} -> Scaled to {target_rho}")

    @staticmethod
    def _linear_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
        """线性移位：移出部分丢弃，空位补零（非循环边界）"""
        if shift == 0:
            return x
        N = x.shape[0]
        result = torch.zeros_like(x)
        if shift > 0:
            if shift < N:
                result[shift:] = x[:-shift]
        else:
            s = abs(shift)
            if s < N:
                result[:-s] = x[s:]
        return result

    @staticmethod
    def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
        if z.is_complex():
            return torch.complex(torch.nan_to_num(z.real), torch.nan_to_num(z.imag))
        return torch.nan_to_num(z)

    def get_conv_kernel(self):
        return self.conv_kernel

    def get_G0_dB(self):
        return self.G0_const

    def _run_reservoir_physics(self, u_windows_all: torch.Tensor, washout_len: int, debug=False):
        device = self.conv_kernel.device
        num_total_samples = u_windows_all.shape[0]

        conv_kernel = self.get_conv_kernel()
        step = int(self.p["f_mod_index_step"])
        half = self.conv_size // 2

        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []
        debug_data = None

        if debug:
            debug_data = {
                "neuron_states_over_time": [],
                # 每周期的“注入频谱”（fftshift 坐标系，与 neuron_indices 对齐）
                # 用于可视化：第1个符号/或某个周期的输入在频率晶格上的分布
                "input_spectrum_over_time": [],
                "projected_inputs": [],
                "loop_energy_over_time": [],
            }
            m_history = []

        injection_mode = self.p.get("injection_mode", "pm_nonlinear")

        for k in range(num_total_samples):
            current_window = u_windows_all[k, :]

            # --- 1) 注入 ---
            if injection_mode == "pm_nonlinear":
                u_val = current_window.mean()
                m_t = self.input_scaling * u_val
                phase_mod_signal = torch.exp(1j * m_t * self.rf_wave)
                A_w_input_comb = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm="ortho"))
                A_w_inj_shifted = A_w_input_comb
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input_comb), norm="ortho")
                if debug:
                    m_history.append(m_t.item())
            elif injection_mode == "center":
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                center_idx_neuron = len(self.p["neuron_indices"]) // 2
                u_t = current_window.mean()
                A_w_input[self.p["neuron_indices"][center_idx_neuron]] = self.input_scaling * u_t
                A_w_inj_shifted = A_w_input
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm="ortho")
                if debug:
                    m_history.append(u_t.item())
            else:
                A_w_inj_shifted = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                A_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)

            # --- 2) 环路演化 ---
            A_input = IQ_RCNN._nan_to_num_complex(A_input)
            A = IQ_RCNN._nan_to_num_complex(A * self.leak_rate + A_input)

            A_w = torch.fft.fftshift(torch.fft.fft(A, norm="ortho"))
            A_w = IQ_RCNN._nan_to_num_complex(A_w * self.dispersion_op)

            A_w_convolved = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                shifted_A = IQ_RCNN._linear_shift(A_w, int(offset))
                A_w_convolved += conv_kernel[i] * shifted_A
            A_w_convolved = IQ_RCNN._nan_to_num_complex(A_w_convolved)

            A = torch.fft.ifft(torch.fft.ifftshift(A_w_convolved), norm="ortho")
            A = IQ_RCNN._nan_to_num_complex(A)

            # --- 3) 观测 ---
            if k >= washout_len:
                if self.observation_mode == "group_pd_time":
                    feats = []
                    for gi in range(self.pd_num_groups):
                        A_w_g = A_w_convolved * self.pd_group_masks[gi].to(A_w_convolved.dtype)
                        E_t_g = torch.fft.ifft(torch.fft.ifftshift(A_w_g), norm="ortho")
                        pd_g = torch.abs(E_t_g) ** 2
                        feats.append(pd_g[self.pd_sample_indices])
                    current_states = torch.cat(feats, dim=0)
                else:
                    current_states = torch.abs(A_w_convolved[self.neuron_indices]) ** 2
                reservoir_states.append(current_states)

            if debug:
                debug_data["neuron_states_over_time"].append(A_w_convolved.clone().cpu().numpy())
                debug_data["input_spectrum_over_time"].append(A_w_inj_shifted.clone().cpu().numpy())
                debug_data["loop_energy_over_time"].append(torch.sum(torch.abs(A_w_convolved) ** 2).item())

        ReservoirStates = torch.stack(reservoir_states)
        ReservoirStates = torch.nan_to_num(ReservoirStates)

        if debug:
            if injection_mode in ["pm_nonlinear", "center"]:
                m_arr = np.array(m_history).reshape(-1, 1)
                debug_data["projected_inputs"] = np.repeat(m_arr, 32, axis=1)
            else:
                debug_data["projected_inputs"] = np.zeros((num_total_samples, 32))

        return ReservoirStates, debug_data

    def forward(self, u_windows_all, washout_len, debug=False):
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        normalized_states = self.norm_layer(ReservoirStates)
        predictions = self.readout(normalized_states)
        if not self.is_classification:
            predictions = predictions.squeeze(-1)
        return (predictions, debug_data) if debug else predictions

    def get_states(self, u_windows_all, washout_len, debug=False):
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        normalized_states = self.norm_layer(ReservoirStates)
        return (normalized_states, debug_data) if debug else normalized_states
