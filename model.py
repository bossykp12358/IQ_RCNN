# model.py

import torch
import torch.nn as nn
import numpy as np

class PhotonicCRNN(nn.Module):
    def __init__(self, p):
        super().__init__()
        
        # --- 1. 声明可训练参数 ---
        # PyTorch会自动跟踪这些参数，并为它们计算梯度
        self.m_phi = nn.Parameter(torch.tensor(p['initial_m_phi'], dtype=torch.float32))
        self.G0_dB = nn.Parameter(torch.tensor(p['initial_G0_dB'], dtype=torch.float32))

        # --- 2. 读出层也是模型的一部分，同样可训练 ---
        self.is_classification = (str(p.get('task', '')).lower() == 'pam4')
        self.readout_out_dim = 4 if self.is_classification else 1
        self.readout = nn.Linear(p['N_virtual_neurons'], self.readout_out_dim)
        
        # --- 3. 添加自动归一化层来解决幅度问题 ---
        self.norm_layer = nn.LayerNorm(p['N_virtual_neurons'])

        # --- 4. 将固定的物理参数和网格定义为"缓冲区" ---
        # 这样做能确保它们随模型一起移动(例如，到GPU)，但框架不会为它们计算梯度
        self.register_buffer('t', torch.from_numpy(p['t']).float())
        self.register_buffer('omega', torch.from_numpy(p['omega']).cfloat())
        self.register_buffer('input_mask_matrix', torch.from_numpy(p['input_mask_matrix']).float())
        self.register_buffer('fixed_phase_mask', torch.from_numpy(p['fixed_phase_mask']).cfloat())
        # MATLAB is 1-indexed, Python is 0-indexed
        self.register_buffer('neuron_indices', torch.from_numpy(p['neuron_indices']).long() - 1) 

        # --- 5. 预先计算固定不变的算子 ---
        dispersion_op = torch.exp(1j * p['beta2_loop_total'] / 2 * self.omega**2)
        self.register_buffer('dispersion_op', dispersion_op)
        
        # --- 6. 存储其他常量 ---
        self.multi_tone_omegas = torch.tensor(p['multi_tone_omegas'], dtype=torch.float32).to(self.t.device)
        self.omega_mod = p['omega_mod']
        self.leak_rate = p['leak_rate']
        self.input_scaling = p['input_scaling']
        self.N_points = p['N_points']

    def forward(self, u_windows_all, washout_len):
        """
        这个函数就是您的前向传播物理模型。
        这里没有一行梯度计算的代码，PyTorch会通过记录这里的操作来自动完成。
        """
        device = self.m_phi.device
        num_total_samples = u_windows_all.shape[0]

        # --- 动态构建调制信号 (因为它依赖于可训练的 m_phi) ---
        phase_term = torch.zeros_like(self.t)
        for i in range(len(self.m_phi)):
            phase_term += self.m_phi[i] * torch.cos(self.multi_tone_omegas[i] * self.omega_mod * self.t)
        mod_phase_signal = torch.exp(-1j * phase_term)

        # --- 环路演化 ---
        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []

        # 遍历所有时间步
        for k in range(num_total_samples):
            current_window = u_windows_all[k, :]
            
            # 输入编码
            input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window)
            A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
            A_w_input[self.neuron_indices] = input_freq_amplitudes * self.fixed_phase_mask.squeeze()
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input))

            # 应用环路物理学
            A = A + A_input
            A = A * self.G0_dB * self.leak_rate
            A_w = torch.fft.fftshift(torch.fft.fft(A))
            A_w = A_w * self.dispersion_op
            A = torch.fft.ifft(torch.fft.ifftshift(A_w))
            A = A * mod_phase_signal
            
            # 只在训练和测试阶段记录状态，以节省内存
            if k >= washout_len:
                A_w_final = torch.fft.fftshift(torch.fft.fft(A))
                current_states = torch.abs(A_w_final[self.neuron_indices])**2
                reservoir_states.append(current_states)
        
        # 将所有记录的状态堆叠成一个张量
        ReservoirStates = torch.stack(reservoir_states)
        
        # --- 自动归一化和读出 ---
        normalized_states = self.norm_layer(ReservoirStates)
        predictions = self.readout(normalized_states)
        if not self.is_classification:
            predictions = predictions.squeeze(-1)

        return predictions

    def get_states(self, u_windows_all: torch.Tensor, washout_len: int) -> torch.Tensor:
        """返回归一化后的 reservoir 状态序列，用于岭回归读出。
        形状: [T_valid, N_virtual_neurons]
        """
        device = self.m_phi.device
        num_total_samples = u_windows_all.shape[0]

        phase_term = torch.zeros_like(self.t)
        for i in range(len(self.m_phi)):
            phase_term += self.m_phi[i] * torch.cos(self.multi_tone_omegas[i] * self.omega_mod * self.t)
        mod_phase_signal = torch.exp(-1j * phase_term)

        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []
        for k in range(num_total_samples):
            current_window = u_windows_all[k, :]
            input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window)
            A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
            A_w_input[self.neuron_indices] = input_freq_amplitudes * self.fixed_phase_mask.squeeze()
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input))
            A = A + A_input
            A = A * self.G0_dB * self.leak_rate
            A_w = torch.fft.fftshift(torch.fft.fft(A))
            A_w = A_w * self.dispersion_op
            A = torch.fft.ifft(torch.fft.ifftshift(A_w))
            A = A * mod_phase_signal
            if k >= washout_len:
                A_w_final = torch.fft.fftshift(torch.fft.fft(A))
                current_states = torch.abs(A_w_final[self.neuron_indices])**2
                reservoir_states.append(current_states)
        ReservoirStates = torch.stack(reservoir_states)
        normalized_states = self.norm_layer(ReservoirStates)
        return normalized_states