# iq_model.py - IQ调制器版本的RCNN模型

import torch
import torch.nn as nn
import numpy as np

class IQ_RCNN(nn.Module):
    def __init__(self, p):
        super().__init__()
        
        # --- 1. 声明可训练参数 ---
        conv_size = p.get('conv_kernel_size', 7)
        if conv_size == 7:
            init_real = torch.zeros(conv_size, dtype=torch.float32)
            mid = conv_size // 2
            init_real[mid] = 0.8
            init_real += 0.1 * torch.randn(conv_size)
            init_imag = 0.05 * torch.randn(conv_size)
        else:
            init_real = torch.zeros(conv_size, dtype=torch.float32)
            mid = conv_size // 2
            init_real[mid] = 0.8
            init_real += 0.1 * torch.randn(conv_size)
            init_imag = 0.05 * torch.randn(conv_size)
        
        self.conv_kernel = nn.Parameter((init_real + 1j * init_imag).to(torch.complex64))
        self.register_buffer('G0_const', torch.tensor(1.0, dtype=torch.float32))

        # --- 2. 读出层 ---
        self.is_classification = (str(p.get('task', '')).lower() == 'pam4')
        self.readout_out_dim = 4 if self.is_classification else 1
        self.readout = nn.Linear(p['N_virtual_neurons'], self.readout_out_dim)
        
        # --- 3. 归一化层 ---
        self.norm_layer = nn.BatchNorm1d(p['N_virtual_neurons'])

        # --- 4. 缓冲区注册 ---
        self.register_buffer('t', torch.from_numpy(p['t']).float())
        self.register_buffer('omega', torch.from_numpy(p['omega']).cfloat())
        # 注意：在PM模式下，input_mask_matrix 可能不再需要，但保留以防兼容旧模式
        if p.get('injection_mode') == 'pm_nonlinear':
            # PM模式不需要掩膜矩阵，为了代码不报错，注册一个空的或假的
            self.register_buffer('input_mask_matrix', torch.zeros(1)) 
            self.register_buffer('fixed_phase_mask', torch.zeros(1))
        else:
            self.register_buffer('input_mask_matrix', torch.from_numpy(p['input_mask_matrix']).float())
            self.register_buffer('fixed_phase_mask', torch.from_numpy(p['fixed_phase_mask']).cfloat())
            
        self.register_buffer('neuron_indices', torch.from_numpy(p['neuron_indices']).long())
        dispersion_op = torch.exp(1j * p['beta2_loop_total'] / 2 * self.omega**2)
        self.register_buffer('dispersion_op', dispersion_op)
        
        # --- 5. 预计算 PM 模式所需的 RF 载波 ---
        # 频率对齐逻辑：RF频率必须正好对应神经元的间隔(step)
        # 这样产生的边带(J1, J2...)才会正好落在 neuron_indices 定义的频点上
        if p.get('injection_mode') == 'pm_nonlinear':
            # 生成时间索引 0, 1, ..., N-1
            t_idx = torch.arange(p['N_points'], dtype=torch.float32)
            # sin(2 * pi * f * t)，其中 f 在离散网格中对应 step 个周期
            # 这样 FFT 后，基频分量正好在 index = step 处
            rf_wave = torch.sin(2 * np.pi * p['f_mod_index_step'] * t_idx / p['N_points'])
            self.register_buffer('rf_wave', rf_wave)
        
        self.p = p
        self.leak_rate = float(p.get('leak_rate', 0.9))
        self.input_scaling = p['input_scaling']
        self.N_points = p['N_points']
        self.conv_size = conv_size

    @staticmethod
    def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
        if z.is_complex():
            real = torch.nan_to_num(z.real)
            imag = torch.nan_to_num(z.imag)
            return torch.complex(real, imag)
        return torch.nan_to_num(z)

    def get_conv_kernel(self):
        return self.conv_kernel
    
    def get_G0_dB(self):
        return self.G0_const

    def _run_reservoir_physics(self, u_windows_all: torch.Tensor, washout_len: int, debug=False):
        device = self.conv_kernel.device
        num_total_samples = u_windows_all.shape[0]

        conv_kernel = self.get_conv_kernel()
        safe_den = torch.sum(torch.abs(conv_kernel)).clamp(min=1.0)
        conv_kernel_eff = conv_kernel / safe_den
        
        center_idx = self.N_points // 2
        step = int(self.p['f_mod_index_step'])
        half = self.conv_size // 2

        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []
        debug_data = None
        
        # 调试数据初始化
        if debug:
            debug_data = {
                'neuron_states_over_time': [],
                'projected_inputs': [], # 结构稍作调整以适应PM模式
                'loop_energy_over_time': []
            }
            # 如果是 PM 模式，projected_inputs 用于记录输入的调制深度 m
            if self.p.get('injection_mode') == 'pm_nonlinear':
                m_history = []

        injection_mode = self.p.get('injection_mode', 'masked')

        for k in range(num_total_samples):
            current_window = u_windows_all[k, :] # Shape: (window_size,) -> usually (1,)
            
            # --- 1. 物理注入层 (Input Injection) ---
            if injection_mode == 'pm_nonlinear':
                # === 新增：基于相位调制深度的非线性注入 ===
                
                # 计算调制深度 m(t) = Scaling * u(t)
                # current_window 是一个标量(或者很短的向量)，取均值代表当前符号强度
                u_val = current_window.mean()
                m_t = self.input_scaling * u_val
                
                # 时域相位调制: E_in(t) = exp(j * m * sin(omega_rf * t))
                # 利用预计算的 rf_wave (Vector size N_points)
                # m_t 是标量，广播乘法
                phase_mod_signal = torch.exp(1j * m_t * self.rf_wave)
                
                # 转换到频域作为源项
                # fftshift 将 DC (J0分量) 移到频谱中心 (N/2)，正好对应 neuron_indices 的中心
                # 边带 J_n 将落在 center +/- n*step 处
                A_w_input_comb = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm='ortho'))
                
                # 转换回时域以便与 A 相加 (或者直接在频域加，这里为了保持流程一致，先转时域)
                # 因为 loop 里的 A 是时域状态
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input_comb), norm='ortho')
                
                if debug: m_history.append(m_t.item())

            elif injection_mode == 'center':
                # 旧模式：中心注入
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                center_idx_neuron = len(self.neuron_indices) // 2
                u_t = current_window.mean()
                A_w_input[self.neuron_indices[center_idx_neuron]] = self.input_scaling * u_t
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho')
                if debug: 
                    # 兼容旧的可视化接口
                    proj = (self.input_mask_matrix @ current_window).cpu().numpy() \
                           if hasattr(self, 'input_mask_matrix') and self.input_mask_matrix.numel() > 1 else np.array([u_t.item()])
                    debug_data['projected_inputs'].append(proj)

            else:
                # 旧模式：Masked注入
                input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window)
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                A_w_input[self.neuron_indices] = input_freq_amplitudes * self.fixed_phase_mask.squeeze()
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho')
                if debug: debug_data['projected_inputs'].append(input_freq_amplitudes.cpu().numpy())

            # --- 2. 环路演化 (Reservoir Evolution) ---
            A_input = IQ_RCNN._nan_to_num_complex(A_input)
            
            # Leaky Integrator
            A = IQ_RCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            
            # Dispersion (Frequency Domain)
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm='ortho'))
            A_w = IQ_RCNN._nan_to_num_complex(A_w * self.dispersion_op)
            
            # IQ Convolution (Frequency Domain Mixing)
            A_w_convolved = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                A_w_convolved += conv_kernel_eff[i] * torch.roll(A_w, shifts=int(offset))
            A_w_convolved = IQ_RCNN._nan_to_num_complex(A_w_convolved)

            # IFFT back to Time Domain for next step
            A = torch.fft.ifft(torch.fft.ifftshift(A_w_convolved), norm='ortho')
            A = IQ_RCNN._nan_to_num_complex(A)
            
            # --- 3. 状态记录 ---
            if k >= washout_len:
                # 记录虚拟神经元位置的能量
                current_states = torch.abs(A_w_convolved[self.neuron_indices])**2
                reservoir_states.append(current_states)
            
            if debug:
                debug_data['neuron_states_over_time'].append(A_w_convolved.clone().cpu().numpy())
                debug_data['loop_energy_over_time'].append(torch.sum(torch.abs(A_w_convolved)**2).item())
        
        ReservoirStates = torch.stack(reservoir_states)
        ReservoirStates = torch.nan_to_num(ReservoirStates)

        if debug and injection_mode == 'pm_nonlinear':
            # 构造假的 projected_inputs 以适配可视化代码
            # 这里我们重复 m_t，让它看起来像是有数据的
            m_arr = np.array(m_history).reshape(-1, 1)
            # 广播到32维方便画图，或者只存1维
            debug_data['projected_inputs'] = np.repeat(m_arr, 32, axis=1)
        elif debug and injection_mode != 'pm_nonlinear':
            debug_data['projected_inputs'] = np.array(debug_data['projected_inputs'])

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