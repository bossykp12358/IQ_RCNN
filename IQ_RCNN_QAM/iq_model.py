# iq_model.py - IQ调制器版本的RCNN模型 (支持复数QAM任务)

import torch
import torch.nn as nn
import numpy as np

class IQ_RCNN(nn.Module):
    def __init__(self, p):
        super().__init__()
        
        # --- 1. 声明可训练参数 ---
        conv_size = p.get('conv_kernel_size', 7)
        # 初始化策略：中心强，两边弱，引入随机性打破对称
        init_real = torch.zeros(conv_size, dtype=torch.float32)
        mid = conv_size // 2
        init_real[mid] = 0.8
        init_real += 0.05 * torch.randn(conv_size)
        init_imag = 0.05 * torch.randn(conv_size)
        
        self.conv_kernel = nn.Parameter((init_real + 1j * init_imag).to(torch.complex64))
        self.register_buffer('G0_const', torch.tensor(1.0, dtype=torch.float32))

        # --- 2. 读出层 ---
        # 任务判断
        task_name = str(p.get('task', '')).lower()
        self.is_classification = (task_name == 'pam4')
        self.is_qam = ('qam' in task_name)
        
        if self.is_qam:
            self.readout_out_dim = 2 # QAM 输出实部和虚部
        elif self.is_classification:
            self.readout_out_dim = 4 # PAM4 分类
        else:
            self.readout_out_dim = 1 # NARMA 回归
            
        self.readout = nn.Linear(p['N_virtual_neurons'], self.readout_out_dim)
        
        # --- 3. 归一化层 ---
        self.norm_layer = nn.BatchNorm1d(p['N_virtual_neurons'])

        # --- 4. 缓冲区注册 ---
        self.register_buffer('t', torch.from_numpy(p['t']).float())
        self.register_buffer('omega', torch.from_numpy(p['omega']).cfloat())
        
        # 兼容性处理
        if p.get('injection_mode') == 'pm_nonlinear':
            self.register_buffer('input_mask_matrix', torch.zeros(1)) 
            self.register_buffer('fixed_phase_mask', torch.zeros(1))
        else:
            self.register_buffer('input_mask_matrix', torch.from_numpy(p['input_mask_matrix']).float())
            self.register_buffer('fixed_phase_mask', torch.from_numpy(p['fixed_phase_mask']).cfloat())
            
        self.register_buffer('neuron_indices', torch.from_numpy(p['neuron_indices']).long())
        
        # 预计算色散算子
        dispersion_op = torch.exp(1j * p['beta2_loop_total'] / 2 * self.omega**2)
        self.register_buffer('dispersion_op', dispersion_op)
        
        # PM模式预计算
        if p.get('injection_mode') == 'pm_nonlinear':
            t_idx = torch.arange(p['N_points'], dtype=torch.float32)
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
        """
        执行物理环路演化
        u_windows_all: 可能是 float (PAM4/NARMA) 也可能是 complex (QAM)
        """
        device = self.conv_kernel.device
        num_total_samples = u_windows_all.shape[0]

        # 归一化卷积核能量
        conv_kernel = self.get_conv_kernel()
        safe_den = torch.sum(torch.abs(conv_kernel)).clamp(min=1.0)
        conv_kernel_eff = conv_kernel / safe_den
        
        center_idx = self.N_points // 2
        step = int(self.p['f_mod_index_step'])
        half = self.conv_size // 2

        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []
        debug_data = None
        
        if debug:
            debug_data = {
                'neuron_states_over_time': [],
                'projected_inputs': [], 
                'loop_energy_over_time': []
            }

        injection_mode = self.p.get('injection_mode', 'center')

        for k in range(num_total_samples):
            current_window = u_windows_all[k, :] # Shape: (1,)
            
            # --- 1. 物理注入层 ---
            if injection_mode == 'pm_nonlinear':
                # PM模式: 仅支持实数输入，计算 m(t)
                u_val = current_window.real.mean() # 强转实部以防万一
                m_t = self.input_scaling * u_val
                phase_mod_signal = torch.exp(1j * m_t * self.rf_wave)
                A_w_input_comb = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm='ortho'))
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input_comb), norm='ortho')
                if debug: debug_data['projected_inputs'].append(np.array([m_t.item()]))

            elif injection_mode == 'center':
                # Center模式: 支持复数输入 (QAM)
                # 直接将复数信号注入中心频率，模拟 IQ 调制
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                center_idx_neuron = len(self.neuron_indices) // 2
                
                # u_t 可以是复数
                u_t = current_window.mean()
                
                A_w_input[self.neuron_indices[center_idx_neuron]] = self.input_scaling * u_t
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho')
                
                if debug: 
                    # 记录模长用于可视化
                    val = torch.abs(u_t).item()
                    debug_data['projected_inputs'].append(np.array([val]))

            else:
                # Masked模式
                input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window.real)
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                A_w_input[self.neuron_indices] = input_freq_amplitudes * self.fixed_phase_mask.squeeze()
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho')
                if debug: debug_data['projected_inputs'].append(input_freq_amplitudes.cpu().numpy())

            # --- 2. 环路演化 ---
            A_input = IQ_RCNN._nan_to_num_complex(A_input)
            
            # 衰减与注入
            A = IQ_RCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            
            # 频域色散
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm='ortho'))
            A_w = IQ_RCNN._nan_to_num_complex(A_w * self.dispersion_op)
            
            # 频域卷积 (复数混合)
            A_w_convolved = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                A_w_convolved += conv_kernel_eff[i] * torch.roll(A_w, shifts=int(offset))
            A_w_convolved = IQ_RCNN._nan_to_num_complex(A_w_convolved)

            # 变回时域
            A = torch.fft.ifft(torch.fft.ifftshift(A_w_convolved), norm='ortho')
            A = IQ_RCNN._nan_to_num_complex(A)
            
            # --- 3. 状态记录 ---
            if k >= washout_len:
                current_states = torch.abs(A_w_convolved[self.neuron_indices])**2
                reservoir_states.append(current_states)
            
            if debug:
                debug_data['neuron_states_over_time'].append(A_w_convolved.clone().cpu().numpy())
                debug_data['loop_energy_over_time'].append(torch.sum(torch.abs(A_w_convolved)**2).item())
        
        ReservoirStates = torch.stack(reservoir_states)
        ReservoirStates = torch.nan_to_num(ReservoirStates)

        if debug:
            debug_data['projected_inputs'] = np.array(debug_data['projected_inputs'])

        return ReservoirStates, debug_data

    def forward(self, u_windows_all, washout_len, debug=False):
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        normalized_states = self.norm_layer(ReservoirStates)
        predictions = self.readout(normalized_states)
        # QAM 保留2维输出，PAM4/NARMA 去掉维度
        if not self.is_classification and not self.is_qam:
            predictions = predictions.squeeze(-1)
        return (predictions, debug_data) if debug else predictions

    def get_states(self, u_windows_all, washout_len, debug=False):
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        normalized_states = self.norm_layer(ReservoirStates)
        return (normalized_states, debug_data) if debug else normalized_states