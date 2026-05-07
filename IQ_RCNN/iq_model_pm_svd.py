# iq_model_svd.py - 基于谱域SVD初始化和非循环边界的IQ-RCNN模型

import torch
import torch.nn as nn
import numpy as np

class IQ_RCNN(nn.Module):
    def __init__(self, p):
        super().__init__()
        
        # 保存参数
        self.p = p
        self.leak_rate = float(p.get('leak_rate', 0.96))
        self.input_scaling = p['input_scaling']
        self.N_points = p['N_points'] # 仿真网格大小 (e.g., 1024)
        self.N_neurons = p['N_virtual_neurons'] # 实际神经元数 (e.g., 64)
        self.conv_size = p.get('conv_kernel_size', 13) 
        
        # --- 1. 核心初始化：SVD 优化非对称核 ---
        # 先创建一个空的 Parameter，稍后填充
        self.conv_kernel = nn.Parameter(torch.zeros(self.conv_size, dtype=torch.complex64))
        
        # 执行谱域设计 + SVD 归一化
        # target_rho: 目标谱半径 (0.96 保证在混沌边缘且稳定)
        # delay_slope: 控制不对称性 (线性相位斜率)，建议 0.5 ~ 3.0
        # random_phase: 添加一点微扰打破完美数学规律
        self.init_toeplitz_kernel(
            target_rho=0.96, 
            delay_slope=p.get('init_delay_slope', 1.5),
            random_phase=0.05
        )
        
        # 固定增益常数 (增益已融合进 kernel)
        self.register_buffer('G0_const', torch.tensor(1.0, dtype=torch.float32))

        # --- 2. 读出层 ---
        self.is_classification = (str(p.get('task', '')).lower() == 'pam4')
        self.readout_out_dim = 4 if self.is_classification else 1
        self.readout = nn.Linear(self.N_neurons, self.readout_out_dim)
        
        # --- 3. 归一化层 ---
        self.norm_layer = nn.BatchNorm1d(self.N_neurons)

        # --- 4. 缓冲区注册 ---
        self.register_buffer('t', torch.from_numpy(p['t']).float())
        self.register_buffer('omega', torch.from_numpy(p['omega']).cfloat())
        
        # 兼容性 Mask (PM模式不使用，但为了防报错保留)
        self.register_buffer('input_mask_matrix', torch.zeros(1)) 
        self.register_buffer('fixed_phase_mask', torch.zeros(1))
            
        self.register_buffer('neuron_indices', torch.from_numpy(p['neuron_indices']).long())
        
        # 色散算子
        dispersion_op = torch.exp(1j * p['beta2_loop_total'] / 2 * self.omega**2)
        self.register_buffer('dispersion_op', dispersion_op)
        
        # PM 模式 RF 载波预计算
        if p.get('injection_mode') == 'pm_nonlinear':
            t_idx = torch.arange(p['N_points'], dtype=torch.float32)
            # sin(2 * pi * f * t)，频率对齐 index step
            rf_wave = torch.sin(2 * np.pi * p['f_mod_index_step'] * t_idx / p['N_points'])
            self.register_buffer('rf_wave', rf_wave)

    def init_toeplitz_kernel(self, target_rho=0.96, delay_slope=1.5, random_phase=0.05):
        """
        基于动态等距 (Dynamical Isometry) 的初始化:
        1. 频域设计全通(Mag=1) + 线性相位(不对称)
        2. IFFT 转时域并截取中心 K 点
        3. 构造托普利兹矩阵并计算 SVD
        4. 重缩放以补偿截断和非循环边界带来的能量损失
        """
        with torch.no_grad():
            K = self.conv_size
            N_fft = 2048 # 使用高分辨率FFT网格生成理想脉冲
            
            # A. 频域设计
            mag = torch.ones(N_fft, dtype=torch.float32)
            
            # 线性相位 = 时域位移 = 不对称性
            # slope 控制位移量。
            k_idx = torch.arange(N_fft, dtype=torch.float32) - N_fft//2
            # 归一化角频率 [-pi, pi]
            omega = k_idx * (2 * np.pi / N_fft)
            
            phase = -delay_slope * omega
            
            # 加入微小随机扰动，利于打破完美对称的鞍点，加速训练
            phase += random_phase * torch.randn(N_fft)
            
            # 合成并移位 (0频移到数组首位，符合IFFT标准)
            H_ideal = mag * torch.exp(1j * phase)
            H_ideal = torch.fft.ifftshift(H_ideal)
            
            # B. 时域转换与截取
            h_full = torch.fft.ifft(H_ideal)
            h_full = torch.fft.fftshift(h_full) # 能量中心移回数组中间
            
            center = N_fft // 2
            start = center - K // 2
            # 截取中心 K 个点
            h_trunc = h_full[start : start + K]
            
            # C. 构造托普利兹矩阵 (模拟非循环物理系统)
            # 我们需要计算在这个具体的 N_neurons 下，矩阵的真实增益
            N_sys = self.N_neurons
            T = torch.zeros((N_sys, N_sys), dtype=torch.complex64)
            k_center = K // 2 
            
            for i in range(N_sys):
                for j in range(N_sys):
                    # 托普利兹性质: T[i,j] 取决于 (i-j)
                    diff = i - j
                    kernel_idx = k_center + diff
                    # 检查是否越界 (非循环边界!)
                    if 0 <= kernel_idx < K:
                        T[i, j] = h_trunc[kernel_idx]
            
            # D. SVD 计算最大奇异值 (谱范数)
            try:
                # torch.linalg.svdvals 只返回奇异值，速度快
                sigma_max = torch.linalg.svdvals(T)[0].item()
            except:
                sigma_max = torch.norm(T).item() # fallback
            
            # E. 缩放
            if sigma_max > 1e-9:
                scale_factor = target_rho / sigma_max
            else:
                scale_factor = 1.0
            
            h_final = h_trunc * scale_factor
            
            # F. 赋值
            self.conv_kernel.data = h_final.to(torch.complex64)
            print(f"SVD Init: Size={K}, Slope={delay_slope}, Orig_Sigma={sigma_max:.3f} -> Scaled to {target_rho}")

    @staticmethod
    def _linear_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
        """
        线性移位工具：模拟非循环物理边界。
        移出部分丢弃，空出部分补零。
        与 torch.roll (循环移位) 不同。
        """
        if shift == 0: return x
        N = x.shape[0]
        result = torch.zeros_like(x)
        
        if shift > 0:
            # 向右移 (Index增加): result[shift:] = x[:-shift]
            if shift < N:
                result[shift:] = x[:-shift]
        else:
            # 向左移 (Index减小): result[:shift] = x[-shift:]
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
        """
        核心物理演化循环
        """
        device = self.conv_kernel.device
        num_total_samples = u_windows_all.shape[0]

        # 直接使用 SVD 初始化后的核，不再强制除以 L1 范数
        # 这样保持了初始化设定的精确谱半径
        conv_kernel = self.get_conv_kernel()
        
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
            m_history = []

        injection_mode = self.p.get('injection_mode', 'pm_nonlinear')

        for k in range(num_total_samples):
            current_window = u_windows_all[k, :] 
            
            # --- 1. 物理注入层 (PM Mode) ---
            if injection_mode == 'pm_nonlinear':
                u_val = current_window.mean()
                m_t = self.input_scaling * u_val
                
                # PM: exp(j * m * sin(wt))
                phase_mod_signal = torch.exp(1j * m_t * self.rf_wave)
                A_w_input_comb = torch.fft.fftshift(torch.fft.fft(phase_mod_signal, norm='ortho'))
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input_comb), norm='ortho')
                
                if debug: m_history.append(m_t.item())
            
            elif injection_mode == 'center':
                # Center Mode
                A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
                center_idx_neuron = len(self.p['neuron_indices']) // 2
                u_t = current_window.mean()
                A_w_input[self.p['neuron_indices'][center_idx_neuron]] = self.input_scaling * u_t
                A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho')
                if debug: m_history.append(u_t.item())
            else:
                A_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)

            # --- 2. 环路演化 ---
            A_input = IQ_RCNN._nan_to_num_complex(A_input)
            
            # Leaky Integrator
            A = IQ_RCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            
            # Dispersion
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm='ortho'))
            A_w = IQ_RCNN._nan_to_num_complex(A_w * self.dispersion_op)
            
            # IQ Convolution (使用 Linear Shift 模拟非循环边界)
            A_w_convolved = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                # offset: kernel中心在half, i=0 -> offset=-half*step
                offset = (i - half) * step
                
                # 关键：使用 _linear_shift 代替 torch.roll
                # 模拟真实的非循环物理连接
                shifted_A = IQ_RCNN._linear_shift(A_w, int(offset))
                
                A_w_convolved += conv_kernel[i] * shifted_A
                
            A_w_convolved = IQ_RCNN._nan_to_num_complex(A_w_convolved)

            # IFFT back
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
            if injection_mode in ['pm_nonlinear', 'center']:
                m_arr = np.array(m_history).reshape(-1, 1)
                debug_data['projected_inputs'] = np.repeat(m_arr, 32, axis=1)
            else:
                debug_data['projected_inputs'] = np.zeros((num_total_samples, 32))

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