# iq_model.py - IQ调制器版本的RCNN模型

import torch
import torch.nn as nn
import numpy as np

class IQ_RCNN(nn.Module):
    def __init__(self, p):
        super().__init__()
        
        # --- 1. 声明可训练参数 ---
        # 用IQ卷积核替换相位调制器
        conv_size = p.get('conv_kernel_size', 7)
        # 非平凡对称初始化，让相邻虚拟神经元立即产生耦合
        if conv_size == 7:
            # 中心脉冲 + 小随机噪声，促进梯度学习
            init_real = torch.zeros(conv_size, dtype=torch.float32)
            mid = conv_size // 2
            init_real[mid] = 0.8  # 中心稍小于1
            # 添加小随机噪声促进学习
            init_real += 0.1 * torch.randn(conv_size)
            init_imag = 0.05 * torch.randn(conv_size)  # 小的虚部
        else:
            init_real = torch.zeros(conv_size, dtype=torch.float32)
            mid = conv_size // 2
            init_real[mid] = 0.8
            init_real += 0.1 * torch.randn(conv_size)
            init_imag = 0.05 * torch.randn(conv_size)
        
        # 核心物理可训练参数：频域 IQ 卷积核
        # - Ridge 模式：这是唯一通过反向传播更新的模型参数（见 iq_main.py 中 train_mode=='ridge'）
        # - Full 模式：在 Phase2 解冻后，与读出层和 BN 一起联合训练
        self.conv_kernel = nn.Parameter((init_real + 1j * init_imag).to(torch.complex64))
        
        # 环路总增益固定为1（训练时不再学习环路增益，只学习卷积核）
        # 为保持兼容，提供常量缓冲区；get_G0_dB() 将返回 1.0
        self.register_buffer('G0_const', torch.tensor(1.0, dtype=torch.float32))

        # --- 2. 读出层也是模型的一部分，同样可训练 ---
        self.is_classification = (str(p.get('task', '')).lower() == 'pam4')
        self.readout_out_dim = 4 if self.is_classification else 1
        # 数字读出层参数（线性分类 / 回归）：
        # - Full 模式：Phase1 + Phase2 中通过反向传播更新（见 iq_main.py 中 full 分支）
        # - Ridge 模式：不参与梯度训练，读出权重由闭式岭回归解 W_out 给出
        self.readout = nn.Linear(p['N_virtual_neurons'], self.readout_out_dim)
        
        # --- 3. 添加归一化层来解决幅度问题 ---
        # 修正：使用BatchNorm1d替代LayerNorm。
        # LayerNorm是逐样本归一化，会破坏PAM4任务中样本间的能量差异（幅度信息）。
        # BatchNorm1d是逐特征归一化（跨样本），它能将特征拉到标准正态分布，但保留了
        # 样本A比样本B“强”这种相对幅度信息，这对PAM4至关重要，同时解决了数值稳定性问题。
        # 归一化层参数（BatchNorm1d 的 gamma / beta）：
        # - 被包含在 model.parameters() 中
        # - Ridge 模式：在 iq_main.py 中被统一 requires_grad=False 冻结，不参与训练
        # - Full 模式：Phase1 冻结；Phase2 解冻后与 conv_kernel、readout 一起训练
        self.norm_layer = nn.BatchNorm1d(p['N_virtual_neurons'])

        # --- 4. 将固定的物理参数和网格定义为"缓冲区" ---
        self.register_buffer('t', torch.from_numpy(p['t']).float())
        self.register_buffer('omega', torch.from_numpy(p['omega']).cfloat())
        self.register_buffer('input_mask_matrix', torch.from_numpy(p['input_mask_matrix']).float())
        self.register_buffer('fixed_phase_mask', torch.from_numpy(p['fixed_phase_mask']).cfloat())
        # 修正索引：Python是0-indexed
        self.register_buffer('neuron_indices', torch.from_numpy(p['neuron_indices']).long())

        # --- 5. 预先计算固定不变的算子 ---
        dispersion_op = torch.exp(1j * p['beta2_loop_total'] / 2 * self.omega**2)
        self.register_buffer('dispersion_op', dispersion_op)
        
        # --- 6. 存储其他常量 ---
        self.p = p  # 保存参数字典
        # 线性衰减因子（<1 保持稳定），默认0.95；与旧参数兼容
        self.leak_rate = float(p.get('leak_rate', 0.9))
        self.input_scaling = p['input_scaling']
        self.N_points = p['N_points']
        self.conv_size = conv_size

    @staticmethod
    def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
        """Like torch.nan_to_num but for complex tensors with autograd support."""
        if z.is_complex():
            real = torch.nan_to_num(z.real)
            imag = torch.nan_to_num(z.imag)
            return torch.complex(real, imag)
        return torch.nan_to_num(z)

    def get_conv_kernel(self):
        """返回当前可训练的IQ卷积核（不做能量归一或缩放）。"""
        return self.conv_kernel
    
    def get_G0_dB(self):
        """返回固定环路增益（=1.0），用于兼容旧代码路径。"""
        return self.G0_const

    def _run_reservoir_physics(self, u_windows_all: torch.Tensor, washout_len: int, debug=False):
        """
        执行核心物理环路演化。
        统一供 forward (full training) 和 get_states (ridge regression) 调用。
        """
        device = self.conv_kernel.device
        num_total_samples = u_windows_all.shape[0]

        # --- 获取归一化的卷积核 ---
        conv_kernel = self.get_conv_kernel()
        # 稳定化：用L1范数约束卷积算子增益，避免一次卷积就放大
        safe_den = torch.sum(torch.abs(conv_kernel)).clamp(min=1.0)
        conv_kernel_eff = conv_kernel / safe_den
        
        # --- 准备卷积核在频域的padding ---
        # 注意：如果不需要展示padding后的kernel，这里其实不需要显式构造kernel_padded，
        # 但为了保持和原代码逻辑一致（虽然原代码也没用它做fft，而是直接用频域卷积），
        # 这里重点是计算 eff_kernel 供频域循环卷积使用。
        
        center_idx = self.N_points // 2
        step = int(self.p['f_mod_index_step'])
        half = self.conv_size // 2

        # --- 环路演化 ---
        A = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
        reservoir_states = []
        debug_data = None
        
        if debug:
            debug_data = {
                'neuron_states_over_time': [],
                'projected_inputs': (u_windows_all @ self.input_mask_matrix.T).cpu().numpy(),
                'loop_energy_over_time': []
            }

        # 遍历所有时间步
        for k in range(num_total_samples):
            current_window = u_windows_all[k, :]
            
            # 输入编码（时域到频域投影）
            input_freq_amplitudes = self.input_scaling * (self.input_mask_matrix @ current_window)
            A_w_input = torch.zeros(self.N_points, dtype=torch.complex64, device=device)
            
            # 根据注入模式选择注入方式
            if self.p.get('injection_mode', 'center') == 'center':
                # center模式：直接注入到中心频点，不使用掩膜矩阵
                center_idx_neuron = len(self.neuron_indices) // 2
                u_t = current_window.mean()  # 当前符号幅度
                A_w_input[self.neuron_indices[center_idx_neuron]] = self.input_scaling * u_t
            else:
                # masked模式：使用掩膜矩阵分布到多个频点
                A_w_input[self.neuron_indices] = input_freq_amplitudes * self.fixed_phase_mask.squeeze()
            
            A_input = torch.fft.ifft(torch.fft.ifftshift(A_w_input), norm='ortho') #把输入的频点变换到时域作为输入信号
            # 数值保护（兼容复数）
            A_input = IQ_RCNN._nan_to_num_complex(A_input)
            
            # 应用环路物理学：固定环路增益为1，叠加输入后施加线性衰减以保持稳定
            # 修正：标准的Leaky Integrator应该是 A_new = A_old * leak + Input
            A = IQ_RCNN._nan_to_num_complex(A * self.leak_rate + A_input)
            A_w = torch.fft.fftshift(torch.fft.fft(A, norm='ortho'))
            A_w = IQ_RCNN._nan_to_num_complex(A_w * self.dispersion_op)
            
            # IQ卷积核：在频域做循环卷积
            A_w_convolved = torch.zeros_like(A_w)
            for i in range(self.conv_size):
                offset = (i - half) * step
                A_w_convolved += conv_kernel_eff[i] * torch.roll(A_w, shifts=int(offset))
            A_w_convolved = IQ_RCNN._nan_to_num_complex(A_w_convolved)

            # 时域回转，为下一圈做准备
            A = torch.fft.ifft(torch.fft.ifftshift(A_w_convolved), norm='ortho')
            A = IQ_RCNN._nan_to_num_complex(A)
            
            # 优化：直接复用卷积后的频域状态，避免多余的FFT/IFFT往返
            A_w_final = A_w_convolved
            
            # 只在训练和测试阶段记录状态，以节省内存（不再对读出做能量归一化）
            if k >= washout_len:
                current_states = torch.abs(A_w_final[self.neuron_indices])**2
                reservoir_states.append(current_states)
            
            if debug:
                debug_data['neuron_states_over_time'].append(A_w_final.clone().cpu().numpy())
                debug_data['loop_energy_over_time'].append(torch.sum(torch.abs(A_w_final)**2).item())
        
        # 将所有记录的状态堆叠成一个张量
        ReservoirStates = torch.stack(reservoir_states)
        # 若仍出现数值问题，LayerNorm前再做一次保护
        ReservoirStates = torch.nan_to_num(ReservoirStates)

        return ReservoirStates, debug_data

    def forward(self, u_windows_all, washout_len, debug=False):
        """
        前向传播：物理层 -> 归一化 -> 读出层
        """
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        
        # --- 自动归一化和读出 ---
        # 使用BatchNorm1d，适用于所有任务，既稳健又保留幅度信息
        normalized_states = self.norm_layer(ReservoirStates)
            
        predictions = self.readout(normalized_states)
        if not self.is_classification:
            predictions = predictions.squeeze(-1)

        if debug:
            return predictions, debug_data
        else:
            return predictions

    def get_states(self, u_windows_all: torch.Tensor, washout_len: int, debug=False) -> torch.Tensor:
        """
        仅返回归一化后的 reservoir 状态序列，用于岭回归读出。
        """
        ReservoirStates, debug_data = self._run_reservoir_physics(u_windows_all, washout_len, debug)
        
        # 同样应用BN，保证特征分布合理
        # 注意：在eval模式下，BN会使用运行均值/方差；在train模式下使用当前batch统计量
        # Ridge阶段通常是一次性跑完整个batch，所以处于train模式是合理的
        normalized_states = self.norm_layer(ReservoirStates)
        
        if debug:
            return normalized_states, debug_data
        else:
            return normalized_states
