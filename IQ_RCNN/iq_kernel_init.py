import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class SpectralKernelInitializer:
    def __init__(self, n_neurons=64, kernel_size=13, n_fft=2048, device='cpu'):
        """
        初始化器配置
        :param n_neurons: 实际物理系统中的神经元数量 (构建雅可比矩阵的大小 N)
        :param kernel_size: 物理卷积核的尺寸 K (截断窗口大小)
        :param n_fft: 用于生成理想频谱的FFT点数 (建议远大于 K，例如 2048，以获得高分辨率的时域波形)
        :param device: 计算设备
        """
        self.N = n_neurons
        self.K = kernel_size
        self.N_fft = n_fft
        self.device = device
        
        if self.K % 2 == 0:
            print("Warning: Kernel size is even. Center alignment might be slightly off.")

    def generate(self, target_rho=1, delay_slope=0.0, random_phase_scale=0.0):
        """
        生成并优化卷积核
        :param target_rho: 目标谱半径 (最大奇异值)，通常设为 0.95~0.99
        :param delay_slope: 线性相位的斜率 (控制群延时/不对称性)。
                            0 = 对称; 非0 = 不对称/分数延时。建议范围 -5.0 ~ 5.0
        :param random_phase_scale: 随机相位扰动的强度。0 = 纯线性相位; >0 = 增加随机性
        :return: final_kernel (Tensor), diagnostics (Dict)
        """
        # --- Step 1: 频域设计 (Spectral Design) ---
        # 构造理想全通滤波器: 幅度 = 1
        mag = torch.ones(self.N_fft, dtype=torch.float32, device=self.device)
        
        # 构造相位
        # 频率索引 k: [-pi, pi]
        k_idx = torch.arange(self.N_fft, dtype=torch.float32, device=self.device) - self.N_fft // 2
        
        # A. 线性相位 (制造时域位移/不对称性)
        # 归一化频率 omega \in [-pi, pi]
        omega = k_idx * (2 * np.pi / self.N_fft)
        linear_phase = -delay_slope * omega 
        
        # B. 随机相位 (打破完美规律)
        random_phase = torch.randn(self.N_fft, device=self.device) * random_phase_scale
        
        # 总相位
        total_phase = linear_phase + random_phase
        
        # 合成频域信号 H(w)
        # 注意: 需要 ifftshift 把零频移回数组首位，符合 IFFT 标准输入格式
        H_ideal = mag * torch.exp(1j * total_phase)
        H_ideal = torch.fft.ifftshift(H_ideal)
        
        # --- Step 2: 时域转换 (IFFT) ---
        h_full = torch.fft.ifft(H_ideal)
        # fftshift 把能量中心移回数组中间 (index = N_fft // 2)
        h_full = torch.fft.fftshift(h_full)
        
        # --- Step 3: 截取 (Truncation) ---
        center_idx = self.N_fft // 2
        start = center_idx - self.K // 2
        end = start + self.K
        
        # h_trunc 就是我们物理上受限的卷积核
        h_trunc = h_full[start:end]
        
        # --- Step 4: 构造雅可比矩阵 (Toeplitz Construction) ---
        # 模拟真实的物理连接：非循环，带状矩阵
        # 矩阵大小 N x N (神经元数量)
        J_matrix = torch.zeros((self.N, self.N), dtype=torch.complex64, device=self.device)
        
        # 卷积核中心在 h_trunc 中的索引
        k_center_idx = self.K // 2
        
        for i in range(self.N): # Row index (Output neuron)
            for j in range(self.N): # Col index (Input neuron)
                # 托普利兹性质: 取决于 (i - j)
                # 对应的卷积核索引 offset
                kernel_idx = k_center_idx + (i - j)
                
                # 检查索引是否在卷积核范围内 (Valid Padding)
                # 如果超出，说明物理上这两个神经元太远，无法连接，值为0
                if 0 <= kernel_idx < self.K:
                    J_matrix[i, j] = h_trunc[kernel_idx]
        
        # --- Step 5: SVD 分解与奇异值计算 ---
        # 计算最大奇异值 (Spectral Norm)
        try:
            # torch.linalg.svd 会返回 U, S, Vh。S 是奇异值向量(从大到小排列)
            _, S, _ = torch.linalg.svd(J_matrix)
            sigma_max = S[0].item()
            singular_values = S.cpu().numpy()
        except RuntimeError:
            print("SVD failed numerically, using approximation.")
            sigma_max = torch.max(torch.abs(h_trunc)).item() * self.K # 粗略估计
            singular_values = []

        # --- Step 6: 反向缩放 (Rescaling) ---
        if sigma_max > 1e-9:
            scale_factor = target_rho / sigma_max
        else:
            scale_factor = 1.0
            
        h_final = h_trunc * scale_factor
        
        # 更新矩阵以便返回用于分析
        J_final = J_matrix * scale_factor
        S_final = S * scale_factor if len(singular_values) > 0 else []

        # 打包诊断信息
        diagnostics = {
            'h_full_abs': torch.abs(h_full).cpu().numpy(),
            'h_trunc_complex': h_trunc.cpu().numpy(),
            'h_final_complex': h_final.cpu().numpy(),
            'singular_values': S_final.cpu().numpy(), # 最终的奇异值分布
            'jacobian_matrix': J_final.cpu().numpy(),
            'phase_profile': total_phase.cpu().numpy(),
            'original_sigma': sigma_max,
            'scale_factor': scale_factor
        }
        
        return h_final, diagnostics

    def plot_diagnostics(self, diag):
        """
        可视化初始化结果
        """
        plt.figure(figsize=(15, 10))
        
        # 1. 频域相位设计
        plt.subplot(2, 3, 1)
        plt.plot(diag['phase_profile'])
        plt.title("Designed Phase Profile (Frequency Domain)")
        plt.xlabel("Frequency Bin"); plt.ylabel("Phase (rad)")
        plt.grid(True, alpha=0.3)
        
        # 2. 时域全响应 (IFFT result)
        plt.subplot(2, 3, 2)
        full_mag = diag['h_full_abs']
        plt.plot(full_mag)
        # 标出截取窗口
        center = len(full_mag) // 2
        plt.axvspan(center - self.K//2, center + self.K//2, color='red', alpha=0.2, label='Truncation Window')
        plt.title("Full Time-Domain Response (IFFT)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. 截取后的卷积核 (最终物理参数)
        plt.subplot(2, 3, 3)
        h_final = diag['h_final_complex']
        plt.stem(np.abs(h_final), basefmt=" ")
        plt.title(f"Final Kernel Magnitude (Size={self.K})")
        plt.xlabel("Tap Index")
        plt.grid(True, alpha=0.3)
        
        # 4. 卷积核相位 (检查不对称性)
        plt.subplot(2, 3, 4)
        plt.plot(np.angle(h_final), 'o-')
        plt.title("Final Kernel Phase")
        plt.ylabel("Phase (rad)")
        plt.grid(True, alpha=0.3)
        
        # 5. 雅可比矩阵热图 (实部)
        plt.subplot(2, 3, 5)
        J_abs = np.abs(diag['jacobian_matrix'])
        plt.imshow(J_abs, cmap='viridis')
        plt.colorbar(label='Magnitude')
        plt.title(f"Jacobian Matrix ({self.N}x{self.N})")
        
        # 6. 奇异值分布 (Singular Value Spectrum)
        plt.subplot(2, 3, 6)
        sv = diag['singular_values']
        plt.plot(sv, '.-')
        plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Unitary Limit')
        plt.axhline(y=sv[0], color='g', linestyle='--', alpha=0.5, label=f'Max={sv[0]:.4f}')
        plt.title("Singular Value Spectrum")
        plt.xlabel("Index"); plt.ylabel("Singular Value")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# --- 使用示例 ---
if __name__ == "__main__":
    # 配置
    N_NEURONS = 64
    KERNEL_SIZE = 13
    TARGET_RHO = 1
    
    # 实例化
    initializer = SpectralKernelInitializer(n_neurons=N_NEURONS, kernel_size=KERNEL_SIZE)
    
    # 生成：引入一些斜率来制造不对称性
    print("Generating Asymmetric Kernel...")
    kernel, info = initializer.generate(
        target_rho=TARGET_RHO, 
        delay_slope=3,      # 关键参数：控制不对称程度 (0=对称)
        random_phase_scale=0  # 关键参数：微小扰动
    )
    
    print(f"Final Kernel Shape: {kernel.shape}")
    print(f"Final Kernel dtype: {kernel.dtype}")
    print(f"Computed Scale Factor: {info['scale_factor']:.4f}")
    
    # 画图验证
    initializer.plot_diagnostics(info)