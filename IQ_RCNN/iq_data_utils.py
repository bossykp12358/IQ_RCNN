# iq_data_utils.py - IQ版本的数据生成工具

import numpy as np
import os

def load_fsdd_data(data_dir: str, num_coeffs: int = 18):
    """
    加载 FSDD 数据集并预处理
    将每段音频提取 MFCC 并对时间帧取平均，得到一个长度为 num_coeffs 的一维向量。
    这个向量将被视为长度为 num_coeffs 的时间序列送入储备池。
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("处理 FSDD 数据集需要 librosa 库，请运行 `pip install librosa`")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"找不到目录: {data_dir}。请确保音频存放在该目录下。")

    files = [f for f in os.listdir(data_dir) if f.endswith('.wav')]
    if len(files) == 0:
        raise ValueError(f"在 {data_dir} 中未找到 .wav 文件！")

    X_list = []
    y_list = []

    for f in files:
        # FSDD 命名格式: digit_speaker_index.wav
        label = int(f.split('_')[0])
        filepath = os.path.join(data_dir, f)
        
        # 加载音频
        signal, sr = librosa.load(filepath, sr=None)
        
        # 提取 MFCC (librosa 默认形状为 [n_mfcc, time_frames])
        mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=num_coeffs, n_fft=1024, hop_length=256)
        
        # 在时间帧维度取平均 (对齐 MATLAB 中的 mean(mfccs, 1))
        mfcc_mean = np.mean(mfccs, axis=1) 
        
        # 归一化 (对齐 MATLAB 中的 norm)
        norm_val = np.linalg.norm(mfcc_mean) + 1e-12
        mfcc_seq = mfcc_mean / norm_val
        
        X_list.append(mfcc_seq)
        y_list.append(label)

    X = np.stack(X_list, axis=0) # 形状: [N_samples, num_coeffs]
    y = np.array(y_list, dtype=np.int64) # 形状: [N_samples]

    # 打乱数据以保证训练效果
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]

def generate_narma10_data(data_len, seed):
    np.random.seed(seed)
    u = np.random.rand(data_len) * 0.5
    y = np.zeros(data_len)
    order = 10
    for k in range(order, data_len):
        y_hist = y[k-order:k]
        y[k] = 0.3 * y[k-1] + 0.05 * y[k-1] * np.sum(y_hist) + 1.5 * u[k-order] * u[k-1] + 0.1
    return u, y

def generate_pam4_data(num_symbols, samples_per_symbol, snr_dB):
    PAM4_levels = np.array([-3, -1, 1, 3])
    np.random.seed(0) # for reproducibility
    symbol_indices = np.random.randint(0, len(PAM4_levels), num_symbols)
    s_symbols = PAM4_levels[symbol_indices]
    original_signal = np.repeat(s_symbols, samples_per_symbol)
    
    signal_after_isi = original_signal.copy().astype(float)
    L = len(original_signal)
    
    #Non-causal filter from your formula
    for p in range(7, L - 3):
      signal_after_isi[p] = (0.08 * original_signal[p+2] - 0.12 * original_signal[p+1] + 
                             1.0  * original_signal[p]   + 0.18 * original_signal[p-1] - 
                             0.1  * original_signal[p-2] + 0.091* original_signal[p-3] - 
                             0.05 * original_signal[p-4] + 0.04 * original_signal[p-5] + 
                            0.03 * original_signal[p-6] + 0.01 * original_signal[p-7])

    signal_after_nonlinearity = signal_after_isi+ 0.036 * signal_after_isi**2 - 0.011 * signal_after_isi**3
    
    signal_power = np.var(signal_after_nonlinearity)
    noise_power = signal_power / (10**(snr_dB / 10))
    noise = np.sqrt(noise_power) * np.random.randn(len(signal_after_nonlinearity))
    distorted_signal = signal_after_nonlinearity + noise
    
    distorted_signal = distorted_signal / np.std(distorted_signal)
    return distorted_signal, original_signal

def generate_mackey_glass(data_len: int, tau: int = 17, seed: int = 42, 
                          n: int = 10, beta: float = 0.2, gamma: float = 0.1, 
                          delta_t: float = 1.0, steps_per_sample: int = 10) -> np.ndarray:
    """
    生成 Mackey-Glass 混沌时间序列 (修复版)
    """
    np.random.seed(seed)
    
    # 【关键修复】: 
    # 我们需要生成的有效点数是 data_len
    # 但是我们需要扔掉 transient 个点作为冲刷
    # 所以总共需要模拟的点数 = data_len + transient
    transient = 2000
    num_sim_points = data_len + transient
    
    # 总积分步数 (数值积分的微步)
    total_steps = num_sim_points * steps_per_sample
    
    # 历史缓冲长度 (用于延迟项 x(t-tau))
    history_len = int(tau * steps_per_sample / delta_t) + 100
    
    # 初始化数组
    # times 只是用于调试，长度匹配 total_steps
    # x 是状态数组，长度需要包含历史缓冲 + 模拟步数
    x = np.zeros(history_len + total_steps)
    
    # 初始化历史 (从随机值开始)
    x[:history_len] = 1.2 + 0.1 * np.random.randn(history_len)
    
    dt = delta_t / steps_per_sample
    tau_steps = int(tau / dt)
    
    # RK4 积分
    # 从 history_len 开始，一直积分到数组结束
    for i in range(history_len, len(x) - 1):
        xt = x[i]
        xt_tau = x[i - tau_steps]
        
        def mg_eq(x_val, x_tau_val):
            return beta * x_tau_val / (1 + x_tau_val**n) - gamma * x_val
        
        k1 = mg_eq(xt, xt_tau)
        k2 = mg_eq(xt + 0.5*dt*k1, xt_tau)
        k3 = mg_eq(xt + 0.5*dt*k2, xt_tau)
        k4 = mg_eq(xt + dt*k3, xt_tau)
        
        x[i+1] = xt + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    
    # 降采样并取值
    # sampled_indices 是相对于 history_len 之后的索引
    # 我们只取 transient 之后的部分，长度正好是 data_len
    sampled_indices = np.arange(transient, transient + data_len) * steps_per_sample
    
    # 加上 history offset 得到在 x 数组中的真实索引
    valid_indices = sampled_indices + history_len
    
    # 截取最终序列
    final_seq = x[valid_indices]
    
    # 归一化到 [0, 1]
    if final_seq.max() > final_seq.min():
        final_seq = (final_seq - final_seq.min()) / (final_seq.max() - final_seq.min())
    
    # 中心化调整
    # final_seq = final_seq * 0.8 + 0.1
    
    return final_seq.astype(np.float32)