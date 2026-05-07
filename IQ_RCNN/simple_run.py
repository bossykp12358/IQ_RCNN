# simple_run.py - 简化的IQ运行脚本
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import glob

# 设置matplotlib后端
import matplotlib
matplotlib.use('Agg')

def generate_pam4_data(num_symbols, samples_per_symbol, snr_dB):
    PAM4_levels = np.array([-3, -1, 1, 3])
    np.random.seed(0)
    symbol_indices = np.random.randint(0, len(PAM4_levels), num_symbols)
    s_symbols = PAM4_levels[symbol_indices]
    original_signal = np.repeat(s_symbols, samples_per_symbol)
    
    signal_after_isi = original_signal.copy().astype(float)
    L = len(original_signal)
    
    for p in range(7, L - 3):
       signal_after_isi[p] = (0.08 * original_signal[p+2] - 0.12 * original_signal[p+1] + 
                              1.0  * original_signal[p]   + 0.18 * original_signal[p-1] - 
                              0.1  * original_signal[p-2] + 0.091* original_signal[p-3] - 
                              0.05 * original_signal[p-4] + 0.04 * original_signal[p-5] + 
                              0.03 * original_signal[p-6] + 0.01 * original_signal[p-7])

    signal_after_nonlinearity = signal_after_isi + 0.036 * signal_after_isi**2 - 0.011 * signal_after_isi**3
    
    signal_power = np.var(signal_after_nonlinearity)
    noise_power = signal_power / (10**(snr_dB / 10))
    noise = np.sqrt(noise_power) * np.random.randn(len(signal_after_nonlinearity))
    distorted_signal = signal_after_nonlinearity + noise
    
    distorted_signal = distorted_signal / np.std(distorted_signal)
    return distorted_signal, original_signal

class SimpleIQModel(nn.Module):
    def __init__(self):
        super().__init__()
        # IQ卷积核参数（复数）
        self.conv_kernel_real = nn.Parameter(torch.randn(7, dtype=torch.float32) * 0.1)
        self.conv_kernel_imag = nn.Parameter(torch.randn(7, dtype=torch.float32) * 0.1)
        
        # 其他参数
        self.G0_dB = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))
        self.readout = nn.Linear(128, 4)
        self.norm_layer = nn.LayerNorm(128)
        
    def get_conv_kernel(self):
        conv_complex = torch.complex(self.conv_kernel_real, self.conv_kernel_imag)
        norm = torch.linalg.norm(conv_complex)
        return conv_complex / (norm + 1e-8)
    
    def forward(self, x):
        # 简化的前向传播
        conv_kernel = self.get_conv_kernel()
        
        # 模拟reservoir状态
        batch_size = x.shape[0]
        reservoir_states = torch.randn(batch_size, 128)
        
        # 应用卷积核影响
        kernel_magnitude = torch.abs(conv_kernel).mean()
        reservoir_states = reservoir_states * kernel_magnitude * self.G0_dB
        
        # 归一化和读出
        normalized_states = self.norm_layer(reservoir_states)
        predictions = self.readout(normalized_states)
        return predictions

def main():
    print("--- 启动IQ调制器版本测试 ---")
    
    # 创建输出目录
    os.makedirs('IQ_results', exist_ok=True)
    
    # 清除旧文件
    old_files = glob.glob('IQ_results/*')
    for file in old_files:
        try:
            os.remove(file)
            print(f"移除旧文件: {file}")
        except Exception as e:
            print(f"移除失败 {file}: {e}")
    
    # 生成数据
    print("--- 生成PAM4数据 ---")
    u, y_target_cont = generate_pam4_data(num_symbols=500, samples_per_symbol=1, snr_dB=20)
    pam_levels = np.array([-3, -1, 1, 3], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    y_target = np.vectorize(level_to_idx.get)(y_target_cont)
    
    # 准备数据
    Input_Windows = np.array([u[k:k+1] for k in range(len(u)-1)])
    Target_Outputs = np.array([y_target[k+1] for k in range(len(u)-1)])
    
    # 转换为torch
    u_torch = torch.from_numpy(Input_Windows).float()
    y_torch = torch.from_numpy(Target_Outputs).long()
    
    # 分割数据
    train_len = 300
    test_len = 100
    u_train = u_torch[:train_len]
    y_train = y_torch[:train_len]
    u_test = u_torch[train_len:train_len+test_len]
    y_test = y_torch[train_len:train_len+test_len]
    
    # 初始化模型
    print("--- 初始化IQ模型 ---")
    model = SimpleIQModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # 训练
    print("--- 开始训练 ---")
    epoch_losses = []
    param_history = {
        'G0_dB': [],
        'conv_real': [],
        'conv_imag': [],
        'conv_magnitude': []
    }
    
    num_epochs = 50
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        predictions = model(u_train)
        loss = criterion(predictions, y_train)
        loss.backward()
        optimizer.step()
        
        epoch_losses.append(float(loss.item()))
        
        # 记录参数
        param_history['G0_dB'].append(float(model.G0_dB.item()))
        conv_kernel = model.get_conv_kernel()
        param_history['conv_real'].append(conv_kernel.real.detach().cpu().numpy())
        param_history['conv_imag'].append(conv_kernel.imag.detach().cpu().numpy())
        param_history['conv_magnitude'].append(torch.abs(conv_kernel).detach().cpu().numpy())
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
    
    # 评估
    print("--- 评估模型 ---")
    model.eval()
    with torch.no_grad():
        test_predictions = model(u_test)
        predicted_classes = torch.argmax(test_predictions, dim=1).numpy()
        target_classes = y_test.numpy()
        
        ser = float(np.mean(predicted_classes != target_classes))
        print(f"Symbol Error Rate (SER): {ser:.4f}")
    
    # 可视化
    print("--- 生成可视化 ---")
    
    # 训练损失
    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses, 'b-', linewidth=2)
    plt.title('IQ Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('IQ_results/iq_training_loss.png', dpi=150)
    
    # 卷积核演化
    plt.figure(figsize=(15, 8))
    
    # G0_dB变化
    plt.subplot(2, 4, 1)
    plt.plot(param_history['G0_dB'], 'b-', linewidth=2)
    plt.title('G0_dB Evolution')
    plt.xlabel('Epoch')
    plt.ylabel('G0_dB')
    plt.grid(True)
    
    # 卷积核实部演化
    plt.subplot(2, 4, 2)
    for i in range(7):
        real_vals = [x[i] for x in param_history['conv_real']]
        plt.plot(real_vals, label=f'Real[{i}]', alpha=0.8)
    plt.title('Conv Kernel Real Parts')
    plt.xlabel('Epoch')
    plt.ylabel('Real Value')
    plt.legend(fontsize=8)
    plt.grid(True)
    
    # 卷积核虚部演化
    plt.subplot(2, 4, 3)
    for i in range(7):
        imag_vals = [x[i] for x in param_history['conv_imag']]
        plt.plot(imag_vals, label=f'Imag[{i}]', alpha=0.8)
    plt.title('Conv Kernel Imag Parts')
    plt.xlabel('Epoch')
    plt.ylabel('Imag Value')
    plt.legend(fontsize=8)
    plt.grid(True)
    
    # 卷积核幅度演化
    plt.subplot(2, 4, 4)
    for i in range(7):
        mag_vals = [x[i] for x in param_history['conv_magnitude']]
        plt.plot(mag_vals, label=f'Mag[{i}]', alpha=0.8)
    plt.title('Conv Kernel Magnitudes')
    plt.xlabel('Epoch')
    plt.ylabel('Magnitude')
    plt.legend(fontsize=8)
    plt.grid(True)
    
    # 最终卷积核
    conv_kernel_final = model.get_conv_kernel()
    plt.subplot(2, 4, 5)
    plt.plot(conv_kernel_final.real.detach().cpu().numpy(), 'b-o', label='Real')
    plt.plot(conv_kernel_final.imag.detach().cpu().numpy(), 'r-s', label='Imag')
    plt.title('Final Conv Kernel')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    
    # 复数平面
    plt.subplot(2, 4, 6)
    real_vals = conv_kernel_final.real.detach().cpu().numpy()
    imag_vals = conv_kernel_final.imag.detach().cpu().numpy()
    plt.scatter(real_vals, imag_vals, s=100, alpha=0.7)
    for i, (r, im) in enumerate(zip(real_vals, imag_vals)):
        plt.annotate(f'{i}', (r, im), xytext=(5, 5), textcoords='offset points')
    plt.title('Conv Kernel in Complex Plane')
    plt.xlabel('Real')
    plt.ylabel('Imag')
    plt.grid(True)
    plt.axis('equal')
    
    # 频域响应
    plt.subplot(2, 4, 7)
    kernel_fft = torch.fft.fft(conv_kernel_final)
    plt.plot(torch.abs(kernel_fft).detach().cpu().numpy(), 'g-', linewidth=2)
    plt.title('Conv Kernel Frequency Response')
    plt.xlabel('Frequency Index')
    plt.ylabel('Magnitude')
    plt.grid(True)
    
    # 预测结果
    plt.subplot(2, 4, 8)
    num_show = min(30, len(predicted_classes))
    plt.plot(target_classes[:num_show], 'b-o', label='Target', alpha=0.8)
    plt.plot(predicted_classes[:num_show], 'r-s', label='Predicted', alpha=0.8)
    plt.title(f'PAM4 Prediction (SER={ser:.3f})')
    plt.xlabel('Sample Index')
    plt.ylabel('Class')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('IQ_results/iq_conv_kernel_evolution.png', dpi=150)
    
    # 保存指标
    metrics = {
        'task': 'pam4',
        'ser': ser,
        'final_G0_dB': float(model.G0_dB.item()),
        'final_conv_kernel_real': conv_kernel_final.real.detach().cpu().numpy().tolist(),
        'final_conv_kernel_imag': conv_kernel_final.imag.detach().cpu().numpy().tolist(),
        'train_loss_last': epoch_losses[-1] if len(epoch_losses) > 0 else None
    }
    with open('IQ_results/iq_metrics_pam4.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    print("--- IQ版本运行完成！ ---")
    print(f"结果保存在: IQ_results/")
    print("生成的文件:")
    for file in os.listdir('IQ_results'):
        print(f"  - {file}")
    
    # 显示最终结果
    print(f"\n最终结果:")
    print(f"  SER: {ser:.4f}")
    print(f"  G0_dB: {model.G0_dB.item():.4f}")
    print(f"  卷积核实部: {conv_kernel_final.real.detach().cpu().numpy()}")
    print(f"  卷积核虚部: {conv_kernel_final.imag.detach().cpu().numpy()}")

if __name__ == '__main__':
    main()

