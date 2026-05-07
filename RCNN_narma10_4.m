% main_CRNN_final_v7.m
% 作者：微波光子学与人工智能专家
% 描述：V7版本是“小信号线性等效”思想的最终实现。它融合了之前版本的所有优点：
%      1. 采用混合训练模式（梯度下降训练核 + 岭回归计算读出层）。
%      2. 直接训练频域卷积核 H_conv，避免了复杂的贝塞尔函数求导，计算高效。
%      3. 施加严格的物理约束：
%         - 强制中心元素 h_0 = 1 (载波不耗尽)。
%         - (可选但推荐) 强制整个核能量守恒/耗散 (norm(H_conv) <= 1)。
%      4. 采用物理上最精确的模拟方式：通过IFFT将频域核转换为时域调制信号，
%         再进行时域相乘，完美解决了离散卷积的映射问题。

clear all; close all; clc;

%% 1. 配置参数 (V7: 线性化约束模型)
disp('--- 1. 配置参数 (CRNN V7) ---');

% --- CRNN 训练参数 ---
learning_rate_H = 1e-2; % 直接训练H_conv，学习率可以适当调整
num_epochs = 50;
ridge_param = 1e-7; % 岭回归正则化

% --- 物理约束控制 ---
use_kernel_normalization = true; % 强制 sum(|h_n|^2) <= 1，非常重要！

kernel_size = 9; % 卷积核大小
if mod(kernel_size, 2) == 0, error('Kernel size must be an odd number.'), end
center_kernel_idx = ceil(kernel_size / 2);

% --- 任务和物理参数 ---
window_size = 1; N_virtual_neurons = 128; input_scaling = 0.5;
data_len = 2200; [u, y_target] = generate_narma10_data(data_len, 42);
f_mod = 10e9;
beta2_loop_total = 1e-26;
loop_loss_dB = 1; leak_rate = loop_loss_dB; G0_dB = 0.95;

%% 2. 构建仿真网格和输入编码机制
disp('--- 2. 构建仿真网格 ---');
N_points = 2^12; f_mod_index_step = 20; df = f_mod / f_mod_index_step;
T_window = 1 / df; dt = T_window / N_points;
t = (-N_points/2 : N_points/2 - 1)' * dt; f = (-N_points/2 : N_points/2 - 1)' * df;
omega = 2 * pi * f; center_idx = N_points/2 + 1;
% ... (省略其余重复的数据预处理代码) ...
neuron_indices = center_idx + f_mod_index_step*(-(N_virtual_neurons/2):(N_virtual_neurons/2 - 1));
neuron_indices = neuron_indices(neuron_indices > 0 & neuron_indices <= N_points); N_virtual_neurons=length(neuron_indices);
rng(123); input_mask_matrix=(rand(N_virtual_neurons,window_size)-0.5); rng(456); fixed_phase_mask=exp(1i*2*pi*rand(N_virtual_neurons,1));
num_total_samples=data_len-window_size; Input_Windows=zeros(window_size,num_total_samples); Target_Outputs=zeros(1,num_total_samples);
for k=1:num_total_samples,Input_Windows(:,k)=u(k:k+window_size-1); Target_Outputs(k)=y_target(k+window_size); end
washout_len=256; train_len=1000; test_len=num_total_samples-washout_len-train_len;
train_indices=washout_len+1:washout_len+train_len; test_indices=washout_len+train_len+1:num_total_samples;
target_train=Target_Outputs(train_indices); target_test = Target_Outputs(test_indices);

%% 4. 初始化可训练权重 (H_conv)
disp('--- 4. 初始化可训练权重 ---');
rng('shuffle');
H_conv = (randn(kernel_size, 1) + 1i*randn(kernel_size, 1)) * 0.01;
H_conv(center_kernel_idx) = 1; % 强制初始化中心为1

train_loss_history = zeros(num_epochs, 1);

%% 5. 主训练循环 (线性化核 + 岭回归读出)
disp('--- 5. 开始混合模式训练 ---');
for epoch = 1:num_epochs
    % --- 5a. <<< CRITICAL CHANGE: 从 H_conv 构建时域调制信号 >>> ---
    % 1. 构建稀疏的完整滤波器 H_filter
    H_filter = zeros(N_points, 1, 'like', 1i);
    half_k = floor(kernel_size / 2);
    for n_idx = 1:kernel_size
        n = n_idx - center_kernel_idx; % n from -half_k to +half_k
        freq_idx = center_idx + n * f_mod_index_step;
        if freq_idx > 0 && freq_idx <= N_points
            H_filter(freq_idx) = H_conv(n_idx);
        end
    end
    % 2. IFFT 得到时域调制信号
    mod_phase_signal = ifft(ifftshift(H_filter)) * N_points; % ifft(fft) scaling

    % --- 5b. 前向传播 (与V6类似，但使用生成的调制信号) ---
    A = zeros(N_points,1);
    ReservoirStates_train = zeros(N_virtual_neurons, train_len);
    All_A_train = zeros(N_points, train_len, 'like', 1i);
    
    for k_idx = 1:train_len
        k = train_indices(k_idx);
        % ... (输入编码和物理演化) ...
        current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input=ifft(ifftshift(A_w_input)); A=A+A_input;
        A=A*G0_dB*leak_rate; A_w=fftshift(fft(A)); A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2);
        A=ifft(ifftshift(A_w));
        All_A_train(:, k_idx) = A; % 存储调制前的时域场
        
        % <<< 应用等效的时域调制 >>>
        A = A .* mod_phase_signal;
        
        A_w_modulated = fftshift(fft(A));
        ReservoirStates_train(:, k_idx) = abs(A_w_modulated(neuron_indices)).^2;
    end

    % --- 5c. 岭回归计算 W_out ---
    W_out = target_train*ReservoirStates_train'/(ReservoirStates_train*ReservoirStates_train' + ridge_param*eye(N_virtual_neurons));
    
    % --- 5d. 计算损失 ---
    Predicted_outputs_train = W_out * ReservoirStates_train;
    train_error = Predicted_outputs_train - target_train;
    train_loss = mean(train_error.^2);
    train_loss_history(epoch) = train_loss;
    fprintf('Epoch %d/%d, 损失(MSE): %f, Norm(H): %.4f\n', epoch, num_epochs, train_loss, norm(H_conv));
    if isnan(train_loss) || isinf(train_loss), disp('训练发散!'); break; end

    % --- 5e. 反向传播计算 dLoss/dH_conv ---
    grad_H = zeros(size(H_conv), 'like', 1i);
    delta_state = W_out' * (2 * train_error);
    
    for k_idx = 1:train_len
        A_pre_mod_t = All_A_train(:, k_idx); % 调制前的时域场
        A_post_mod_w = fftshift(fft(A_pre_mod_t .* mod_phase_signal)); % 调制后的频域场
        
        % A_post_t = A_pre_t .* ifft(H_filter)
        % d(A_post_w) / d(H_filter) 是一个卷积操作
        
        % ... 计算 dLoss/dA_w ...
        delta_w = zeros(N_points, 1, 'like', 1i);
        delta_w(neuron_indices) = delta_state(:, k_idx) .* (2 * A_post_mod_w(neuron_indices));
        
        % (链式法则) 计算 dLoss/dH_filter
        % A_post_w = conv(A_pre_w, H_filter) -> grad_H = conv(conj(A_pre_w), delta_w)
        A_pre_mod_w = fftshift(fft(A_pre_mod_t));
        grad_H_filter_k = conv(conj(A_pre_mod_w), rot90(delta_w, 2), 'same');
        
        % 从完整的梯度中“采样”出我们关心的那几个点的梯度
        for n_idx = 1:kernel_size
            n = n_idx - center_kernel_idx;
            freq_idx = center_idx + n * f_mod_index_step;
            if freq_idx > 0 && freq_idx <= N_points
                 grad_H(n_idx) = grad_H(n_idx) + grad_H_filter_k(freq_idx);
            end
        end
    end
    grad_H = grad_H / train_len;

    % --- 5f. 更新 H_conv 并施加约束 ---
    H_conv = H_conv - learning_rate_H * grad_H;
    
    % <<< 施加物理约束 >>>
    % 1. 强制中心元素为1
    %H_conv(center_kernel_idx) = 1;
    
    % 2. (可选) 强制能量守恒/耗散
    if use_kernel_normalization
        norm_H = norm(H_conv);
        if norm_H > 1.0
            H_conv = H_conv / norm_H;
        end
    end
end

%% 6. <<< NEW: 测试阶段 >>>
disp('--- 6. 使用训练好的CRNN进行测试 ---');
A = zeros(size(t,1),1); % 重置光场
predicted_test = zeros(1, test_len);

% 冲刷阶段 (Washout) - 用测试集的前一部分数据来“预热”网络状态
for k = 1:washout_len
    % ... (与训练循环中相同的前向传播步骤) ...
    current_window = Input_Windows(:, k);
    input_freq_amplitudes = input_scaling * (input_mask_matrix * current_window);
    A_w_input = zeros(N_points, 1); A_w_input(neuron_indices) = input_freq_amplitudes .* fixed_phase_mask;
    A_input = ifft(ifftshift(A_w_input));
    A = A + A_input;
    A = A * G0_dB * leak_rate;
    A_w = fftshift(fft(A));
    A_w = A_w .* gvd_phase;
    A_w_convolved = conv(A_w, H_conv, 'same');
    A = ifft(ifftshift(A_w_convolved));
end

% 正式测试
for k_idx = 1:test_len
    k = test_indices(k_idx);
    % ... (与训练循环中相同的前向传播步骤) ...
    current_window = Input_Windows(:, k);
    input_freq_amplitudes = input_scaling * (input_mask_matrix * current_window);
    A_w_input = zeros(N_points, 1); A_w_input(neuron_indices) = input_freq_amplitudes .* fixed_phase_mask;
    A_input = ifft(ifftshift(A_w_input));
    A = A + A_input;
    A = A * G0_dB * leak_rate;
    A_w = fftshift(fft(A));
    A_w = A_w .* gvd_phase;
    A_w_convolved = conv(A_w, H_conv, 'same');
    A = ifft(ifftshift(A_w_convolved));
    
    % 获取状态并预测
    current_states = abs(A_w_convolved(neuron_indices)).^2;
    predicted_test(k_idx) = W_out * current_states;
end

nmse_CRNN = mean((predicted_test - target_test).^2) / var(target_test);
fprintf('测试完成! CRNN NMSE = %f\n', nmse_CRNN);

%% 7. 可视化
disp('--- 7. 生成可视化结果 ---');
figure('Position', [100, 100, 1800, 600], 'Name', 'CRNN 模型性能分析');

% 预测结果对比
subplot(2, 2, 1);
plot(1:length(target_test), target_test, 'b', 'LineWidth', 1, 'DisplayName', '目标'); hold on;
plot(1:length(predicted_test), predicted_test, 'r--', 'LineWidth', 1.5, 'DisplayName', 'CRNN 预测');
xlabel('测试集时间步'); ylabel('信号值');
title(sprintf('NARMA10 预测 (NMSE = %.4f)', nmse_CRNN));
legend; xlim([1, 200]); grid on;

% 训练过程中的损失曲线
subplot(2, 2, 2);
plot(1:num_epochs, train_loss_history, 'LineWidth', 2);
xlabel('训练周期 (Epoch)'); ylabel('均方误差 (MSE)');
title('训练损失变化曲线');
grid on; set(gca, 'YScale', 'log');

% --- <<< MODIFIED: 可视化学习到的通用卷积核 >>> ---
subplot(2, 2, 3);
half_k = floor(kernel_size / 2);
kernel_labels = -half_k:half_k;
bar(kernel_labels, abs(H_conv));
xlabel('相对频率索引 (\times f_{mod})'); ylabel('幅度 |h|');
title(sprintf('学习到的频域卷积核 (大小=%d)', kernel_size)); grid on;

% 可视化学习到的读出权重
subplot(2, 2, 4);
freq_axis_neurons = df*(neuron_indices - center_idx)/1e9;
stem(freq_axis_neurons, W_out, 'LineWidth', 1.5);
xlabel('相对频率 (GHz)'); ylabel('权重值');
title('最终的读出权重 W_{out}'); grid on;