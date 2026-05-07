% main_CRNN_final_v1.m
% 作者：微波光子学与人工智能专家
% 描述：此版本将原始的储备池计算模型修改为一个卷积循环神经网络（CRNN）模型。
% 核心改动：将固定的物理相位调制过程，替换为频域上一个可训练的卷积核 H_conv。
% 训练方式从一次性岭回归，改为使用梯度下降进行端到端的迭代训练。

clear all; close all; clc;

%% 1. 配置参数 (CRNN版本新增和修改的参数)
disp('--- 1. 配置参数 (CRNN 版本) ---');

% --- CRNN 训练参数 ---
learning_rate_H = 5e-1; % <<< NEW: 卷积核的学习率
learning_rate_W = 1e0; % <<< NEW: 读出权重的学习率
num_epochs = 50;        % <<< NEW: 训练周期数
kernel_size = 5;        % <<< NEW: 卷积核大小 (例如3代表最近邻耦合)
                        % [h_-1, h_0, h_+1]
ridge_param = 1e-6;     % 正则化参数，防止梯度爆炸

% --- <<< MODIFIED: 扩展卷积核 >>> ---
kernel_size = 9; % <<< NEW: 设置为5，代表学习 h_{-2}, h_{-1}, h_0, h_{+1}, h_{+2}
                 % kernel_size 必须是一个奇数

% --- RC 配置 (基本不变) ---
window_size = 1;
N_virtual_neurons = 128;
input_scaling = 0.5;

% --- 任务数据 ---
data_len = 2200;
[u, y_target] = generate_narma10_data(data_len, 42);

% --- 物理参数 (部分参数现在是模型的初始状态) ---
f_mod = 10e9;
beta2_loop_total = 1e-26;
loop_loss_dB = 1; leak_rate = loop_loss_dB; G0_dB = 0.6;

%% 2. 构建仿真网格和输入编码机制 (与原版相同)
disp('--- 2. 构建网格和输入编码 ---');
N_points = 2^12;
f_mod_index_step = 20;
df = f_mod / f_mod_index_step;
T_window = 1 / df;
dt = T_window / N_points;
t = (-N_points/2 : N_points/2 - 1)' * dt;
f = (-N_points/2 : N_points/2 - 1)' * df;
omega = 2 * pi * f;

center_idx = N_points/2 + 1;
neuron_indices = center_idx + f_mod_index_step * (-(N_virtual_neurons/2) : (N_virtual_neurons/2 - 1));
neuron_indices = neuron_indices(neuron_indices > 0 & neuron_indices <= N_points);
N_virtual_neurons = length(neuron_indices);

rng(123); input_mask_matrix = (rand(N_virtual_neurons, window_size)-0.5);
rng(456); fixed_phase_mask = exp(1i*2*pi*rand(N_virtual_neurons, 1));

%% 3. 数据预处理 (与原版相同)
disp('--- 3. 创建窗口化的数据集 ---');
num_total_samples = data_len - window_size;
Input_Windows = zeros(window_size, num_total_samples);
Target_Outputs = zeros(1, num_total_samples);
for k = 1:num_total_samples
    Input_Windows(:, k) = u(k : k + window_size - 1);
    Target_Outputs(k) = y_target(k + window_size);
end

washout_len = 256;
train_len = 1000;
test_len = num_total_samples - washout_len - train_len;
train_indices = washout_len + 1 : washout_len + train_len;
test_indices = washout_len + train_len + 1 : num_total_samples;

target_train = Target_Outputs(train_indices);
target_test = Target_Outputs(test_indices);

%% 4. <<< MODIFIED: 初始化可训练权重 (适应通用 kernel_size) >>>
disp('--- 4. 初始化可训练权重 ---');
rng('shuffle');
% 初始化一个长度为 kernel_size 的随机复数向量
H_conv = (randn(kernel_size, 1) + 1i * randn(kernel_size, 1)) * 0.1;
% 将中心权重 (h_0) 设置为1，以保证初始稳定性
center_kernel_idx = ceil(kernel_size / 2);
H_conv(center_kernel_idx) = 1;
% 初始化读出层权重
W_out = (rand(1, N_virtual_neurons) - 0.5) * 0.1;

train_loss_history = zeros(num_epochs, 1);

%% 5. <<< MODIFIED: 主训练循环 (修复梯度计算) >>>
disp('--- 5. 开始CRNN训练 ---');
for epoch = 1:num_epochs
    % --- 5a. 前向传播 (与V1版本相同) ---
    A = zeros(size(t,1),1);
    ReservoirStates_train = zeros(N_virtual_neurons, train_len);
    Predicted_outputs_train = zeros(1, train_len);
    All_Aw_train = zeros(N_points, train_len, 'like', 1i); % <<< 存储中间变量 A_w

    for k_idx = 1:train_len
        k = train_indices(k_idx);
        % ... 输入编码和叠加 ...
        current_window = Input_Windows(:, k);
        input_freq_amplitudes = input_scaling * (input_mask_matrix * current_window);
        A_w_input = zeros(N_points, 1); A_w_input(neuron_indices) = input_freq_amplitudes .* fixed_phase_mask;
        A_input = ifft(ifftshift(A_w_input));
        A = A + A_input;
        % ... 物理演化 ...
        A = A * G0_dB * leak_rate;
        A_w = fftshift(fft(A));
        gvd_phase = exp(1i * beta2_loop_total / 2 * omega.^2);
        A_w = A_w .* gvd_phase;
        All_Aw_train(:, k_idx) = A_w; % 存储卷积前的状态
        % ... 应用可训练卷积 ...
        A_w_convolved = conv(A_w, H_conv, 'same');
        A = ifft(ifftshift(A_w_convolved));
        % ... 记录状态和预测 ...
        current_states = abs(A_w_convolved(neuron_indices)).^2;
        ReservoirStates_train(:, k_idx) = current_states;
        Predicted_outputs_train(k_idx) = W_out * current_states;
    end
    
    % --- 5b. 计算损失和误差 ---
    train_error = Predicted_outputs_train - target_train;
    train_loss = mean(train_error.^2);
    train_loss_history(epoch) = train_loss;
    fprintf('Epoch %d/%d, 训练损失 (MSE): %f\n', epoch, num_epochs, train_loss);

    % --- 5c. 反向传播 & 梯度更新 (截断BPTT) ---
    % (1) 更新读出层 W_out 的梯度 (与V1相同)
    grad_W = 2 * (train_error * ReservoirStates_train') / train_len;
    
    % (2) 更新卷积核 H_conv 的梯度
    grad_H = zeros(size(H_conv), 'like', 1i);
    delta_state = W_out' * (2 * train_error); % (N_v x 1) * (1 x train_len) -> (N_v x train_len)
    
    for k_idx = 1:train_len
        A_w = All_Aw_train(:, k_idx); % 取出之前存储的、卷积前的状态
        
        A_w_convolved = conv(A_w, H_conv, 'same'); % 重新计算卷积后的状态
        
        delta_conv_output = delta_state(:, k_idx) .* (2 * A_w_convolved(neuron_indices));
        delta_conv_output_full = zeros(N_points, 1, 'like', 1i);
        delta_conv_output_full(neuron_indices) = delta_conv_output;

        % --- <<< FIXED: 修正梯度计算的核心部分 >>> ---
        % (I) 使用 'same' 模式计算完整梯度场
        grad_H_k_full = conv(conj(A_w), rot90(delta_conv_output_full, 2), 'same');
        
        % (II) 从完整梯度场中提取中心部分 (大小与 kernel_size 相同)
        half_k = floor(kernel_size / 2);
        center_grad_idx = ceil(length(grad_H_k_full) / 2); % 找到中心点的索引
        % 确保中心点索引正确，对于fftshift后的频域，中心是N/2+1，但conv后中心是ceil(N/2)
        
        grad_H_k_slice = grad_H_k_full(center_grad_idx - half_k : center_grad_idx + half_k);
        
        % (III) 累加梯度
        grad_H = grad_H + grad_H_k_slice;
    end
    
    grad_H = grad_H / train_len;

    % (3) 应用梯度更新权重
    W_out = W_out - learning_rate_W * (grad_W + ridge_param * W_out);
    H_conv = H_conv - learning_rate_H * (grad_H + ridge_param * H_conv);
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