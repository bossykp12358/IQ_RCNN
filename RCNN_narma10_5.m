% main_CRNN_trainer.m
% 描述：此脚本以原始RC代码为基础，通过调用一个独立的训练函数，
%      将固定的物理参数m_phi变为可训练的，实现了从RC到CRNN的平滑过渡。
%      保留了原始代码的完整结构和可视化，并加入了Adam优化器和训练模块。

clear all; close all; clc;
simulation_mode = 'non_ideal_effects';

%% 1. 配置参数 (分为固定参数和可训练参数)
disp('--- 1. 配置参数 ---');

% --- [A] 原始RC和物理系统固定参数 (与您的v2代码完全相同) ---
params.window_size = 1;
params.N_virtual_neurons = 128;
params.input_scaling = 0.5;
params.ridge_param = 1e-6; % 注意：训练时和最终测试时使用相同的ridge_param

params.f_mod = 10e9;
params.omega_mod = 2 * pi * params.f_mod;
params.beta2_loop_total = 1e-26;
params.loop_loss_dB = 1; 
params.leak_rate = params.loop_loss_dB; 
%params.G0_dB = 0.85;

initial_G0_dB = 0.7; % <<< G0_dB 的初始值
params.beta2_dft_per_km = 210e-24;
params.L_dft = 1;
params.D_dft = params.beta2_dft_per_km * params.L_dft;

% --- [B] 新增：训练模块参数 ---
num_epochs = 50;
learning_rate_m_phi = 0e2; % Adam优化器更鲁棒，可以尝试稍大的学习率
learning_rate_W = 1e-1;
learning_rate_G0_dB = 1e-2; % G0_dB 的学习率必须非常小

% Adam 优化器参数
beta1 = 0.9;
beta2 = 0.999;
epsilon = 1e-8;

% --- [C] 可训练的物理参数 (初始值) ---
% 您可以修改这里来探索不同的多音调制方案
initial_m_phi = [2];          % 原始RC的m_phi=2.0
params.multi_tone_omegas = [1]; % 对应的调制频率倍数

%% 2. 构建仿真网格和输入编码机制 (与您的v2代码完全相同)
disp('--- 2. 构建网格和输入编码 ---');
params.N_points = 2^12; 
params.f_mod_index_step = 20; 
params.df = params.f_mod / params.f_mod_index_step;
params.T_window = 1 / params.df;
params.dt = params.T_window / params.N_points;
params.t = (-params.N_points/2 : params.N_points/2 - 1)' * params.dt;
params.f = (-params.N_points/2 : params.N_points/2 - 1)' * params.df;
params.omega = 2 * pi * params.f;

params.center_idx = params.N_points/2 + 1;
params.neuron_indices = params.center_idx + params.f_mod_index_step * (-(params.N_virtual_neurons/2) : (params.N_virtual_neurons/2 - 1));
params.neuron_indices = params.neuron_indices(params.neuron_indices > 0 & params.neuron_indices <= params.N_points);
params.N_virtual_neurons = length(params.neuron_indices); % 更新以确保准确

rng(123); params.input_mask_matrix = (rand(params.N_virtual_neurons, params.window_size)-0.5);
rng(456); params.fixed_phase_mask = exp(1i*2*pi*rand(params.N_virtual_neurons, 1));

%% 3. 数据加载与预处理 (与您的v2代码完全相同)
disp('--- 3. 创建窗口化的数据集 ---');
data_len = 2200;
[u, y_target] = generate_narma10_data(data_len, 42);
num_total_samples = data_len - params.window_size;
params.Input_Windows = zeros(params.window_size, num_total_samples);
params.Target_Outputs = zeros(1, num_total_samples);
for k=1:num_total_samples, params.Input_Windows(:,k)=u(k:k+params.window_size-1); params.Target_Outputs(k)=y_target(k+params.window_size); end

washout_len = 256; train_len = 1000; test_len = num_total_samples - washout_len - train_len;
params.washout_len = washout_len; 
params.train_indices = washout_len+1:washout_len+train_len;
params.test_indices = washout_len+train_len+1:num_total_samples;
params.target_train = params.Target_Outputs(params.train_indices);
params.target_test = params.Target_Outputs(params.test_indices);
params.train_len = train_len; % 将 train_len 也存入 params

%% 4. <<< 新增: 主训练循环 >>>
disp('--- 4. 开始主训练循环 ---');
m_phi = initial_m_phi; % 初始化可训练参数
G0_dB = initial_G0_dB; % 初始化可训练参数
m_adam = zeros(size(m_phi)); % 初始化 Adam 状态
v_adam = zeros(size(m_phi));
W_out = (rand(1, params.N_virtual_neurons) - 0.5) * 0.1; % 随机初始化W_out
m_adam_W = zeros(size(W_out)); % 初始化 Adam 状态
v_adam_W = zeros(size(W_out));
m_adam_G = 0; v_adam_G = 0;
train_loss_history = zeros(num_epochs, 1);
m_phi_history = zeros(num_epochs, length(m_phi));
G0_dB_history = zeros(num_epochs, 1);

for epoch = 1:num_epochs
    % 调用核心函数，执行一次完整的训练周期
    [loss, grad_m_phi,grad_W,grad_G] = trainable_reservoir_pass_v6_0(m_phi,W_out,G0_dB,params);
    
    % --- 记录历史数据 ---
    train_loss_history(epoch) = loss;
    m_phi_history(epoch, :) = m_phi;
    fprintf('Epoch %d/%d, m_phi: %s, 损失(MSE): %f\n', epoch, num_epochs, mat2str(m_phi,4), loss);
    if isnan(loss) || isinf(loss), disp('训练发散!'); break; end

    % --- 使用 Adam 更新物理参数 m_phi ---
    m_adam = beta1 * m_adam + (1 - beta1) * grad_m_phi;
    v_adam = beta2 * v_adam + (1 - beta2) * (grad_m_phi.^2);
    m_hat = m_adam / (1 - beta1^epoch);
    v_hat = v_adam / (1 - beta2^epoch);
    m_phi = m_phi - learning_rate_m_phi * m_hat ./ (sqrt(v_hat) + epsilon);
    
    % --- 使用 Adam 更新物理参数 W_OUT ---
    m_adam_W = beta1 * m_adam_W + (1 - beta1) * grad_W;
    v_adam_W = beta2 * v_adam_W + (1 - beta2) * (grad_W.^2);
    m_hat_W = m_adam_W / (1 - beta1^epoch);
    v_hat_W = v_adam_W / (1 - beta2^epoch);
    W_out = W_out - learning_rate_W * m_hat_W ./ (sqrt(v_hat_W) + epsilon);
    
    % <<< NEW: 更新 G0_dB >>>
    m_adam_G = beta1*m_adam_G + (1-beta1)*grad_G; v_adam_G = beta2*v_adam_G + (1-beta2)*(grad_G.^2);
    m_hat = m_adam_G/(1-beta1^epoch); v_hat = v_adam_G/(1-beta2^epoch);
    G0_dB = G0_dB - learning_rate_G0_dB * m_hat / (sqrt(v_hat) + epsilon);
end

final_m_phi = m_phi; % 存储最终训练好的参数
final_W_out = W_out;  % <<< 保存最终训练好的W_out
final_G0_dB = G0_dB;  % <<< 保存最终训练好的G0_dB

%% 5. <<< 最终测试与评估  >>>
disp('--- 5. 使用最终训练好的参数进行测试 ---');

% --- [A] 构建最终的调制信号 ---
phase_term_final = 0;
for i = 1:length(final_m_phi), phase_term_final = phase_term_final + final_m_phi(i) * cos(params.multi_tone_omegas(i) * params.omega_mod * params.t); end
mod_phase_signal_final = exp(-1i * phase_term_final); % <<< BUG 2 FIX in test

% --- [B] 执行独立的测试前向传播 ---
predicted_test_Ideal = zeros(1, test_len);
A = zeros(params.N_points, 1);

% [B.1] 冲刷阶段 (使用训练集数据)
disp('   执行冲刷...');
for k = 1:washout_len
    current_window = params.Input_Windows(:,k);
    input_freq_amplitudes = params.input_scaling * (params.input_mask_matrix*current_window);
    A_w_input=zeros(params.N_points,1);A_w_input(params.neuron_indices)=input_freq_amplitudes.*params.fixed_phase_mask;
    A_input = ifft(ifftshift(A_w_input)); A=A+A_input;
    A = A * final_G0_dB * params.leak_rate;
    A_w=fftshift(fft(A));A_w=A_w.*exp(1i*params.beta2_loop_total/2*params.omega.^2);A=ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
end

% [B.2] 正式测试 (使用测试集数据)
disp('   执行测试...');
for k_idx = 1:test_len
    k = params.test_indices(k_idx);
    current_window = params.Input_Windows(:,k);
    input_freq_amplitudes = params.input_scaling * (params.input_mask_matrix*current_window);
    A_w_input=zeros(params.N_points,1);A_w_input(params.neuron_indices)=input_freq_amplitudes.*params.fixed_phase_mask;
    A_input = ifft(ifftshift(A_w_input)); A=A+A_input;
    A = A * final_G0_dB * params.leak_rate;
    A_w=fftshift(fft(A));A_w=A_w.*exp(1i*params.beta2_loop_total/2*params.omega.^2);A=ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
    
    A_w_final = fftshift(fft(A));
    current_states = abs(A_w_final(params.neuron_indices)).^2;
    predicted_test_Ideal(k_idx) = final_W_out * current_states;
end

% --- [C] 计算最终性能 ---
nmse_Ideal = mean((predicted_test_Ideal - params.target_test).^2) / var(params.target_test);
fprintf('  预测完成! 最终 G0_dB=%.4f, m_phi = %s, 测试集 NMSE = %f\n', final_G0_dB, mat2str(final_m_phi,4), nmse_Ideal);


disp('--- 5. 使用最终训练好的参数进行测试 ---');

% --- [A] 重新生成最终的、完整的状态矩阵 ---
disp('   使用最终参数重新生成状态矩阵...');
% (这一步与您的v2代码的第4节几乎完全一样，只是mod_phase是基于final_m_phi)
phase_term_final=0; for i=1:length(final_m_phi), phase_term_final=phase_term_final+final_m_phi(i)*cos(params.multi_tone_omegas(i)*params.omega_mod*params.t); end
mod_phase_signal_final = exp(-1i * phase_term_final);

A = zeros(params.N_points,1);
ReservoirStates_Ideal = zeros(params.N_virtual_neurons, num_total_samples);
% ... (此处可以添加DFT状态的计算，如果需要的话) ...

for k = 1:num_total_samples
    current_window = params.Input_Windows(:, k);
    input_freq_amplitudes = params.input_scaling * (params.input_mask_matrix*current_window);
    A_w_input = zeros(params.N_points, 1);
    A_w_input(params.neuron_indices) = input_freq_amplitudes .* params.fixed_phase_mask;
    A_input = ifft(ifftshift(A_w_input));
    A = A + A_input;
    A = A * G0_dB * params.leak_rate;
    A_w = fftshift(fft(A));
    A_w = A_w .* exp(1i * params.beta2_loop_total/2*params.omega.^2);
    A = ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
    A_w_final = abs(fftshift(fft((A)))).^2;
    ReservoirStates_Ideal(:, k) = (A_w_final(params.neuron_indices));
end

% --- [B] 训练与测试 (与您的v2代码的第5节完全一样) ---
disp('   计算最终性能...');
States_train_Ideal = ReservoirStates_Ideal(:, params.train_indices);
States_test_Ideal = ReservoirStates_Ideal(:, params.test_indices);
%归一化步骤
max_vals_ideal = max(States_train_Ideal, [], 2);
max_vals_ideal(max_vals_ideal == 0) = 1;
States_train_Ideal_norm = States_train_Ideal ./ max_vals_ideal;
States_test_Ideal_norm = States_test_Ideal ./ max_vals_ideal;

W_out_Ideal = params.target_train * States_train_Ideal_norm' / (States_train_Ideal_norm*States_train_Ideal_norm' + params.ridge_param*eye(params.N_virtual_neurons));
predicted_test_Ideal = W_out_Ideal * States_test_Ideal_norm;
nmse_Ideal = mean((predicted_test_Ideal - params.target_test).^2) / var(params.target_test);
fprintf('  预测完成! 最终 m_phi = %s, 测试集 NMSE = %f\n', mat2str(final_m_phi,4), nmse_Ideal);

%% 6. 可视化 (与您的v2代码的第6节结合，并增加训练曲线)
disp('--- 6. 生成可视化结果 ---');
figure('Position', [50, 50, 1800, 900], 'Name', '可训练RC模型性能分析');

% 图1: 预测结果对比 
subplot(2, 3, 1);
plot(1:length(params.target_test), params.target_test, 'b', 'LineWidth', 1, 'DisplayName', '目标'); hold on;
plot(1:length(predicted_test_Ideal), predicted_test_Ideal, 'r--', 'LineWidth', 1.5, 'DisplayName', '预测');
xlabel('测试集时间步'); ylabel('信号值'); title(sprintf('NARMA10 预测\n(最终 NMSE = %.4f)', nmse_Ideal));
legend; xlim([1, 200]); grid on;

% 图2: 读出权重 
subplot(2, 3, 4);
freq_axis_neurons = params.df*(params.neuron_indices - params.center_idx)/1e9;
stem(freq_axis_neurons, W_out, 'LineWidth', 1.5);
xlabel('相对频率 (GHz)'); ylabel('权重值'); title('最终读出权重 W_{out}'); grid on;

% 图3: 训练损失曲线
subplot(2, 3, 2);
plot(1:epoch, train_loss_history(1:epoch), 'LineWidth', 2);
xlabel('训练周期 (Epoch)'); ylabel('均方误差 (MSE)');
title('训练损失变化曲线'); grid on; set(gca,'YScale','log');

% 图4: m_phi 学习曲线
subplot(2, 3, 3);
plot(1:epoch, m_phi_history(1:epoch, :), '-o', 'LineWidth', 2);
xlabel('训练周期 (Epoch)'); ylabel('调制深度 m_{phi}');
title('可训练物理参数演化'); grid on;
legend_labels = arrayfun(@(x) sprintf('m_{%d}',x), params.multi_tone_omegas, 'UniformOutput', false);
legend(legend_labels);

%画出DFT的波形
A_final_in_loop = A; % 存储环路内最终脉冲
% b. 变换到频域
A_final_freq = fftshift(fft(A_final_in_loop));
% c. 施加色散
A_dft_freq = A_final_freq .* dft_dispersion_operator;
% d. 变换回时域得到示波器信号
A_dft_time = ifft(ifftshift(A_dft_freq));
plot_results(input_freq_amplitudes_total,ReservoirStates_Ideal, f,t, num_total_samples, simulation_mode, A_final_in_loop, A_final_freq,A_dft_time,tau, omega_mod, m_phi);


%% 6. 可视化plus
disp('--- 6. 生成可视化结果 ---');

% --- a. <<<< 新增: 为DFT采样诊断准备数据 >>>> ---
% 重新计算最后一圈的DFT过程，以便绘图
% 1. 获取最后一圈的光场 A_final
A_final = A; 
% 2. 模拟DFT过程
A_final_freq = fftshift(fft(A_final));
A_dft_freq = A_final_freq .* dft_dispersion_operator;
A_dft_time = ifft(ifftshift(A_dft_freq));
P_dft_time_final = abs(A_dft_time).^2;
% 3. 获取最后一圈的DFT采样状态 (归一化前)
sampled_states_final_raw = interp1(t, P_dft_time_final, time_stamps_physical, 'linear', 0);
% 4. 对最后一帧的波形和采样点进行归一化，以便绘图
P_dft_time_final_norm = P_dft_time_final / max(P_dft_time_final);
sampled_states_final_norm = sampled_states_final_raw / max(P_dft_time_final);


% --- b. 创建新的可视化Figure ---
figure('Position', [50, 50, 1800, 900], 'Name', '最终版性能与诊断分析');

% --- 图1: 理想方案预测结果 ---
subplot(2, 2, 1);
plot(1:length(target_test), target_test, 'b', 'LineWidth', 1, 'DisplayName', '目标'); hold on;
plot(1:length(predicted_test_Ideal), predicted_test_Ideal, 'r--', 'LineWidth',1.5, 'DisplayName', '预测 (理想)');
xlabel('测试集时间步'); ylabel('信号值');
title(sprintf('频域采样\nNMSE = %.4f', nmse_Ideal));
legend; xlim([1, 200]); grid on;

% --- 图2: DFT方案预测结果 ---
subplot(2, 2, 2);
plot(1:length(target_test), target_test, 'b', 'LineWidth', 1, 'DisplayName', '目标'); hold on;
plot(1:length(predicted_test_DFT), predicted_test_DFT, 'g--', 'LineWidth',1.5, 'DisplayName', '预测 (DFT)');
xlabel('测试集时间步'); ylabel('信号值');
title(sprintf('DFT + 时域采样\nNMSE = %.4f', nmse_DFT));
legend; xlim([1, 200]); grid on;

% --- 图3: <<<< 全新的DFT采样诊断图 >>>> ---
subplot(2, 1, 2); % 将这个诊断图放在下面，占满整个宽度
% 绘制完整的DFT时域波形
plot(t/1e-12, P_dft_time_final_norm, '-', 'LineWidth', 1, 'DisplayName', 'DFT时域波形 (示波器信号)');
hold on;
% 在波形上用红色圆圈标记出我们进行插值采样的点
stem(time_stamps_physical/1e-12, sampled_states_final_norm, 'r', ...
     'Marker', 'o', 'MarkerFaceColor', 'red', 'LineWidth', 1.5, ...
     'DisplayName', '采样点 (虚拟神经元状态)');
 
xlabel('时间 (ps)');
ylabel('归一化强度');
title(sprintf('DFT采样过程可视化 (最后一圈, L_{dft} = %d km)', L_dft));
legend('Location', 'northeast');
grid on;
% 自动调整x轴范围以聚焦于有信号的区域
signal_indices = find(P_dft_time_final_norm > 0.01*max(P_dft_time_final_norm));
if ~isempty(signal_indices)
    xlim([t(min(signal_indices)), t(max(signal_indices))]/1e-12);
end