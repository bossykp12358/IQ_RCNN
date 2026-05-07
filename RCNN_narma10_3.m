% main_CRNN_final_v6.1.m
% 作者：微波光子学与人工智能专家
% 描述：V6.1版本是一个重要的稳定性和性能升级版。
%      1. 引入了强大的Adam优化器，解决梯度消失和训练停滞问题。
%      2. 彻底修正了测试阶段的维度不匹配BUG和逻辑错误。
%      3. 提供了更合理的超参数初始值。
%      4. 改进了可视化，增加了m_phi的学习曲线。

clear all; close all; clc;

%% 1. 配置参数 (V6.1: Adam优化版)
disp('--- 1. 配置参数 (CRNN V6.1) ---');

% --- CRNN 训练参数 ---
learning_rate_m_phi = 0; % Adam优化器通常需要更小的学习率
num_epochs = 50;
ridge_param = 1e-5;

% --- NEW: Adam 优化器参数 ---
beta1 = 0.9;
beta2 = 0.999;
epsilon = 1e-8;

% (可选) 增加多音调制的能力
m_phi_components = [1.0];
multi_tone_omegas = [2];

% ... (任务和物理参数与V6相同) ...
window_size = 1; N_virtual_neurons = 128; input_scaling = 0.5;
data_len = 2200; [u, y_target] = generate_narma10_data(data_len, 42);
f_mod = 10e9; omega_mod = 2*pi*f_mod;
beta2_loop_total = 1e-26;
loop_loss_dB = 1; leak_rate = loop_loss_dB; G0_dB = 0.7;

%% 2 & 3. 网格构建 和 数据预处理 (与之前完全相同)
disp('--- 2&3. 构建网格和预处理数据 ---');
N_points=2^12; f_mod_index_step=20; df=f_mod/f_mod_index_step;
T_window=1/df; dt=T_window/N_points;
t=(-N_points/2:N_points/2-1)'*dt; f=(-N_points/2:N_points/2-1)'*df;
omega=2*pi*f; center_idx=N_points/2+1;
neuron_indices=center_idx+f_mod_index_step*(-(N_virtual_neurons/2):(N_virtual_neurons/2-1));
neuron_indices=neuron_indices(neuron_indices>0&neuron_indices<=N_points); N_virtual_neurons=length(neuron_indices);
rng(123); input_mask_matrix=(rand(N_virtual_neurons,window_size)-0.5); rng(456); fixed_phase_mask=exp(1i*2*pi*rand(N_virtual_neurons,1));
num_total_samples=data_len-window_size; Input_Windows=zeros(window_size,num_total_samples); Target_Outputs=zeros(1,num_total_samples);
for k=1:num_total_samples, Input_Windows(:,k)=u(k:k+window_size-1); Target_Outputs(k)=y_target(k+window_size); end
washout_len=256; train_len=1000; test_len=num_total_samples-washout_len-train_len;
train_indices=washout_len+1:washout_len+train_len; test_indices=washout_len+train_len+1:num_total_samples;
target_train=Target_Outputs(train_indices); target_test=Target_Outputs(test_indices);


%% 4. 初始化可训练物理参数 和 Adam状态
disp('--- 4. 初始化参数和优化器状态 ---');
m_phi = m_phi_components;
% --- NEW: 初始化 Adam 状态变量 ---
m_adam = zeros(size(m_phi)); % 一阶动量
v_adam = zeros(size(m_phi)); % 二阶动量

train_loss_history = zeros(num_epochs, 1);
m_phi_history = zeros(num_epochs, length(m_phi));

%% 5. 主训练循环 (使用Adam优化器)
disp('--- 5. 开始混合模式训练 ---');
for epoch = 1:num_epochs
    % ... (5a, 5b, 5c, 5d 与 V6 相同, 省略) ...
    phase_term=0; for i=1:length(m_phi), phase_term=phase_term+m_phi(i)*cos(multi_tone_omegas(i)*omega_mod*t); end
    mod_phase_signal = exp(1i*phase_term); A=zeros(N_points,1);
    ReservoirStates_train=zeros(N_virtual_neurons,train_len); All_A_train=zeros(N_points,train_len,'like',1i); All_Aw_train=zeros(N_points,train_len,'like',1i);
    for k_idx = 1:train_len
        k=train_indices(k_idx); current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input=ifft(ifftshift(A_w_input)); A=A+A_input; A=A*G0_dB*leak_rate;
        A_w=fftshift(fft(A)); A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2); A=ifft(ifftshift(A_w));
        All_A_train(:,k_idx)=A; A=A.*mod_phase_signal; A_w_modulated=fftshift(fft(A));
        All_Aw_train(:,k_idx)=A_w_modulated; ReservoirStates_train(:,k_idx)=abs(A_w_modulated(neuron_indices)).^2;
    end
    W_out = target_train*ReservoirStates_train'/(ReservoirStates_train*ReservoirStates_train' + ridge_param*eye(N_virtual_neurons));
    Predicted_outputs_train = W_out * ReservoirStates_train; train_error = Predicted_outputs_train - target_train;
    train_loss = mean(train_error.^2); train_loss_history(epoch) = train_loss; m_phi_history(epoch,:) = m_phi;
    fprintf('Epoch %d/%d, m_phi: %s, 损失(MSE): %f\n', epoch, num_epochs, mat2str(m_phi,4), train_loss);
    if isnan(train_loss) || isinf(train_loss), disp('训练发散!'); break; end

    % --- 5e. 反向传播计算梯度 (与V6相同, 省略) ---
    grad_m_phi=zeros(size(m_phi)); delta_state=W_out'*(2*train_error);
    for k_idx=1:train_len
        A_pre_mod=All_A_train(:,k_idx); A_w_post_mod=All_Aw_train(:,k_idx);
        delta_w=zeros(N_points,1,'like',1i); delta_w(neuron_indices)=delta_state(:,k_idx).*(2*A_w_post_mod(neuron_indices));
        delta_t=ifft(ifftshift(delta_w))*N_points;
        grad_phase_term=real(conj(1i*A_pre_mod.*mod_phase_signal).*delta_t);
        for i=1:length(m_phi)
            dphase_dm=cos(multi_tone_omegas(i)*omega_mod*t); grad_m_phi(i)=grad_m_phi(i)+sum(grad_phase_term.*dphase_dm);
        end
    end
    grad_m_phi=grad_m_phi/train_len;

    % --- 5f. <<< CRITICAL CHANGE: 使用 Adam 更新物理参数 m_phi >>> ---
    % 1. 更新一阶动量 m (Momentum)
    m_adam = beta1 * m_adam + (1 - beta1) * grad_m_phi;
    % 2. 更新二阶动量 v (RMSprop)
    v_adam = beta2 * v_adam + (1 - beta2) * (grad_m_phi.^2);
    % 3. 偏差修正 (Bias Correction)
    m_hat = m_adam / (1 - beta1^epoch);
    v_hat = v_adam / (1 - beta2^epoch);
    % 4. 更新参数
    m_phi = m_phi - learning_rate_m_phi * m_hat ./ (sqrt(v_hat) + epsilon);
end

%% 6. <<< CRITICAL CHANGE: 完全重构的测试阶段 >>>
disp('--- 6. 使用最终训练好的参数进行测试 ---');
% --- 6a. 使用最终学习到的 m_phi, 构建最终的调制信号 ---
final_m_phi = m_phi;
phase_term_final = 0;
for i = 1:length(final_m_phi)
    phase_term_final = phase_term_final + final_m_phi(i) * cos(multi_tone_omegas(i) * omega_mod * t);
end
mod_phase_signal_final = exp(1i * phase_term_final);

% --- 6b. 重新对整个训练集跑一次前向传播，以计算最终的 W_out ---
disp('   计算最终的 W_out...');
A = zeros(N_points,1);
Final_ReservoirStates_train = zeros(N_virtual_neurons, train_len);
for k_idx = 1:train_len
    k = train_indices(k_idx);
    current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
    A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
    A_input=ifft(ifftshift(A_w_input)); A=A+A_input; A=A*G0_dB*leak_rate;
    A_w=fftshift(fft(A)); A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2); A=ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
    A_w_modulated = fftshift(fft(A));
    Final_ReservoirStates_train(:, k_idx) = abs(A_w_modulated(neuron_indices)).^2;
end
W_out_final = target_train*Final_ReservoirStates_train'/(Final_ReservoirStates_train*Final_ReservoirStates_train' + ridge_param*eye(N_virtual_neurons));

% --- 6c. 执行冲刷(Washout)和测试 ---
disp('   执行测试...');
predicted_test = zeros(1, test_len);
A = zeros(N_points,1); % 重置光场

% 冲刷阶段
for k=1:washout_len
    current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
    A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
    A_input=ifft(ifftshift(A_w_input)); A=A+A_input; A=A*G0_dB*leak_rate;
    A_w=fftshift(fft(A)); A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2); A=ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
end
% 正式测试
for k_idx = 1:test_len
    k = test_indices(k_idx);
    current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
    A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
    A_input=ifft(ifftshift(A_w_input)); A=A+A_input; A=A*G0_dB*leak_rate;
    A_w=fftshift(fft(A)); A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2); A=ifft(ifftshift(A_w));
    A = A .* mod_phase_signal_final;
    A_w_modulated = fftshift(fft(A));
    current_states = abs(A_w_modulated(neuron_indices)).^2;
    predicted_test(k_idx) = W_out_final * current_states;
end

nmse_CRNN = mean((predicted_test - target_test).^2) / var(target_test);
fprintf('测试完成! 最终 m_phi = %s, CRNN NMSE = %f\n', mat2str(final_m_phi,4), nmse_CRNN);


%% 7. 可视化 (增加 m_phi 学习曲线)
disp('--- 7. 生成可视化结果 ---');
figure('Position', [100, 100, 1800, 900], 'Name', 'CRNN V6.1 模型性能分析');
% ... (图1: 预测结果对比, 与之前相同) ...
subplot(2, 3, 1);
plot(1:length(target_test), target_test, 'b', 'LineWidth', 1, 'DisplayName','目标'); hold on;
plot(1:length(predicted_test), predicted_test, 'r--', 'LineWidth',1.5, 'DisplayName','CRNN 预测');
xlabel('测试集时间步'); ylabel('信号值'); title(sprintf('NARMA10 预测\n(NMSE = %.4f)', nmse_CRNN));
legend; xlim([1, 200]); grid on;

% --- 损失曲线 ---
subplot(2, 3, 2);
plot(1:epoch, train_loss_history(1:epoch), 'LineWidth', 2);
xlabel('训练周期 (Epoch)'); ylabel('均方误差 (MSE)');
title('训练损失变化曲线'); grid on; set(gca,'YScale','log');

% --- NEW: m_phi 学习曲线 ---
subplot(2, 3, 3);
plot(1:epoch, m_phi_history(1:epoch, :), '-o', 'LineWidth', 2);
xlabel('训练周期 (Epoch)'); ylabel('调制深度 m_{phi}');
title('可训练物理参数演化'); grid on;
legend_labels = arrayfun(@(x) sprintf('m_{%d}',x), multi_tone_omegas, 'UniformOutput', false);
legend(legend_labels);

% --- <<< FIXED: 可视化最终的“等效”卷积核 >>> ---
subplot(2, 3, 4);
% 从最终的调制信号中得到其等效的频域滤波器
H_filter_final = fftshift(fft(mod_phase_signal_final)) / N_points;
% 只显示中心部分
center_range = center_idx + (-5*f_mod_index_step:5*f_mod_index_step);
freq_axis_plot = f(center_range)/1e9;
bar(freq_axis_plot, abs(H_filter_final(center_range)));
xlabel('相对频率 (GHz)'); ylabel('幅度 |h|');
title('最终调制信号的频谱 (等效卷积核)'); grid on; xlim([-5.5*f_mod/1e9, 5.5*f_mod/1e9]);

% ... (图5: 读出权重, 图6: 最终状态 (可选), 与之前类似) ...
subplot(2, 3, 5);
stem(df*(neuron_indices - center_idx)/1e9, W_out_final, 'LineWidth', 1.5);
xlabel('相对频率 (GHz)'); ylabel('权重值'); title('最终的读出权重 W_{out}'); grid on;