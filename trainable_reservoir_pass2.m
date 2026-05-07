% =========================================================================
%               修正后的 trainable_reservoir_pass 函数
% =========================================================================
function [loss, grad_m_phi, grad_W, grad_G] = trainable_reservoir_pass2(m_phi_components, W_out, G0_dB, params)
    % 功能: 执行一次完整的前向+反向传播周期 (已修正)
    
    % --- 解包参数  ---
    N_points = params.N_points;
    t = params.t;
    omega_mod = params.omega_mod;
    multi_tone_omegas = params.multi_tone_omegas;
    washout_len = params.washout_len;
    train_len = params.train_len;
    train_indices = params.train_indices;
    Input_Windows = params.Input_Windows;
    input_scaling = params.input_scaling;
    input_mask_matrix = params.input_mask_matrix;
    fixed_phase_mask = params.fixed_phase_mask;
    neuron_indices = params.neuron_indices;
    leak_rate = params.leak_rate;
    beta2_loop_total = params.beta2_loop_total;
    omega = params.omega;
    N_virtual_neurons = params.N_virtual_neurons;
    target_train = params.target_train;
    ridge_param = params.ridge_param;

    % --- 1. 构建时域调制信号 (保持恒定，不随k变化) ---
    phase_term = 0;
    for i = 1:length(m_phi_components)
        phase_term = phase_term + m_phi_components(i) * cos(multi_tone_omegas(i) * omega_mod * t);
    end
    mod_phase_signal = exp(-1i * phase_term);

    % --- 2. 前向传播 ---
    % [A] 冲刷阶段 (Washout)
    A = zeros(N_points, 1);
    for k = 1:washout_len
        current_window = Input_Windows(:,k);
        input_freq_amplitudes = input_scaling * (input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1); A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input = ifft(ifftshift(A_w_input));
        
        A = A + A_input;                                % 1. 输入叠加
        A = A * G0_dB * leak_rate;                      % 2. 增益与损耗
        A_w = fftshift(fft(A));
        A_w = A_w .* exp(1i * beta2_loop_total / 2 * omega.^2); % 3. 色散
        A = ifft(ifftshift(A_w));
        A = A .* mod_phase_signal;                      % 4. 相位调制
    end
    
    % [B] 训练阶段 (存储中间状态用于BPTT)
    ReservoirStates_train = zeros(N_virtual_neurons, train_len);
    All_A_before_gain_plus_input = zeros(N_points, train_len, 'like', 1i); % 存储增益前的状态 (A_prev + A_input)
    All_A_pre_mod = zeros(N_points, train_len, 'like', 1i);          % 存储调制前的状态 (关键!)
    All_A_post_mod = zeros(N_points, train_len, 'like', 1i);         % 存储调制后的状态
    
    for k_idx = 1:train_len
        k = train_indices(k_idx);
        
        % 正向传播一步
        current_window = Input_Windows(:,k);
        input_freq_amplitudes = input_scaling * (input_mask_matrix*current_window);
        A_w_input = zeros(N_points,1);
        A_w_input(neuron_indices) = input_freq_amplitudes .* fixed_phase_mask;
        A_input = ifft(ifftshift(A_w_input));
        
        A = A + A_input;
        All_A_before_gain_plus_input(:, k_idx) = A; % <<< 存储: 增益和色散前
        
        A = A * G0_dB * leak_rate;
        A_w = fftshift(fft(A));
        A_w = A_w .* exp(1i * beta2_loop_total / 2 * omega.^2);
        A_pre_mod = ifft(ifftshift(A_w));
        All_A_pre_mod(:, k_idx) = A_pre_mod; % <<< 存储: 调制前 (正确状态)
        
        A = A_pre_mod .* mod_phase_signal;
        All_A_post_mod(:, k_idx) = A; % <<< 存储: 调制后

        A_w_modulated = fftshift(fft(A));
        ReservoirStates_train(:, k_idx) = abs(A_w_modulated(neuron_indices)).^2;
    end

    % --- 3. 计算损失 ---
    Predicted_outputs_train = W_out * ReservoirStates_train;
    train_error = Predicted_outputs_train - target_train;
    loss = mean(train_error.^2);
    
    % --- 4. 反向传播 (BPTT) ---
    
    % (1) 计算 dLoss/dW_out
    grad_W = (2 * train_error * ReservoirStates_train') / train_len; % 岭回归的梯度项可以加在优化器层面
    
    % (2) 初始化梯度
    grad_m_phi = zeros(size(m_phi_components));
    grad_G = 0;
    
    % (3) 计算 dLoss/dReservoirStates
    delta_state = W_out' * (2 * train_error / train_len); % 将 /train_len 移到这里，与loss定义一致
    
    % (4) 时间反向循环
    dAdA_from_future = zeros(N_points, 1, 'like', 1i); % 存储从下一个时间步(k+1)传回的梯度 dLoss/dA_k
    
    for k_idx = train_len:-1:1
        % 获取当前时间步存储的状态
        A_pre_mod     = All_A_pre_mod(:, k_idx);
        A_post_mod    = All_A_post_mod(:, k_idx);
        A_before_gain = All_A_before_gain_plus_input(:, k_idx);
        
        % a. 从神经元状态层反向传播到调制后的频域场 A_w_post_mod
        A_w_post_mod = fftshift(fft(A_post_mod));
        delta_w = zeros(N_points, 1, 'like', 1i);
        delta_w(neuron_indices) = delta_state(:, k_idx) .* (2 * A_w_post_mod(neuron_indices));
        
        % b. 反傅里叶变换，得到时域梯度 dLoss/dA_post_mod
        dLoss_dA_post_mod_from_output = ifft(ifftshift(delta_w)) * N_points;
        
        % c. 加上从未来(k+1)传回的梯度
        dLoss_dA_post_mod_total = dLoss_dA_post_mod_from_output + dAdA_from_future;
        
        % d. <<<<<<< 核心修正点 >>>>>>>>>
        % 传播通过相位调制器，计算对 m_phi 的梯度
        % 我们需要使用调制器前的正确光场 A_pre_mod
        % dLoss/dm = Re[ conj(dLoss/dA_post_mod) * dA_post_mod/dm ]
        % dA_post_mod/dm_i = A_pre_mod * d(exp(-i*phase))/dm_i = A_pre_mod * exp(-i*phase) * (-i*cos_i) = A_post_mod * (-i*cos_i)
        grad_term_complex = conj(dLoss_dA_post_mod_total) .* A_post_mod;
        for i = 1:length(m_phi_components)
            dphase_dm = cos(multi_tone_omegas(i) * omega_mod * t);
            % 使用更稳健的计算方法: Im(z) = (z - conj(z))/(2i)
            % grad = Re(conj(dL/dz)*z*(-i)*dphase/dm) => grad = Im(conj(dL/dz)*z)*dphase/dm
            grad_m_phi(i) = grad_m_phi(i) + sum(imag(grad_term_complex) .* dphase_dm);
        end
        
        % e. 将梯度传播回调制器之前
        dLoss_dA_pre_mod = dLoss_dA_post_mod_total .* conj(mod_phase_signal);
        
        % f. 传播通过色散
        dLoss_dAw_pre_mod = fftshift(fft(dLoss_dA_pre_mod));
        dLoss_dAw_pre_mod = dLoss_dAw_pre_mod .* exp(-1i * beta2_loop_total / 2 * omega.^2); % 反向是共轭
        dLoss_dA_after_gain = ifft(ifftshift(dLoss_dAw_pre_mod));
        
        % g. 传播通过增益，计算对 G0_dB 的梯度
        % dLoss/dG = Re[ conj(dLoss/dA_after_gain) * dA_after_gain/dG ]
        % dA_after_gain/dG = A_before_gain * leak_rate
        grad_G = grad_G + real(sum(conj(dLoss_dA_after_gain) .* (A_before_gain * leak_rate)));
        
        % h. 传播回增益之前，为下一个循环(k-1)准备 dAdA_from_future
        dAdA_from_future = dLoss_dA_after_gain * G0_dB * leak_rate;
    end
    
    % (5) 对整个序列的梯度求平均
    grad_m_phi = grad_m_phi / train_len;
    grad_G = grad_G / train_len;
end