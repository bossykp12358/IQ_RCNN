% trainable_reservoir_pass.m
function [loss, grad_m_phi, grad_W, grad_G] = trainable_reservoir_pass(m_phi_components, W_out, G0_dB,params)
    % 功能: 执行一次完整的前向+反向传播周期
    % 输入: 
    %   m_phi_components - 当前的可训练物理参数 (向量)
    %   params           - 包含所有固定参数和数据的结构体
    % 输出:
    %   loss         - 当前参数下的训练损失 (MSE)
    %   grad_m_phi   - 计算出的梯度
    %   W_out_final  - 在当前状态下用岭回归计算出的最优读出层
    
    % --- 解包参数 ---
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

    % --- 1. 构建时域调制信号 (同V6.1) ---
    phase_term = 0;
    for i = 1:length(m_phi_components)
        phase_term = phase_term + m_phi_components(i) * cos(multi_tone_omegas(i) * omega_mod * t);
    end
    mod_phase_signal = exp(-1i * phase_term);
   A = zeros(N_points, 1); % 真正的初始状态是零 
   for k = 1:washout_len
        % 前向传播一步
        current_window = Input_Windows(:,k);
        input_freq_amplitudes = input_scaling * (input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1); A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input = ifft(ifftshift(A_w_input));
        A = A + A_input;
        A = A * G0_dB * leak_rate;
        A_w = fftshift(fft(A));
        A_w = A_w .* exp(1i * beta2_loop_total / 2 * omega.^2);
        A = ifft(ifftshift(A_w));
        A = A .* mod_phase_signal;
    end
    % A 现在包含了前256步冲刷数据的全部历史，是进入训练阶段的正确初始状态
    A_after_washout = A;
    
    % [B] 训练阶段 (从正确的初始状态开始)
    ReservoirStates_train = zeros(N_virtual_neurons, train_len);
    All_A_before_gain = zeros(N_points, train_len, 'like', 1i); % 存储施加增益前的状态
    All_A_train = zeros(N_points, train_len, 'like', 1i);
    All_Aw_train = zeros(N_points, train_len, 'like', 1i);
    
    A = A_after_washout; % <--- 从这里开始
    
    for k_idx = 1:train_len
        k = train_indices(k_idx);
        current_window = Input_Windows(:,k);
        input_freq_amplitudes = input_scaling * (input_mask_matrix*current_window);
        A_w_input = zeros(N_points,1);
        A_w_input(neuron_indices) = input_freq_amplitudes .* fixed_phase_mask;
        A_input = ifft(ifftshift(A_w_input));
        A = A + A_input;
        All_A_before_gain(:, k_idx) = A; % <<< 存储施加增益前的状态
        A = A * G0_dB * leak_rate;
        A_w = fftshift(fft(A));
        A_w = A_w .* exp(1i * beta2_loop_total / 2 * omega.^2);
        A = ifft(ifftshift(A_w));
        All_A_train(:, k_idx) = A;
        A = A .* mod_phase_signal;
        A_w_modulated = fftshift(fft(A));
        All_Aw_train(:, k_idx) = A_w_modulated;
        ReservoirStates_train(:, k_idx) = abs(A_w_modulated(neuron_indices)).^2;
    end

    % --- 3. 岭回归计算 W_out ---    不再直接岭回归，而是改为梯度下降训练
    
    %max_vals = max(ReservoirStates_train, [], 2);
    %max_vals(max_vals == 0) = 1;
    %States_train_norm = ReservoirStates_train ./ max_vals;
    %W_out_final = target_train * States_train_norm' / (States_train_norm * States_train_norm' + ridge_param * eye(N_virtual_neurons));
    
    % --- 4. 计算损失 ---
    Predicted_outputs_train = W_out * ReservoirStates_train;
    train_error = Predicted_outputs_train - target_train;
    loss = mean(train_error.^2);
    
    % --- 5. 反向传播计算 dLoss/dm_phi ---
    % (1) 计算 dLoss/dW_out
    grad_W = (2 * train_error * ReservoirStates_train') / train_len + 2 * ridge_param * W_out;
    
    grad_m_phi = zeros(size(m_phi_components));
    grad_G = 0;
    delta_state = W_out' * (2 * train_error);
    
%     for k_idx = 1:train_len
%         A_pre_mod = All_A_train(:, k_idx);
%         A_w_post_mod = All_Aw_train(:, k_idx);
%         
%         delta_w = zeros(N_points, 1, 'like', 1i);
%         delta_w(neuron_indices) = delta_state(:, k_idx) .* (2 * A_w_post_mod(neuron_indices));
%         delta_t = ifft(ifftshift(delta_w)) * N_points;
%         
%         grad_phase_term = real(conj(1i * A_pre_mod .* mod_phase_signal) .* delta_t);
%         
%         for i = 1:length(m_phi_components)
%             dphase_dm = cos(multi_tone_omegas(i) * omega_mod * t);
%             grad_m_phi(i) = grad_m_phi(i) + sum(grad_phase_term .* dphase_dm);
%         end
%     end
%     grad_m_phi = grad_m_phi / train_len;
    dAdA_prev = zeros(N_points, 1, 'like', 1i); % 存储从下一个时间步传回的梯度
    
    for k_idx = train_len:-1:1 % <<< 时间反向
        k = train_indices(k_idx);
        
        % 获取存储的状态
        A_w_post_mod = All_Aw_train(:, k_idx);%频率信号
        A_before_gain = All_A_before_gain(:, k_idx);%时间信号
        
        % 1. 计算对当前输出的梯度
        delta_w = zeros(N_points, 1, 'like', 1i);
        delta_w(neuron_indices) = delta_state(:, k_idx) .* (2 * A_w_post_mod(neuron_indices));
        % 2. 将梯度传播回时域调制之后
        dAdA_post_mod = ifft(ifftshift(delta_w)) * N_points;
        % 3. 加上从未来(k+1)传回的梯度
        dAdA_post_mod = dAdA_post_mod + dAdA_prev;
        
        % 4. 传播通过时域调制，计算对 m_phi 的梯度
        phase_term_k=0; for i=1:length(m_phi_components),phase_term_k=phase_term_k+m_phi_components(i)*cos(multi_tone_omegas(i)*omega_mod*(t-k*(0)));end % tau=0 For simplicity
        mod_phase_signal_k = exp(-1i*phase_term_k);
        grad_phase_term = real(conj(-1i*A_before_gain.*G0_dB.*leak_rate.*mod_phase_signal_k) .* dAdA_post_mod);
        for i=1:length(m_phi_components)
            grad_m_phi(i) = grad_m_phi(i) + sum(grad_phase_term .* cos(multi_tone_omegas(i)*omega_mod*(t-k*(0))));
        end
        % 5. 传播回时域调制之前
        dAdA_pre_mod = dAdA_post_mod .* conj(mod_phase_signal_k);
        % 6. 传播通过色散
        dAdA_pre_mod_w = fftshift(fft(dAdA_pre_mod));
        dAdA_pre_mod_w = dAdA_pre_mod_w .* exp(-1i*beta2_loop_total/2*omega.^2); % 反向传播是共轭
        dAdA_pre_disp = ifft(ifftshift(dAdA_pre_mod_w));
        % 7. 传播通过增益，计算对 G0_dB 的梯度
        grad_G = grad_G + real(sum(conj(A_before_gain*leak_rate) .* dAdA_pre_disp));
        % 8. 传播回增益之前，这是新的 dAdA_prev
        dAdA_prev = dAdA_pre_disp * G0_dB * leak_rate;
    end
    grad_m_phi = grad_m_phi / train_len;
    grad_G = grad_G / train_len;
end