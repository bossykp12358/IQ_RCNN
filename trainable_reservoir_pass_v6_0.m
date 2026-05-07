% trainable_reservoir_pass_v6.0.m
function [loss, grad_m_phi, grad_W, grad_G] = trainable_reservoir_pass_v6_0(m_phi_components, W_out, G0_dB, params)
    % V6.0: 实现了严谨的、基于Wirtinger Calculus的复数BPTT
    %       通过同时传播梯度和共轭梯度，确保了梯度方向的数学正确性。

    % --- 解包参数 ---
    % ... (省略) ...
    t=params.t; omega_mod=params.omega_mod; N_points=params.N_points;
    multi_tone_omegas=params.multi_tone_omegas; washout_len=params.washout_len;
    train_len=params.train_len; train_indices=params.train_indices;
    Input_Windows=params.Input_Windows; input_scaling=params.input_scaling;
    input_mask_matrix=params.input_mask_matrix; fixed_phase_mask=params.fixed_phase_mask;
    neuron_indices=params.neuron_indices; leak_rate=params.leak_rate;
    beta2_loop_total=params.beta2_loop_total; omega=params.omega;
    target_train=params.target_train; ridge_param=params.ridge_param;

    % --- 1. 静态调制信号 (根据您的要求) ---
    phase_term = 0;
    for i = 1:length(m_phi_components), phase_term = phase_term + m_phi_components(i) * cos(multi_tone_omegas(i) * omega_mod * t); end
    mod_phase_signal = exp(-1i * phase_term);

    % --- 2. 前向传播 (与之前相同) ---
    A = zeros(N_points, 1);
    for k = 1:washout_len
        current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input=ifft(ifftshift(A_w_input)); A=A+A_input; A=A*G0_dB*leak_rate;
        A_w=fftshift(fft(A));A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2);A=ifft(ifftshift(A_w));
        A=A.*mod_phase_signal;
    end
    A_after_washout = A;
    ReservoirStates_train = zeros(params.N_virtual_neurons, train_len);
    All_A_before_gain = zeros(N_points, train_len, 'like', 1i);
    All_Aw_post_mod = zeros(N_points, train_len, 'like', 1i);
    A = A_after_washout;
    for k_idx = 1:train_len
        k = train_indices(k_idx);
        current_window=Input_Windows(:,k); input_freq_amplitudes=input_scaling*(input_mask_matrix*current_window);
        A_w_input=zeros(N_points,1);A_w_input(neuron_indices)=input_freq_amplitudes.*fixed_phase_mask;
        A_input=ifft(ifftshift(A_w_input)); A=A+A_input;
        All_A_before_gain(:,k_idx) = A;
        A=A*G0_dB*leak_rate; A_w=fftshift(fft(A));A_w=A_w.*exp(1i*beta2_loop_total/2*omega.^2);A=ifft(ifftshift(A_w));
        A=A.*mod_phase_signal; A_w_modulated=fftshift(fft(A)); All_Aw_post_mod(:,k_idx)=A_w_modulated;
        ReservoirStates_train(:,k_idx)=abs(A_w_modulated(neuron_indices)).^2;
    end

    % --- 3. 计算损失 ---
    Predicted_outputs_train = W_out * ReservoirStates_train;
    train_error = Predicted_outputs_train - target_train;
    loss = mean(train_error.^2);

    % --- 4. <<< CRITICAL FIX: 严谨的复数BPTT >>> ---
    grad_W = (2*train_error*ReservoirStates_train')/train_len + 2*ridge_param*W_out;
    grad_m_phi=zeros(size(m_phi_components)); grad_G=0;
    delta_state = W_out' * (2 * train_error);
    
    % <<< NEW: 同时传播梯度和共轭梯度 >>>
    dAdA_prev = zeros(N_points, 1, 'like', 1i);
    dAdA_conj_prev = zeros(N_points, 1, 'like', 1i);

    for k_idx = train_len:-1:1
        A_w_post_mod = All_Aw_post_mod(:, k_idx);
        A_before_gain = All_A_before_gain(:, k_idx);
        A_pre_mod = ifft(ifftshift(fft(A_before_gain*G0_dB*leak_rate).*exp(1i*beta2_loop_total/2*omega.^2)));

        % 1. 计算对输出状态的梯度
        dLdStates = delta_state(:, k_idx);
        
        % 2. 将梯度传播回频域光场 A_w 和 conj(A_w)
        % dL/dA_w = dL/dStates * conj(A_w)
        % dL/d(conj(A_w)) = dL/dStates * A_w
        dLdAw_w = zeros(N_points, 1, 'like', 1i);
        dLdAw_conj_w = zeros(N_points, 1, 'like', 1i);
        dLdAw_w(neuron_indices) = dLdStates .* conj(A_w_post_mod(neuron_indices));
        dLdAw_conj_w(neuron_indices) = dLdStates .* A_w_post_mod(neuron_indices);
        
        % 3. 将梯度传播回时域光场 A_t 和 conj(A_t)
        dLdAt_t = ifft(ifftshift(dLdAw_w)) * N_points;
        dLdAt_conj_t = ifft(ifftshift(dLdAw_conj_w)) * N_points;
        
        % 4. 加上从未来传回的梯度
        dLdAt_t = dLdAt_t + dAdA_prev;
        dLdAt_conj_t = dLdAt_conj_t + dAdA_conj_prev;
        
        % 5. 传播通过时域调制，计算对 m_phi 的梯度
        dLd_phase = -1i*A_pre_mod.*mod_phase_signal .* dLdAt_t + 1i*conj(A_pre_mod.*mod_phase_signal) .* dLdAt_conj_t;
        grad_phase_term = real(dLd_phase);
        for i=1:length(m_phi_components)
             grad_m_phi(i) = grad_m_phi(i) + sum(grad_phase_term .* cos(multi_tone_omegas(i)*omega_mod*t));
        end
        
        % 6. 传播回调制之前
        dLdAt_pre_mod = dLdAt_t .* mod_phase_signal;
        dLdAt_conj_pre_mod = dLdAt_conj_t .* conj(mod_phase_signal);
        
        % 7. 传播通过色散
        dLdAw_pre_mod = fftshift(fft(dLdAt_pre_mod));
        dLdAw_conj_pre_mod = fftshift(fft(dLdAt_conj_pre_mod));
        gvd_op = exp(1i*beta2_loop_total/2*omega.^2);
        dLdAw_pre_disp = dLdAw_pre_mod .* conj(gvd_op);
        dLdAw_conj_pre_disp = dLdAw_conj_pre_mod .* gvd_op;
        dLdAt_pre_disp = ifft(ifftshift(dLdAw_pre_disp));
        dLdAt_conj_pre_disp = ifft(ifftshift(dLdAw_conj_pre_disp));
        
        % 8. 传播通过增益，计算对 G0_dB 的梯度
        dLdG = A_before_gain*leak_rate .* dLdAt_pre_disp + conj(A_before_gain*leak_rate) .* dLdAt_conj_pre_disp;
        grad_G = grad_G + real(sum(dLdG));

        % 9. 准备传到更遥远的过去
        dAdA_prev = dLdAt_pre_disp * G0_dB * leak_rate;
        dAdA_conj_prev = dLdAt_conj_pre_disp * G0_dB * leak_rate;
    end
    grad_m_phi = grad_m_phi / train_len;
    grad_G = grad_G / train_len;
end