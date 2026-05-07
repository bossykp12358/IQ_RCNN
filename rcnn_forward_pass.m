% rcnn_forward_pass.m
% V3 - 返回所有BPTT需要的矩阵，并简化输出

function [states, readout_states, T_conv, propagation_op] = rcnn_forward_pass(u, W_in, W_k, N, k_indices, leak, beta2, f_mod)
    % --- 1. 构建物理算子 ---
    % 构建卷积算子 T_conv (Toeplitz 矩阵)
    T_first_col = zeros(N, 1);
    T_first_row = zeros(1, N);
    
    for i = 1:length(k_indices)
        k = k_indices(i);
        if k >= 0
            if k+1 <= N; T_first_col(k + 1) = W_k(i); end
        else
            if abs(k)+1 <= N; T_first_row(abs(k) + 1) = W_k(i); end
        end
    end
    T_conv = toeplitz(T_first_col, T_first_row);
    
    % 构建传播算子 propagation_op (对角矩阵)
    omega_vec = 2 * pi * f_mod * (-(N/2):(N/2-1))';
    propagation_op = diag(exp(1i * beta2 / 2 * omega_vec.^2));
    
    % 完整的单步循环演化矩阵
    T_loop = T_conv * propagation_op;
    
    % --- 2. 循环演化 ---
    states = zeros(N, length(u));
    state_prev = zeros(N, 1);
    
    for t = 1:length(u)
        % 演化方程: state_t = (1-leak)*state_{t-1} + T_loop*state_{t-1} + W_in*u_t
        state_current = (1 - leak) * state_prev + T_loop * state_prev + W_in * u(t);

        states(:, t) = state_current;
        state_prev = state_current;
    end
    
    % --- 3. 准备输出 (仅返回状态，最终输出在主脚本计算) ---
    readout_states = (states);
end