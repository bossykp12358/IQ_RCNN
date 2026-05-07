% main_RCNN_trainer.m
% V3 - 修复了变量作用域和BPTT梯度计算的逻辑错误

clear; close all; clc;

%% 1. 配置参数
disp('--- 1. RCNN 配置 ---');
N_neurons = 128;        
N_kernel_taps = 5;      
input_scaling = 0.2; %减小一点以增加稳定性    

learning_rate = 0.0005; %降低学习率以适应更精确的梯度 
ridge_param = 1e-4;      
num_epochs = 15;         
washout_len = 256;
train_len = 1000;

data_len = 2200;
[u, y_target] = generate_narma10_data(data_len, 42);

f_mod = 10e9;             
beta2_loop_total = -2e-26; % 典型的光纤色散值为负
leak_rate = 0.9;           % leak_rate越小，记忆越长
                          
%% 2. 初始化可学习的权重
disp('--- 2. 初始化权重 ---');
rng(123);

W_in = (rand(N_neurons, 1) - 0.5) * input_scaling;

kernel_indices = -floor(N_kernel_taps/2) : floor(N_kernel_taps/2);
% 初始化为小的随机复数值 (Xavier/Glorot initialization style)
scale = sqrt(6 / (N_kernel_taps + N_neurons));
W_k = (rand(N_kernel_taps, 1) - 0.5 + 1i * (rand(N_kernel_taps, 1) - 0.5)) * scale;

W_out = (rand(1, N_neurons) - 0.5) * sqrt(6 / (N_neurons + 1));
b_out = 0;

%% 3. 数据预处理
u_train = u(washout_len+1 : washout_len+train_len);
y_train = y_target(washout_len+1 : washout_len+train_len);

u_test = u(washout_len+train_len+1 : end);
y_test = y_target(washout_len+train_len+1 : end);

%% 4. 训练循环
disp('--- 4. 开始训练循环 ---');
train_loss_history = zeros(num_epochs, 1);

for epoch = 1:num_epochs
    % --- a. 前向传播 ---
    % 获取所有中间产物用于BPTT
    [y_pred_train, states_train, T_conv, propagation_op] = rcnn_forward_pass(u_train, W_in, W_k, N_neurons, kernel_indices, leak_rate, beta2_loop_total, f_mod);
    
    % --- b. 计算损失和梯度 (Backward Pass - BPTT) ---
    error_train = W_out*y_pred_train - y_train;
    
    grad_W_out = error_train * (states_train)' + ridge_param * W_out;
    grad_b_out = sum(error_train);
    
    % 完整的循环矩阵 T_loop
    T_loop = T_conv * propagation_op;
    Total_T = (1 - leak_rate) * eye(N_neurons) + T_loop;

    % BPTT 初始化
    grad_W_k = zeros(size(W_k));
    delta_out = W_out' * error_train; % (N x len)
    delta_t_plus_1 = zeros(N_neurons, 1); % 初始化从未来传回的误差
    
    % 从后向前循环
    for t = length(u_train):-1:1
        % 当前时刻的误差信号
        delta_t = delta_out(:, t) + Total_T' * delta_t_plus_1; % Total_T' = ( (1-leak)I + T_loop )'

        % 获取 t-1 时刻的状态
        if t > 1
            state_prev = states_train(:, t-1);
        else
            state_prev = zeros(N_neurons, 1);
        end

        % 计算对 T_conv 的梯度贡献
        % state_t ≈ T_conv * propagation_op * state_prev
        grad_T_conv_contribution = delta_t * (propagation_op * state_prev)';

        % 将对 T_conv 的梯度贡献累加到 W_k 上
        % grad_Wk = sum_{i,j where i-j=k} (grad_T_conv_ij)
        for k_idx = 1:N_kernel_taps
            k = kernel_indices(k_idx);
            % 对角线求和, 高效计算
            grad_W_k(k_idx) = grad_W_k(k_idx) + sum(diag(grad_T_conv_contribution, k));
        end

        % 更新下一轮(更早时刻)的 "未来" 误差
        delta_t_plus_1 = delta_t;
    end
    
    grad_W_k = grad_W_k + ridge_param * W_k; 
    
    % --- c. 更新权重 ---
    W_out = W_out - learning_rate * grad_W_out;
    W_k = W_k - learning_rate * grad_W_k;
    
    train_loss = mean(error_train.^2);
    train_loss_history(epoch) = train_loss;
    fprintf('Epoch %d/%d, Train Loss (MSE): %f\n', epoch, num_epochs, train_loss);
end

%% 5. 测试
disp('--- 5. 测试训练好的网络 ---');
[y_pred_test, ~] = rcnn_forward_pass(u_test, W_in, W_k, N_neurons, kernel_indices, leak_rate, beta2_loop_total, f_mod);
y_pred_test = W_out *(y_pred_test); % 计算最终输出

nmse = mean((y_pred_test - y_test).^2) / var(y_test);
fprintf('--- 测试完成! NMSE = %f ---\n', nmse);

%% 6. 可视化
% (与上一版相同，无需修改)
figure('Position', [100, 100, 1400, 500]);
subplot(1,3,1);
plot(y_test, 'b', 'LineWidth', 1.5, 'DisplayName', '目标'); hold on;
plot(y_pred_test, 'r--', 'LineWidth', 1.5, 'DisplayName', 'RCNN 预测');
xlim([1, 200]); legend; title(['NARMA10 Prediction (NMSE = ' num2str(nmse) ')']); grid on;

subplot(1,3,2);
plot(1:num_epochs, 10*log10(train_loss_history), '-o');
title('Training Loss'); xlabel('Epoch'); ylabel('MSE (dB)'); grid on;

subplot(1,3,3);
stem(kernel_indices, abs(W_k), 'b', 'filled', 'DisplayName', '幅度 |W_k|'); hold on;
stem(kernel_indices, rad2deg(angle(W_k)), 'r', 'DisplayName', '相位 (度)');
title('学习到的循环卷积核'); xlabel('Tap Index (k)'); ylabel('权重值'); grid on; legend;