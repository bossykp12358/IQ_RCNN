function [u, y] = generate_narma10_data(data_len, seed)
    order = 10; rng(seed);
    u = rand(1, data_len) * 0.5;
    y = zeros(1, data_len);
    for k = order+1:data_len
        y_hist = y(k-1:-1:k-order);
        y(k) = 0.3*y(k-1) + 0.05*y(k-1)*sum(y_hist) + 1.5*u(k-order)*u(k-1) + 0.1;
    end
end