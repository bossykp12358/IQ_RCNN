# data_utils.py

import numpy as np

def generate_narma10_data(data_len, seed):
    np.random.seed(seed)
    u = np.random.rand(data_len)*0.5
    y = np.zeros(data_len)
    order = 10
    for k in range(order, data_len):
        y_hist = y[k-order:k]
        y[k] = 0.3 * y[k-1] + 0.05 * y[k-1] * np.sum(y_hist) + 1.5 * u[k-order] * u[k-1] + 0.1
    return u, y

def generate_pam4_data(num_symbols, samples_per_symbol, snr_dB):
    PAM4_levels = np.array([-3, -1, 1, 3])
    np.random.seed(0) # for reproducibility
    symbol_indices = np.random.randint(0, len(PAM4_levels), num_symbols)
    s_symbols = PAM4_levels[symbol_indices]
    original_signal = np.repeat(s_symbols, samples_per_symbol)
    
    signal_after_isi = original_signal.copy().astype(float)
    L = len(original_signal)
    
    # Non-causal filter from your formula
    for p in range(7, L - 3):
       signal_after_isi[p] = (0.08 * original_signal[p+2] - 0.12 * original_signal[p+1] + 
                              1.0  * original_signal[p]   + 0.18 * original_signal[p-1] - 
                              0.1  * original_signal[p-2] + 0.091* original_signal[p-3] - 
                              0.05 * original_signal[p-4] + 0.04 * original_signal[p-5] + 
                              0.03 * original_signal[p-6] + 0.01 * original_signal[p-7])

    signal_after_nonlinearity = signal_after_isi + 0.036 * signal_after_isi**2 - 0.011 * signal_after_isi**3
    
    signal_power = np.var(signal_after_nonlinearity)
    noise_power = signal_power / (10**(snr_dB / 10))
    noise = np.sqrt(noise_power) * np.random.randn(len(signal_after_nonlinearity))
    distorted_signal = signal_after_nonlinearity + noise
    
    distorted_signal = distorted_signal / np.std(distorted_signal)
    return distorted_signal, original_signal

# ... (mackey_glass function can be added here if needed) ...