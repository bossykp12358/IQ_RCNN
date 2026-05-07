"""
rc_metrics.py

用于 RC(Reservoir Computing) 模式下的指标计算：
- 有效秩 effective rank (1阶/2阶表示能力)
- 记忆容量 memory capacity (线性读出对延迟输入的可恢复能力)

设计目标：
- 只依赖 torch/numpy
- 兼容 complex 张量（用于二阶基底 Q 的秩分析）
"""

from __future__ import annotations

from typing import List, Tuple

import torch


def calc_effective_rank(matrix_or_singular_values: torch.Tensor) -> float:
    """
    计算有效秩 (Effective Rank)

    定义：
      r_eff = exp( - sum_i p_i log(p_i) )
    其中 p_i = s_i / sum(s_i)

    输入：
    - 若传入 1D：视为奇异值向量 s
    - 若传入 2D：对矩阵直接做 SVD 得到奇异值
    """
    x = matrix_or_singular_values
    if x.ndim == 1:
        s = x
    elif x.ndim == 2:
        # 直接对矩阵做 SVD (支持 complex)
        try:
            s = torch.linalg.svdvals(x)
        except Exception:
            return 1.0
    else:
        raise ValueError(f"calc_effective_rank expects 1D or 2D tensor, got shape={tuple(x.shape)}")

    s = torch.nan_to_num(s).abs()
    s_sum = torch.sum(s)
    if float(s_sum) < 1e-12:
        return 0.0

    p = s / (s_sum + 1e-12)
    entropy = -torch.sum(p * torch.log(p + 1e-12))
    return float(torch.exp(entropy).item())


def ridge_solve(X: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    """
    岭回归闭式解（带偏置项由调用方拼接）
      w = (X^T X + λI)^(-1) X^T y

    X: [T, D]
    y: [T] or [T,1]
    """
    lam = float(max(lam, 1e-12))
    if y.ndim == 1:
        y = y.unsqueeze(1)
    XtX = X.t() @ X
    rhs = X.t() @ y
    eye = torch.eye(XtX.shape[0], device=X.device, dtype=X.dtype)
    try:
        w = torch.linalg.solve(XtX + lam * eye, rhs)
    except Exception:
        w = torch.linalg.pinv(XtX + lam * eye) @ rhs
    return w


def calc_memory_capacity(
    states: torch.Tensor,
    raw_u: torch.Tensor,
    washout_len: int,
    train_len: int,
    test_len: int,
    max_delay: int = 10,
    ridge_lambda: float = 1e-4,
) -> Tuple[float, List[float]]:
    """
    计算记忆容量 (Memory Capacity)

    标准定义：MC = sum_{k=1..K} R^2( u[t-k], y_out[t] )
    这里用岭回归训练每个 delay 的 readout，然后在 test 段计算 R^2。

    states:
      - 来自 reservoir 的状态序列（建议是 PD 后实值状态）
      - 形状：[T_total - washout_len, D]
    raw_u:
      - 原始输入序列（shape: [T_total] 或 [T_total,1]）
    """
    u = raw_u
    if u.ndim == 2:
        u = u.squeeze(1)
    u = u.float().view(-1)

    # states 对应的“时间索引”从 washout_len 开始
    if washout_len < max_delay:
        raise ValueError(f"washout_len({washout_len}) must be >= max_delay({max_delay}) for MC alignment.")

    T_states = states.shape[0]
    need_states = train_len + test_len
    if T_states < need_states:
        raise ValueError(f"Not enough states: got {T_states}, need >= {need_states} (train_len+test_len).")

    # 训练/测试特征
    X_train = states[:train_len]
    X_test = states[train_len : train_len + test_len]

    # 加偏置项
    ones_tr = torch.ones(train_len, 1, device=states.device, dtype=states.dtype)
    ones_te = torch.ones(test_len, 1, device=states.device, dtype=states.dtype)
    Xtr = torch.cat([X_train, ones_tr], dim=1)
    Xte = torch.cat([X_test, ones_te], dim=1)

    mc_total = 0.0
    mc_profile: List[float] = []

    for k in range(1, int(max_delay) + 1):
        # states[t] 对应 raw_u[washout_len + t]
        # 目标：raw_u[(washout_len + t) - k]
        start_u = washout_len - k
        y_tr = u[start_u : start_u + train_len].to(states.device)
        y_te = u[start_u + train_len : start_u + train_len + test_len].to(states.device)

        w = ridge_solve(Xtr, y_tr, lam=ridge_lambda)  # [D+1,1]
        pred = (Xte @ w).squeeze(1)

        # R^2 = 1 - mse/var
        err = pred - y_te
        mse = torch.mean(err * err)
        var = torch.var(y_te)
        r2 = 1.0 - (mse / (var + 1e-12))
        r2 = torch.nan_to_num(r2, nan=0.0, posinf=0.0, neginf=0.0)
        r2v = float(torch.clamp(r2, min=0.0, max=1.0).item())

        mc_total += r2v
        mc_profile.append(r2v)

    return mc_total, mc_profile


def second_order_effective_rank_from_impulse_modes(v_list: List[torch.Tensor]) -> float:
    """
    基于脉冲响应模态 v_k（复数向量），构造二阶基底：
      q_ij = v_i ⊙ conj(v_j)
      Q = [q_00, q_01, ..., q_(K-1)(K-1)]  (列拼接)
    返回 Q 的有效秩。
    """
    if len(v_list) == 0:
        return 0.0
    q_cols = []
    for vi in v_list:
        for vj in v_list:
            q_cols.append(vi * torch.conj(vj))
    Q = torch.stack(q_cols, dim=1)  # [N, K^2]
    return calc_effective_rank(Q)


