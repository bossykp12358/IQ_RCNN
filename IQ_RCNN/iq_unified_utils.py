"""
iq_unified_utils.py(统一版工具函数)

这个文件只放“与业务/物理无关、但整个工程都需要”的通用工具:
- 随机种子控制(保证可复现)
- 目录/JSON/CSV 保存
- 搜索空间(grid/random)生成
- 物理网格参数构建(t/omega/neuron_indices + masked 所需的 mask/phase)
- 数据对齐(decision_delay + window_size)
- PAM4 电平 <-> 类别索引 的映射与量化

## 推荐用户修改位置(一般不需要改这个文件)
- 通常只需要在 `iq_unified_main.py` 里修改 `base_p`、`search_space`、`do_snr_sweep`
- 只有当你要:
  - 自定义 neuron_indices 选取逻辑
  - 改 decision_delay 的对齐规则(例如改成预测未来 y[k+delay])
  才建议改这里的 `build_physical_grid_and_masks()` 或 `prepare_supervised_dataset()`
"""

from __future__ import annotations

import itertools
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


def set_global_seed(seed: int) -> None:
    """
    作用:设置全局随机种子,保证可复现。

    为什么这么设计:
    - 实验包含:PAM4 数据随机、mask 随机、PyTorch 初始化随机、GPU 的随机性
    - 在超参搜索中,如果不固定 seed,会把“随机波动”误当成“超参更好”

    - 一般不直接调用；由 `iq_unified_main.py` 在每个 run 里调用
    - 如果想让每个 run 都完全相同(不建议),可以固定为同一个 seed
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def now_run_id(prefix: str = "run") -> str:
    """
    作用:生成一个时间戳 ID,用于结果目录命名,避免覆盖旧结果。
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"


def ensure_dir(p: Path) -> Path:
    """作用:确保目录存在(mkdir -p 的 python 版)。"""
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path, obj: Any) -> None:
    """
    作用:把 dict/list 等对象保存为 UTF-8 JSON,便于复现与审计。

    设计原则:
    - 每次 run 都保存 params.json / metrics.json
    - 这样后续可以不跑代码,只看 JSON 就知道当时的设置
    """
    """
    作用:把对象保存为 JSON(UTF-8)。

    关键点(为什么要特殊处理):
    - 你的参数/结果里经常包含 numpy 标量(np.int64/np.float64)、numpy 数组、Path、甚至 torch.Tensor
    - Python 标准 json 默认不能序列化这些类型
    - 所以这里提供一个 default 转换器，把它们转换成“JSON 原生类型”(int/float/list/str)
    """

    def _json_default(o: Any):
        # numpy 标量
        if isinstance(o, (np.integer, np.floating)):
            return o.item()
        # numpy 数组
        if isinstance(o, np.ndarray):
            return o.tolist()
        # Path
        if isinstance(o, Path):
            return str(o)
        # complex（尽量别在参数里放复数；这里做兜底）
        if isinstance(o, complex):
            return {"real": float(o.real), "imag": float(o.imag)}
        # torch.Tensor（可选支持；避免在无 torch 环境 import 失败）
        try:
            import torch
            if isinstance(o, torch.Tensor):
                return o.detach().cpu().numpy().tolist()
        except Exception:
            pass
        # 其它类型：交给 json 处理（会抛 TypeError，便于定位）
        raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    """
    作用:把嵌套 dict 打平成一层,方便写 CSV:
      {"a": {"b": 1}} -> {"a.b": 1}

    为什么需要:
    - params.json 里有嵌套结构(例如 kernel_init.delay_slope)
    - CSV 是二维表,不好直接存嵌套 dict,所以先拍平
    """
    items: Dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str] | None = None) -> None:
    """
    作用:写一个简单 CSV(不依赖 pandas)。
    - rows: 每行是一个 dict
    - fieldnames: 可指定列顺序；若不指定,会用所有 key 的并集(排序后)

    为什么不用 pandas:
    - 环境不一定装了 pandas
    - CSV 写入非常简单,标准库 csv 足够用
    """
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # 仍然写一个空文件,避免上层脚本报错
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return

    if fieldnames is None:
        keys = set()
        for r in rows:
            keys.update(r.keys())
        fieldnames = sorted(keys)

    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            # 把 numpy 类型转成 python 标量,避免 csv 写出奇怪格式
            out = {}
            for k in fieldnames:
                val = r.get(k, "")
                if isinstance(val, (np.integer, np.floating)):
                    val = val.item()
                out[k] = val
            w.writerow(out)


def to_numpy(x):
    """
    作用:把 torch.Tensor 安全转成 numpy(detach + cpu),用于保存/绘图。

    重要提醒(为什么这里要 copy):
    - `tensor.detach().cpu().numpy()` 在 CPU 场景下通常会返回“共享底层内存”的 numpy view
    - 如果后续训练对同一个 Tensor 做 in-place 更新(比如 optimizer.step() 修改参数),
      这个 view 也会跟着变,导致你以为“init_kernel 和 final_kernel 一模一样”
    - 所以这里默认返回拷贝,保证“当时保存的快照”不会被后续覆盖
    """
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().copy()
    except Exception:
        pass
    return np.asarray(x).copy()


def set_nested(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """
    作用:支持用 "a.b.c" 的方式写入嵌套字典。

    为什么这么设计:
    - search_space 里想扫 `kernel_init.delay_slope` 这种嵌套参数
    - 用 dotted key 可以让 search_space 写起来非常扁平、清晰

    用户怎么用:
    - 一般不直接调用；由 `iq_unified_main.py` 在每个 run 合并 cfg 时调用
    """
    parts = dotted_key.split(".")
    cur = d
    for k in parts[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value


def get_nested(d: Dict[str, Any], dotted_key: str, default=None):
    """
    作用:读取嵌套字典的 dotted key(和 set_nested 对应)。
    """
    parts = dotted_key.split(".")
    cur = d
    for k in parts:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def iter_grid(search_space: Dict[str, List[Any]]) -> Iterable[Dict[str, Any]]:
    """
    笛卡尔积网格搜索:search_space 的 value 必须是 list。

    使用建议:
    - 适合维度少、每个维度点数也不多的情况
    - 若维度多(>5)且每维点数多,组合爆炸,建议用 random 搜索
    """
    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def sample_random(search_space: Dict[str, List[Any]], n_samples: int, seed: int) -> Iterable[Dict[str, Any]]:
    """
    作用:从离散 search_space 中做随机采样(random search)。

    为什么要有:
    - grid 很快组合爆炸
    - random 对高维搜索更经济,常常能先找到“可用区域”
    """
    rng = np.random.default_rng(seed)
    keys = list(search_space.keys())
    for _ in range(n_samples):
        cfg = {}
        for k in keys:
            vals = search_space[k]
            cfg[k] = vals[int(rng.integers(0, len(vals)))]
        yield cfg


def build_physical_grid_and_masks(p: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一构建物理网格参数:
    - df, dt, t, omega
    - neuron_indices
    - input_mask_matrix, fixed_phase_mask(masked/center;pm_nonlinear 可占位)

    为什么这么设计:
    - 旧代码里很多脚本各自写一遍 grid/mask 构建,容易“漏一个参数”或“写死32个神经元”
    - 这里统一生成,保证模型一定拿到完整的 p['t'], p['omega'], p['neuron_indices']

    用户推荐修改位置:
    - 一般不改这里；应该在 main 里改:
      - N_points / N_virtual_neurons / f_mod / f_mod_index_step
      - injection_mode(决定是否需要 mask)
    - 如果你想改变 neuron_indices 的选取(例如不对称选取、只取正频),才改这里的生成方式
    """
    f_mod = float(p["f_mod"])
    N_points = int(p["N_points"])
    step = int(p["f_mod_index_step"])
    N_virtual_neurons = int(p["N_virtual_neurons"])

    df = f_mod / step
    dt = 1.0 / (df * N_points)
    t = (np.arange(-N_points / 2, N_points / 2) * dt).astype(np.float64)
    omega = (2 * np.pi * np.arange(-N_points / 2, N_points / 2) * df).astype(np.float64)

    center_idx = N_points // 2
    # ======= 修复奇偶数神经元不对齐的 Bug =======
    start_idx = -(N_virtual_neurons // 2)
    end_idx = start_idx + N_virtual_neurons
    idx_range = np.arange(start_idx, end_idx)
    # ============================================
    
    neuron_indices = (center_idx + step * idx_range).astype(int)

    p = dict(p)  # copy
    p["df"] = df
    p["dt"] = dt
    p["t"] = t
    p["omega"] = omega
    p["neuron_indices"] = neuron_indices

    # masks
    window_size = int(p.get("window_size", 1))
    inj = str(p.get("injection_mode", "center")).lower()
    if inj == "masked":
        seed_mask = int(p.get("mask_seed", 123))
        seed_phase = int(p.get("phase_seed", 456))
        rng_m = np.random.default_rng(seed_mask)
        rng_p = np.random.default_rng(seed_phase)
        p["input_mask_matrix"] = (rng_m.random((N_virtual_neurons, window_size)) - 0.5).astype(np.float32)
        p["fixed_phase_mask"] = np.exp(1j * 2 * np.pi * rng_p.random((N_virtual_neurons, 1))).astype(np.complex64)
    else:
        # center / pm_nonlinear:占位(保持接口一致)
        p["input_mask_matrix"] = np.zeros((N_virtual_neurons, window_size), dtype=np.float32)
        p["fixed_phase_mask"] = np.zeros((N_virtual_neurons, 1), dtype=np.complex64)

    return p


def prepare_supervised_dataset(
    p: Dict[str, Any],
    raw_u: np.ndarray,
    raw_target_idx: np.ndarray,
    raw_target_float: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    统一的数据对齐逻辑(主要用于PAM4)。

    - decision_delay=d:Input 用 u[k+d];Target 用 y[k](等价于“看到未来,判过去”)
    - window_size=w:Input_Windows shape = [num_samples, w]

    为什么这么设计:
    - PAM4 的 ISI 公式含有 p+1、p+2 等“未来符号”项
    - decision_delay 的思想:让 RC 在做 y[k] 决策时,状态里已经混入了 u[k+delay] 的影响
    - 这与旧的 pm_delay / delay_loop_final 脚本保持一致

    用户应该怎么改:
    - 通常只改 main 里的 decision_delay / window_size
    - 如果你想做“预测未来”(例如用当前输入预测 y[k+delay]),那才需要改这里的对齐方式
    """
    window = int(p.get("window_size", 1))
    delay = int(p.get("decision_delay", 0))
    task = str(p.get("task", "pam4")).lower()

    if task == "pam4":
        num_valid = int(p["data_len"]) - window - delay
        if num_valid <= 0:
            raise ValueError(f"Invalid data_len/window/delay: num_valid={num_valid}")
        X = np.array([raw_u[k + delay : k + delay + window] for k in range(num_valid)], dtype=np.float32)
        y = np.array([raw_target_idx[k] for k in range(num_valid)], dtype=np.int64)
        return X, y

    # ==========================================
    # 分支 2: NARMA10 / Mackey-Glass (通用回归)
    # ==========================================
    if raw_target_float is None:
        raise ValueError(f"{task} requires raw_target_float")

    # 【核心修改 1】: 不再盲目信任 p["data_len"]，而是以实际传入数组长度为准
    actual_len = len(raw_u)
    
    # 【核心修改 2】: 区分“预对齐任务”和“未对齐任务”
    # MG 任务在 main 里已经对齐好了 (delay=0)，所以不需要额外的 Window Shift。
    # NARMA 任务通常也建议在 main 里处理好，这里我们做一个通用的切片逻辑。
    
    # 我们定义: X[k] 取 raw_u[k : k+window]
    # 我们需要确定 y[k] 取什么?
    
    if task == "narma10":
        # NARMA 传统逻辑: 用 u[k...k+w] 预测 y[k+w] (Target 在窗口末端)
        # 这也是你旧代码的逻辑，保留以兼容
        target_offset = delay
    else:
        # Mackey-Glass / 通用逻辑: 
        # 假设 Main 函数已经做好了对齐 (delay=0)，即 u[0] 对应 y[0]
        # 当我们取 u[k : k+window] 时，通常认为这一帧对应的时间点是窗口末端
        # 但既然 Main 已经对齐，我们认为 Input[k] (窗口起始) 对应的就是 Target[k]
        # 或者更简单: 不做额外偏移，完全信任 Main 的对齐
        target_offset = 0

    # 计算有效样本数
    # Input 需要: [k, k+window] -> 最大索引 k+window <= actual_len
    # Target 需要: [k+offset]   -> 最大索引 k+offset < actual_len
    # 也就是 k < actual_len - window  AND  k < actual_len - offset
    
    max_k_input = actual_len - window
    max_k_target = actual_len - target_offset
    num_valid = min(max_k_input, max_k_target)
    
    if num_valid <= 0:
         raise ValueError(f"Data too short for window={window}, offset={target_offset}, len={actual_len}")

    # 构造数据
    X = np.array([raw_u[k : k + window] for k in range(num_valid)], dtype=np.float32)
    y = np.array([raw_target_float[k + target_offset] for k in range(num_valid)], dtype=np.float32)
    
    return X, y


def pam4_levels_and_mapping():
    """作用:返回 PAM4 电平数组与 {电平->索引} 映射。"""
    pam_levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=float)
    level_to_idx = {lev: i for i, lev in enumerate(pam_levels)}
    return pam_levels, level_to_idx


def pam4_idx_to_levels(idx: np.ndarray) -> np.ndarray:
    """作用:把类别索引 0..3 转回 PAM4 电平值。"""
    pam_levels, _ = pam4_levels_and_mapping()
    return pam_levels[idx.astype(int)]


def quantize_to_pam4_indices(x_levels: np.ndarray) -> np.ndarray:
    """
    作用:把连续电平输出量化到最近 PAM4 电平,输出类别索引 0..3。

    使用场景:
    - ridge 模式下我们做的是“电平回归”,pred 是连续值
    - 计算 SER/混淆矩阵时,需要转成类别索引
    """
    pam_levels, _ = pam4_levels_and_mapping()
    return np.argmin(np.abs(x_levels[:, None] - pam_levels[None, :]), axis=1).astype(int)


def try_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray | None:
    """
    作用:尽量计算混淆矩阵；若环境缺 sklearn 则返回 None(不让程序崩)。
    """
    try:
        from sklearn.metrics import confusion_matrix
        labels = list(range(num_classes))
        return confusion_matrix(y_true.astype(int), y_pred.astype(int), labels=labels)
    except Exception:
        return None


