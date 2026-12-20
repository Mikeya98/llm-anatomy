# -*- coding: utf-8 -*-
"""显存/内存预算与吞吐估算。"""
from typing import Dict, List, Optional

from .model_info import DTYPE_BYTES, ModelInfo, normalize_dtype

GIB = 1024 ** 3
# 激活粗估系数：按 hidden 缓冲的 6 倍算（norm/residual/qkv 投影/MLP 中间结果），
# 不包含 attention 分数矩阵（实际推理库多用融合 attention，不会真的展开 n*n），
# 也不含框架自身的常驻开销。
ACTIVATION_FACTOR = 6.0

QUANT_ROWS = ["fp32", "fp16", "int8", "int4"]


def _dtype_bytes(dtype: str) -> float:
    dt = normalize_dtype(dtype)
    if dt not in DTYPE_BYTES:
        raise ValueError(f"不认识的 dtype: {dtype}")
    return DTYPE_BYTES[dt]


def weight_bytes(info: ModelInfo, dtype: Optional[str] = None, params: Optional[int] = None) -> float:
    dt = normalize_dtype(dtype or info.dtype)
    p = params if params is not None else info.total_params()
    return float(p) * _dtype_bytes(dt)


def kv_cache_bytes(info: ModelInfo, context: int, batch: int = 1, kv_dtype: Optional[str] = None) -> float:
    return info.kv_bytes_per_token(kv_dtype) * context * batch


def activation_estimate(info: ModelInfo, context: int, batch: int = 1, dtype: Optional[str] = None) -> float:
    dt = normalize_dtype(dtype or info.dtype)
    return float(batch) * context * info.hidden_size * _dtype_bytes(dt) * ACTIVATION_FACTOR


def activation_dtype_for(info: ModelInfo, dtype: str) -> str:
    """量化权重通常仍用 fp16/fp32 做计算，激活按模型实际 dtype 估。"""
    dt = normalize_dtype(dtype)
    model_dt = normalize_dtype(info.dtype)
    if dt in ("int8", "uint8", "int4", "uint4") and model_dt in ("fp16", "bf16", "fp32"):
        return model_dt
    return dt


def memory_breakdown(
    info: ModelInfo,
    dtype: str,
    context: int,
    batch: int = 1,
    kv_dtype: Optional[str] = None,
) -> Dict[str, float]:
    w = weight_bytes(info, dtype)
    kv_dt = kv_dtype or info.dtype
    kv = kv_cache_bytes(info, context, batch, kv_dt)
    act = activation_estimate(info, context, batch, activation_dtype_for(info, dtype))
    return {"weights": w, "kv_cache": kv, "activation": act, "total": w + kv + act}


def memory_table(
    info: ModelInfo,
    context: int,
    batch: int = 1,
    kv_dtype: Optional[str] = None,
) -> List[Dict[str, float]]:
    rows = []
    for dt in QUANT_ROWS:
        mb = memory_breakdown(info, dt, context, batch, kv_dtype)
        row = {"dtype": dt}
        row.update(mb)
        rows.append(row)
    return rows


def decode_throughput_bound(
    info: ModelInfo,
    dtype: str,
    context: int,
    bandwidth_gbps: float,
    batch: int = 1,
    kv_dtype: Optional[str] = None,
) -> float:
    """decode 阶段的带宽上限（token/s）：每生成一个 token 至少读一遍权重和当前 KV cache。"""
    bw_bytes = bandwidth_gbps * 1e9
    read = weight_bytes(info, dtype) + kv_cache_bytes(info, context, batch, kv_dtype or dtype)
    return bw_bytes / read if read > 0 else 0.0


def max_context_fit(
    info: ModelInfo,
    dtype: str,
    memory_gib: float,
    batch: int = 1,
    reserve_gib: float = 0.0,
    kv_dtype: Optional[str] = None,
) -> int:
    """给定内存上限，估算权重之外还能放下多少上下文（token 数）。"""
    avail = memory_gib * GIB - reserve_gib * GIB - weight_bytes(info, dtype)
    if avail <= 0:
        return 0
    per_token = (
        info.kv_bytes_per_token(kv_dtype or dtype) * batch
        + info.hidden_size * _dtype_bytes(dtype) * ACTIVATION_FACTOR * batch
    )
    if per_token <= 0:
        return 0
    return int(avail // per_token)
