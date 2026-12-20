# -*- coding: utf-8 -*-
"""出图：参数分布、显存随上下文变化、profile 结果。"""
import os
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .budget import activation_dtype_for, activation_estimate, kv_cache_bytes, weight_bytes  # noqa: E402

PARAM_LABELS = {
    "embedding": "词嵌入",
    "lm_head": "lm_head",
    "attention": "注意力投影",
    "attention_bias": "注意力 bias",
    "mlp": "MLP / FFN",
    "norms": "Norm",
}


def _setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_param_breakdown(info, path: str) -> None:
    _setup()
    bd = {k: v for k, v in info.param_breakdown().items() if v > 0}
    labels = [PARAM_LABELS.get(k, k) for k in bd]
    values = list(bd.values())
    total = sum(values) or 1
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.barh(labels[::-1], [v / 1e8 for v in values[::-1]], color="#3b78b0")
    for bar, v in zip(bars, values[::-1]):
        ax.text(bar.get_width() + total / 1e8 * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v / 1e8:.2f} 亿 ({v / total * 100:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("参数量（亿）")
    ax.set_title(f"{info.name} 参数量分布（合计 {total / 1e8:.2f} 亿）")
    ax.set_xlim(0, max(v / 1e8 for v in values) * 1.35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_memory_vs_context(
    info,
    path: str,
    max_context: Optional[int] = None,
    bandwidth_gbps: Optional[float] = None,
) -> None:
    _setup()
    max_ctx = max_context or info.max_position_embeddings or 4096
    kv_dt = info.dtype if info.dtype in ("fp16", "fp32") else "fp16"
    # 坐标点：到 32768 左右取 17 个点
    n = 17
    ctxs = [int(max_ctx * i / (n - 1)) for i in range(n)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    colors = {"fp16": "#3b78b0", "int8": "#e08a2e", "int4": "#4a9d5f"}
    for dt in ("fp16", "int8", "int4"):
        totals = [
            (weight_bytes(info, dt) + kv_cache_bytes(info, c, 1, kv_dt) + activation_estimate(info, c, 1, activation_dtype_for(info, dt))) / 1024 ** 3
            for c in ctxs
        ]
        ax.plot([c / 1024 for c in ctxs], totals, label=dt, color=colors[dt])
    ax.set_xlabel("上下文长度（K token）")
    ax.set_ylabel("内存（GiB，batch=1）")
    ax.set_title("权重 + KV cache + 激活粗估 随上下文变化")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    if bandwidth_gbps:
        for dt in ("fp16", "int8", "int4"):
            tps = []
            for c in ctxs:
                read = weight_bytes(info, dt) + kv_cache_bytes(info, c, 1, kv_dt)
                tps.append(bandwidth_gbps * 1e9 / read)
            ax.plot([c / 1024 for c in ctxs], tps, label=dt, color=colors[dt])
        ax.set_xlabel("上下文长度（K token）")
        ax.set_ylabel("decode 带宽上限（token/s）")
        ax.set_title(f"decode 理论带宽上限（{bandwidth_gbps:g} GB/s，KV {kv_dt}）")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "传入 --bandwidth 后显示\ndecode 带宽上限", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profile(result: Dict[str, Any], path: str) -> None:
    _setup()
    ops = result.get("ops") or []
    decode_ms = result.get("decode_ms") or []
    has_ops = bool(ops)
    fig, axes = plt.subplots(1, 2 if has_ops else 1, figsize=(11 if has_ops else 6, 4.3))
    if not has_ops:
        axes = [axes]
    ax = axes[0]
    if decode_ms:
        x = list(range(1, len(decode_ms) + 1))
        ax.plot(x, decode_ms, marker="o", color="#3b78b0")
        ax.set_xlabel("decode step")
        ax.set_ylabel("ms / token")
        ax.set_xticks(x)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "无 decode 数据", ha="center", va="center", transform=ax.transAxes)
    title = f"prefill {result.get('prompt_len')} token: {result.get('prefill_seconds')} s"
    if decode_ms:
        title += f"    decode 平均 {result.get('decode_avg_ms')} ms/token"
    ax.set_title(title, fontsize=10)
    if has_ops:
        ax = axes[1]
        top = ops[:10][::-1]
        names = [r["op"] for r in top]
        vals = [r["total_us"] / 1000.0 for r in top]
        total = sum(r["total_us"] for r in ops) or 1.0
        bars = ax.barh(names, vals, color="#e08a2e")
        for bar, r in zip(bars, top):
            ax.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{r['total_us'] / total * 100:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("总耗时（ms）")
        ax.set_title("算子耗时 top 10（prefill + 一次 decode）", fontsize=10)
        ax.set_xlim(0, max(vals) * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_thread_scaling(thread_scaling: Dict[str, Any], path: str) -> None:
    """thread_scaling: {"threads": [...], "prefill_seconds": [...], "decode_avg_ms": [...]}"""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ts = thread_scaling["threads"]
    axes[0].plot(ts, [x * 1000 for x in thread_scaling["prefill_seconds"]], marker="o", color="#3b78b0")
    axes[0].set_xlabel("线程数")
    axes[0].set_ylabel("prefill (ms)")
    axes[0].set_title("prefill vs 线程数")
    axes[0].grid(alpha=0.3)
    axes[1].plot(ts, thread_scaling["decode_avg_ms"], marker="o", color="#e08a2e")
    axes[1].set_xlabel("线程数")
    axes[1].set_ylabel("decode (ms/token)")
    axes[1].set_title("decode vs 线程数")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
