# -*- coding: utf-8 -*-
"""把 inspect / budget / profile 的结果汇总成 Markdown 报告和图表。"""
import os
import time
from typing import Any, Dict, List, Optional

from .budget import (
    decode_throughput_bound,
    kv_cache_bytes,
    max_context_fit,
    memory_table,
    weight_bytes,
)
from .loaders import fmt_bytes
from .model_info import DTYPE_BYTES, ModelInfo
from . import viz

PARAM_LABELS = {
    "embedding": "词嵌入",
    "lm_head": "输出头 lm_head",
    "attention": "注意力投影",
    "attention_bias": "注意力 bias",
    "mlp": "MLP / FFN",
    "norms": "Norm",
}


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _pct(v: float, total: float) -> str:
    return f"{v / total * 100:.1f}%" if total else "0.0%"


def build_report_markdown(
    info: ModelInfo,
    context: int = 4096,
    batch: int = 1,
    bandwidth_gbps: Optional[float] = 360.0,
    memory_gib: Optional[float] = 6.0,
    reserve_gib: float = 0.5,
    profile_result: Optional[Dict[str, Any]] = None,
    thread_scaling: Optional[Dict[str, Any]] = None,
    images: Optional[Dict[str, str]] = None,
) -> str:
    images = images or {}
    lines: List[str] = []
    title = f"# {info.name} 模型分析报告"
    if info.onnx:
        title += f"（{os.path.basename(info.onnx['path'])}）"
    lines.append(title)
    lines.append("")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"模型：`{info.name}`（{info.model_type} / {info.attention} / {info.num_layers} 层）")
    lines.append("")

    # ---------- 结构 ----------
    lines.append("## 结构")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 架构 | {info.model_type} |")
    lines.append(f"| 层数 | {info.num_layers} |")
    lines.append(f"| hidden size | {info.hidden_size} |")
    lines.append(f"| 中间维 | {info.intermediate_size} |")
    lines.append(f"| 词表 | {_fmt_int(info.vocab_size)} |")
    if info.attention == "MLA":
        c = info.raw_config
        lines.append(
            f"| 注意力 | MLA：{info.num_attention_heads} 个 query 头，q_lora_rank={c.get('q_lora_rank')}，"
            f"kv_lora_rank={c.get('kv_lora_rank')}，qk_nope={c.get('qk_nope_head_dim')}，"
            f"qk_rope={c.get('qk_rope_head_dim')}，v_head={c.get('v_head_dim')} |"
        )
    else:
        lines.append(
            f"| 注意力 | {info.attention}：{info.num_attention_heads} 个 query 头 / {info.num_kv_heads} 个 KV 头 / head_dim {info.head_dim} |"
        )
    lines.append(f"| 最大上下文 | {_fmt_int(info.max_position_embeddings)} |")
    lines.append(f"| RoPE theta | {info.rope_theta} |")
    lines.append(f"| tie_word_embeddings | {info.tie_word_embeddings} |")
    lines.append(f"| qkv bias | {info.attention_bias} |")
    if info.moe:
        m = info.moe
        lines.append(
            f"| MoE | {m['num_experts']} 专家，每 token 激活 {m['num_experts_per_tok']} 个，"
            f"专家中间维 {m['moe_intermediate_size']} |"
        )
    lines.append("")

    bd = info.param_breakdown()
    total = sum(bd.values())
    lines.append(f"### 参数量（config 估算）：{_fmt_int(total)}（{total / 1e8:.2f} 亿）")
    lines.append("")
    lines.append("| 成分 | 参数量 | 占比 |")
    lines.append("|---|---:|---:|")
    for k, v in bd.items():
        if k == "lm_head" and v == 0:
            continue
        lines.append(f"| {PARAM_LABELS.get(k, k)} | {_fmt_int(v)} | {_pct(v, total)} |")
    lines.append("")
    if info.tie_word_embeddings:
        lines.append("`tie_word_embeddings=true`，lm_head 与词嵌入共用权重。")
        lines.append("")
    active = info.active_params_per_token()
    if active:
        lines.append(f"MoE 每 token 实际激活约 {_fmt_int(active)}（{active / 1e8:.2f} 亿）。")
        lines.append("")
    if "param_breakdown" in images:
        lines.append(f"![参数分布]({images['param_breakdown']})")
        lines.append("")

    # KV cache
    kv_dim = info.kv_cache_dim_per_token()
    lines.append("### KV cache")
    lines.append("")
    lines.append(
        f"每层每 token：{kv_dim} 个数（{info.num_layers} 层合计 {_fmt_int(kv_dim * info.num_layers)} 个数）。"
    )
    lines.append("")
    lines.append(f"- fp32：{fmt_bytes(info.kv_bytes_per_token('fp32'))}/token")
    lines.append(f"- fp16：{fmt_bytes(info.kv_bytes_per_token('fp16'))}/token")
    if info.attention in ("GQA", "MQA"):
        mha_dim = 2 * info.num_attention_heads * info.head_dim
        ratio = mha_dim / kv_dim if kv_dim else 0
        lines.append(
            f"- 如果按 {info.num_attention_heads} 个 KV 头存（普通 MHA），每 token 是 "
            f"{fmt_bytes(info.kv_bytes_per_token('fp16') * ratio)}（fp16），现在缩小到 1/{ratio:.0f}"
        )
    lines.append("")

    if info.onnx:
        o = info.onnx
        lines.append("### ONNX 图")
        lines.append("")
        lines.append(f"- 文件：`{o['path']}`（{fmt_bytes(o['onnx_size'])}）")
        for p, sz in o.get("extra_files", []):
            lines.append(f"- 外部权重：`{os.path.basename(p)}`（{fmt_bytes(sz)}）")
        lines.append(
            f"- 节点 {o['nodes']}，输入 {o['input_count']}，输出 {o['output_count']}，"
            f"KV cache 输入 {o['kv_inputs']} / 输出 {o['kv_outputs']}，形状 {o.get('kv_shape')}"
        )
        init_parts = [
            f"{dt} {_fmt_int(cnt)}（{o['init_count'][dt]} 个张量）"
            for dt, cnt in sorted(o["init_params"].items(), key=lambda kv: -kv[1])
        ]
        lines.append("- initializer 参数：" + "，".join(init_parts))
        lines.append("")
        lines.append("| 算子 | 数量 |")
        lines.append("|---|---:|")
        for op, cnt in o["ops"]:
            lines.append(f"| {op} | {cnt} |")
        lines.append("")

    # ---------- 内存预算 ----------
    lines.append("## 内存预算")
    lines.append("")
    kv_dt = info.dtype if info.dtype in ("fp16", "fp32") else "fp16"
    lines.append(f"上下文 {context} token，batch {batch}，KV cache 按 {kv_dt}，激活为按 hidden 缓冲 6 倍的粗估。")
    lines.append("")
    lines.append("| 权重类型 | 权重 | KV cache | 激活（粗估） | 合计 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in memory_table(info, context, batch, kv_dt):
        lines.append(
            f"| {row['dtype']} | {fmt_bytes(row['weights'])} | {fmt_bytes(row['kv_cache'])} | "
            f"{fmt_bytes(row['activation'])} | {fmt_bytes(row['total'])} |"
        )
    lines.append("")
    if "memory_context" in images:
        lines.append(f"![显存随上下文变化]({images['memory_context']})")
        lines.append("")
    if bandwidth_gbps:
        lines.append(f"### decode 带宽上限（按 {bandwidth_gbps:g} GB/s）")
        lines.append("")
        lines.append("| 权重类型 | 每 token 读取 | 理论上限 |")
        lines.append("|---|---:|---:|")
        for dt in ("fp16", "int8", "int4"):
            read = weight_bytes(info, dt) + kv_cache_bytes(info, context, batch, kv_dt)
            tps = decode_throughput_bound(info, dt, context, bandwidth_gbps, batch, kv_dtype=kv_dt)
            lines.append(f"| {dt} | {fmt_bytes(read)} | {tps:.1f} token/s |")
        lines.append("")
    if memory_gib:
        lines.append(f"### {memory_gib:g} GiB 内存能放多长上下文（预留 {reserve_gib:g} GiB）")
        lines.append("")
        lines.append("| 权重类型 | 权重 | 剩余可放上下文 |")
        lines.append("|---|---:|---:|")
        for dt in ("fp32", "fp16", "int8", "int4"):
            w = weight_bytes(info, dt)
            ctx = max_context_fit(info, dt, memory_gib, batch, reserve_gib, kv_dtype=kv_dt)
            if info.max_position_embeddings:
                ctx = min(ctx, info.max_position_embeddings)
            lines.append(f"| {dt} | {fmt_bytes(w)} | {ctx:,} token |")
        lines.append("")

    # ---------- 运行时实测 ----------
    if profile_result:
        r = profile_result
        lines.append("## 运行时实测（onnxruntime）")
        lines.append("")
        lines.append(f"- Provider：{', '.join(r.get('provider_actual', []))}，线程数：{r.get('threads') or '默认'}")
        lines.append(f"- 会话加载：{r.get('load_seconds')} s")
        lines.append(
            f"- prefill {r.get('prompt_len')} token：{r.get('prefill_seconds')} s（{r.get('prefill_tps')} token/s）"
        )
        if r.get("decode_ms"):
            lines.append(
                f"- decode：平均 {r.get('decode_avg_ms')} ms/token（中位 {r.get('decode_median_ms')}，"
                f"最快 {min(r['decode_ms'])}，最慢 {max(r['decode_ms'])}），{r.get('decode_tps')} token/s"
            )
        if r.get("effective_bandwidth_gbps") is not None:
            s = (
                f"- 每 token 读取 {fmt_bytes(r['bytes_read_per_token'])}（权重 + 当前 KV cache），"
                f"有效带宽 {r['effective_bandwidth_gbps']} GB/s"
            )
            if r.get("bandwidth_utilization_pct") is not None:
                s += f"，约为理论带宽的 {r['bandwidth_utilization_pct']}%"
            lines.append(s)
        lines.append("")
        if r.get("ops"):
            total_us = sum(x["total_us"] for x in r["ops"]) or 1
            lines.append("| 算子 | 耗时 (ms) | 占比 | 次数 |")
            lines.append("|---|---:|---:|---:|")
            for x in r["ops"][:12]:
                lines.append(
                    f"| {x['op']} | {x['total_us'] / 1000:.1f} | {x['total_us'] / total_us * 100:.1f}% | {x['count']} |"
                )
            lines.append("")
        if "profile" in images:
            lines.append(f"![profile]({images['profile']})")
            lines.append("")

    if thread_scaling:
        lines.append("### 线程数对比")
        lines.append("")
        lines.append("| 线程数 | prefill (s) | decode (ms/token) |")
        lines.append("|---:|---:|---:|")
        for t, p, d in zip(
            thread_scaling["threads"],
            thread_scaling["prefill_seconds"],
            thread_scaling["decode_avg_ms"],
        ):
            lines.append(f"| {t} | {p:.3f} | {d:.1f} |")
        lines.append("")
        if "thread_scaling" in images:
            lines.append(f"![线程数对比]({images['thread_scaling']})")
            lines.append("")

    lines.append("## 口径说明")
    lines.append("")
    lines.append("- 参数量按 config 公式估算，ONNX 里的实际 initializer 数会包含导出时固化的 RoPE 表等。")
    lines.append("- 激活为粗估，不含 attention 分数矩阵和框架常驻开销。")
    lines.append("- 带宽上限 = 理论带宽 ÷ 每 token 至少读取的字节数，实测一般低于它。")
    lines.append("")
    return "\n".join(lines)


def write_report(
    info: ModelInfo,
    out_dir: str,
    context: int = 4096,
    batch: int = 1,
    bandwidth_gbps: Optional[float] = 360.0,
    memory_gib: Optional[float] = 6.0,
    reserve_gib: float = 0.5,
    profile_result: Optional[Dict[str, Any]] = None,
    thread_scaling: Optional[Dict[str, Any]] = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    images: Dict[str, str] = {}
    p = os.path.join(out_dir, "param_breakdown.png")
    viz.plot_param_breakdown(info, p)
    images["param_breakdown"] = os.path.basename(p)
    p = os.path.join(out_dir, "memory_context.png")
    viz.plot_memory_vs_context(info, p, max_context=info.max_position_embeddings, bandwidth_gbps=bandwidth_gbps)
    images["memory_context"] = os.path.basename(p)
    if profile_result:
        p = os.path.join(out_dir, "profile.png")
        viz.plot_profile(profile_result, p)
        images["profile"] = os.path.basename(p)
    if thread_scaling:
        p = os.path.join(out_dir, "thread_scaling.png")
        viz.plot_thread_scaling(thread_scaling, p)
        images["thread_scaling"] = os.path.basename(p)
    md = build_report_markdown(
        info,
        context=context,
        batch=batch,
        bandwidth_gbps=bandwidth_gbps,
        memory_gib=memory_gib,
        reserve_gib=reserve_gib,
        profile_result=profile_result,
        thread_scaling=thread_scaling,
        images=images,
    )
    md_path = os.path.join(out_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    return md_path
