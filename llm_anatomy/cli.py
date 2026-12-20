# -*- coding: utf-8 -*-
"""命令行入口：inspect / budget。"""
import argparse
import os
import sys

from . import __version__
from .budget import (
    decode_throughput_bound,
    max_context_fit,
    memory_table,
    weight_bytes,
)
from .loaders import fmt_bytes, load_model
from .model_info import DTYPE_BYTES


def _fmt(n) -> str:
    return f"{n:,}"


def cmd_inspect(args) -> int:
    info = load_model(args.model, onnx_path=args.onnx)

    print(f"模型: {info.name}")
    if info.source == "hf":
        arch = info.architectures[0] if info.architectures else info.model_type
        print(f"  来源: HF config  ({arch})")
        print(f"  架构: {info.model_type}    层数: {info.num_layers}    hidden: {info.hidden_size}    中间维: {info.intermediate_size}    词表: {info.vocab_size}")
        print(f"  注意力: {info.attention} ({info.num_attention_heads} query 头 / {info.num_kv_heads} KV 头, head_dim {info.head_dim})")
        extra = []
        if info.sliding_window:
            extra.append(f"sliding_window={info.sliding_window}")
        if info.rope_theta is not None:
            extra.append(f"rope_theta={info.rope_theta:g}")
        print(f"  上下文: {info.max_position_embeddings}    " + "    ".join(extra))
        print(f"  dtype: {info.dtype}    tie_word_embeddings: {info.tie_word_embeddings}    qkv bias: {info.attention_bias}")
        if info.moe:
            m = info.moe
            print(
                f"  MoE: {m['num_experts']} 个专家, 每 token 激活 {m['num_experts_per_tok']} 个, "
                f"专家中间维 {m['moe_intermediate_size']}, 共享专家 {m.get('n_shared_experts', 0)}, "
                f"前 {m.get('first_k_dense_replace', 0)} 层为 dense"
            )

        breakdown = info.param_breakdown()
        total = sum(breakdown.values())
        print(f"\n  参数量（按 config 估算）: {_fmt(total)}  ({total / 1e8:.2f} 亿)")
        labels = {
            "embedding": "词嵌入",
            "lm_head": "输出层 lm_head",
            "attention": "注意力投影",
            "attention_bias": "注意力 bias",
            "mlp": "MLP / FFN",
            "norms": "RMSNorm / LayerNorm",
        }
        for k, v in breakdown.items():
            if k == "lm_head" and v == 0:
                continue
            pct = v / total * 100 if total else 0
            print(f"    {labels.get(k, k):16s} {v:>15,}  {pct:5.1f}%")
        if info.tie_word_embeddings:
            print("    （tie_word_embeddings=true，lm_head 与词嵌入共用权重）")
        active = info.active_params_per_token()
        if active:
            print(f"  每 token 实际激活参数量（估算）: {_fmt(active)}  ({active / 1e8:.2f} 亿)")

        kv_dim = info.kv_cache_dim_per_token()
        print(f"\n  KV cache 每层每 token: {kv_dim} 个数（{info.num_layers} 层合计 {kv_dim * info.num_layers:,} 个数）")
        for dt in ("fp32", "fp16"):
            print(f"    {dt}: {fmt_bytes(info.kv_bytes_per_token(dt))}/token")
        for note in info.notes:
            print(f"  注意: {note}")

    if info.onnx:
        o = info.onnx
        print(f"\nONNX 图: {o['path']}  ({fmt_bytes(o['onnx_size'])})")
        for path, size in o.get("extra_files", []):
            print(f"  外部权重: {os.path.basename(path)}  ({fmt_bytes(size)})")
        print(
            f"  节点: {o['nodes']}    输入: {o['input_count']}    输出: {o['output_count']}    "
            f"KV cache 输入: {o['kv_inputs']}    输出: {o['kv_outputs']}"
        )
        if o.get("kv_shape"):
            print(f"  KV cache 张量形状: {o['kv_shape']}")
        init_parts = []
        for dt, cnt in sorted(o["init_params"].items(), key=lambda kv: -kv[1]):
            init_parts.append(f"{dt} {_fmt(cnt)} ({o['init_count'][dt]} 个张量)")
        print("  initializer 参数量: " + "，".join(init_parts))
        if info.source == "hf" and info.num_layers:
            total = info.total_params()
            float_params = sum(
                cnt for dt, cnt in o["init_params"].items()
                if dt in ("float16", "float32", "bfloat16")
            )
            diff = float_params - total
            print(f"  浮点 initializer 与 config 估算差值: {diff:+,}（导出固化的 RoPE 表、偏置等）")
        print("  算子 top {}:".format(len(o["ops"])))
        for op, cnt in o["ops"]:
            print(f"    {op:18s} {cnt}")
    return 0


def cmd_budget(args) -> int:
    info = load_model(args.model)
    if not info.num_layers:
        print("这个输入没有 config，无法做内存预算；请指向 HF 模型目录。", file=sys.stderr)
        return 2

    params = info.total_params()
    print(f"模型: {info.name}    {info.attention}, {info.num_layers} 层, hidden {info.hidden_size}, 参数 {params / 1e8:.2f} 亿")
    print(f"场景: 上下文 {args.context}  token    batch {args.batch}    KV cache dtype {args.kv_dtype or info.dtype}")
    print()

    header = f"{'权重类型':8s} {'权重':>11s} {'KV cache':>11s} {'激活(粗估)':>11s} {'合计':>11s}"
    print(header)
    print("-" * len(header))
    rows = memory_table(info, args.context, args.batch, args.kv_dtype)
    for row in rows:
        print(
            f"{row['dtype']:8s} {fmt_bytes(row['weights']):>11s} {fmt_bytes(row['kv_cache']):>11s} "
            f"{fmt_bytes(row['activation']):>11s} {fmt_bytes(row['total']):>11s}"
        )

    kv_dt = args.kv_dtype or info.dtype
    kv_per_tok = info.kv_bytes_per_token(kv_dt)
    print(f"\nKV cache: {fmt_bytes(kv_per_tok)}/token (按 {kv_dt})，{args.context} token 单条为 {fmt_bytes(kv_per_tok * args.context)}")
    print("激活为粗估（按 hidden 缓冲 6 倍算，不含 attention 分数矩阵和框架常驻开销）")

    if args.bandwidth:
        print()
        for dt in ("fp16", "int8", "int4"):
            if dt not in DTYPE_BYTES:
                continue
            tps = decode_throughput_bound(info, dt, args.context, args.bandwidth, args.batch, kv_dtype=kv_dt)
            print(f"带宽 {args.bandwidth:g} GB/s，{dt} 权重，上下文 {args.context}: decode 带宽上限约 {tps:.1f} token/s")

    if args.memory_gib:
        print()
        for dt in ("fp32", "fp16", "int8", "int4"):
            ctx = max_context_fit(info, dt, args.memory_gib, args.batch, args.reserve_gib, kv_dtype=kv_dt)
            if info.max_position_embeddings:
                ctx = min(ctx, info.max_position_embeddings)
            w = weight_bytes(info, dt)
            print(
                f"{args.memory_gib:g} GiB 总内存（预留 {args.reserve_gib:g} GiB），{dt} 权重 {fmt_bytes(w)}："
                f"剩余约可放上下文 {ctx:,} token"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-anatomy", description="大模型结构解析与运行资源分析")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="看模型结构 / 参数量 / ONNX 图")
    pi.add_argument("model", help="HF 模型目录或 ONNX 文件")
    pi.add_argument("--onnx", default=None, help="指定 ONNX 文件（默认自动查找目录里的 onnx/*.onnx）")
    pi.set_defaults(func=cmd_inspect)

    pb = sub.add_parser("budget", help="算权重 / KV cache / 激活内存和带宽上限")
    pb.add_argument("model", help="HF 模型目录")
    pb.add_argument("--context", type=int, default=4096)
    pb.add_argument("--batch", type=int, default=1)
    pb.add_argument("--kv-dtype", default=None, help="KV cache 精度（默认用模型 dtype）")
    pb.add_argument("--bandwidth", type=float, default=None, help="内存带宽 GB/s，用来估算 decode 上限")
    pb.add_argument("--memory-gib", type=float, default=None, help="显存/内存上限 GiB")
    pb.add_argument("--reserve-gib", type=float, default=0.5, help="预留的框架/系统开销 GiB")
    pb.set_defaults(func=cmd_budget)
    return p


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
