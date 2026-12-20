# -*- coding: utf-8 -*-
"""命令行入口：inspect / budget。"""
import argparse
import json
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
        if info.attention == "MLA":
            c = info.raw_config
            print(
                f"  注意力: MLA ({info.num_attention_heads} 个 query 头, q_lora_rank={c.get('q_lora_rank')}, "
                f"kv_lora_rank={c.get('kv_lora_rank')}, qk_nope={c.get('qk_nope_head_dim')}, "
                f"qk_rope={c.get('qk_rope_head_dim')}, v_head={c.get('v_head_dim')})"
            )
        else:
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


def _weight_bytes_for_profile(info):
    if info.num_layers:
        return weight_bytes(info, info.dtype)
    if info.onnx:
        bmap = {"float16": 2, "float32": 4, "bfloat16": 2, "int8": 1, "uint8": 1, "int32": 4, "int64": 8, "bool": 1}
        total = 0.0
        for dt, cnt in info.onnx.get("init_params", {}).items():
            total += cnt * bmap.get(dt, 0)
        return total or None
    return None


def run_profile_job(
    info,
    onnx_path,
    provider="cpu",
    threads=0,
    prompt_len=24,
    decode_steps=8,
    warmup=1,
    with_ops=True,
    bandwidth=None,
    batch=1,
    decode_warmup=1,
):
    from .profile import profile_onnx

    result = profile_onnx(
        onnx_path,
        provider=provider,
        threads=threads,
        prompt_len=prompt_len,
        decode_steps=decode_steps,
        warmup=warmup,
        with_ops=with_ops,
        decode_warmup=decode_warmup,
    )
    wb = _weight_bytes_for_profile(info)
    if wb is not None and result.get("decode_avg_ms"):
        kv_dtype = result.get("kv_dtype")
        kv_tok = None
        if info.num_layers and kv_dtype:
            kv_tok = info.kv_bytes_per_token(kv_dtype) * batch
        bytes_read = wb * batch + (kv_tok or 0.0) * prompt_len
        eff_bw = bytes_read / (result["decode_avg_ms"] / 1000.0) / 1e9
        result["bytes_read_per_token"] = int(bytes_read)
        result["effective_bandwidth_gbps"] = round(eff_bw, 2)
        if bandwidth:
            result["bandwidth_utilization_pct"] = round(eff_bw / bandwidth * 100.0, 1)
    return result


def cmd_profile(args) -> int:
    from .profile import format_profile_text

    info = load_model(args.model, onnx_path=args.onnx)
    onnx_path = args.onnx or (info.onnx or {}).get("path")
    if not onnx_path or not os.path.isfile(onnx_path):
        print("找不到 ONNX 文件；请把 model 指向带 onnx 子目录的模型目录，或用 --onnx 指定。", file=sys.stderr)
        return 2

    result = run_profile_job(
        info,
        onnx_path,
        provider=args.provider,
        threads=args.threads,
        prompt_len=args.prompt_len,
        decode_steps=args.decode_steps,
        warmup=args.warmup,
        with_ops=not args.no_profile_ops,
        bandwidth=args.bandwidth,
        batch=args.batch,
        decode_warmup=args.decode_warmup,
    )
    print(f"模型: {info.name}")
    print(format_profile_text(result))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n已保存 JSON: {args.json_out}")
    return 0


def cmd_report(args) -> int:
    from .report import write_report

    info = load_model(args.model, onnx_path=args.onnx)
    onnx_path = args.onnx or (info.onnx or {}).get("path")
    out_dir = args.out_dir or os.path.join("reports", info.name or "model")

    profile_result = None
    if not args.skip_profile and onnx_path and os.path.isfile(onnx_path):
        profile_result = run_profile_job(
            info,
            onnx_path,
            provider=args.provider,
            threads=args.threads,
            prompt_len=args.prompt_len,
            decode_steps=args.decode_steps,
            warmup=args.warmup,
            with_ops=not args.no_profile_ops,
            bandwidth=args.bandwidth,
            batch=args.batch,
            decode_warmup=args.decode_warmup,
        )
    elif not args.skip_profile:
        print("提示：没找到 ONNX 文件，报告里不包含运行时实测。", file=sys.stderr)

    thread_scaling = None
    if args.threads_list and onnx_path and os.path.isfile(onnx_path):
        ts = [int(x) for x in args.threads_list.split(",") if x.strip()]
        thread_scaling = {"threads": ts, "prefill_seconds": [], "decode_avg_ms": []}
        for t in ts:
            r = run_profile_job(
                info,
                onnx_path,
                provider=args.provider,
                threads=t,
                prompt_len=args.prompt_len,
                decode_steps=args.decode_steps,
                warmup=args.warmup,
                with_ops=False,
                bandwidth=args.bandwidth,
                batch=args.batch,
                decode_warmup=args.decode_warmup,
            )
            thread_scaling["prefill_seconds"].append(r["prefill_seconds"])
            thread_scaling["decode_avg_ms"].append(r["decode_avg_ms"])
            print(f"线程 {t}: prefill {r['prefill_seconds']:.3f}s, decode {r['decode_avg_ms']:.1f} ms/token")

    md_path = write_report(
        info,
        out_dir,
        context=args.context,
        batch=args.batch,
        bandwidth_gbps=args.bandwidth,
        memory_gib=args.memory_gib,
        reserve_gib=args.reserve_gib,
        profile_result=profile_result,
        thread_scaling=thread_scaling,
    )
    print(f"报告: {md_path}")
    print(f"图片目录: {out_dir}")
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

    pp = sub.add_parser("profile", help="用 onnxruntime 实测 prefill/decode、算子耗时和有效带宽")
    pp.add_argument("model", help="HF 模型目录或 ONNX 文件")
    pp.add_argument("--onnx", default=None)
    pp.add_argument("--provider", default="cpu", choices=["cpu", "cuda", "dml"], help="onnxruntime 执行后端")
    pp.add_argument("--threads", type=int, default=0, help="intra_op_num_threads，0 表示用运行时默认")
    pp.add_argument("--prompt-len", type=int, default=24)
    pp.add_argument("--decode-steps", type=int, default=8)
    pp.add_argument("--warmup", type=int, default=1)
    pp.add_argument("--decode-warmup", type=int, default=1)
    pp.add_argument("--batch", type=int, default=1, help="仅用于内存读取量估算")
    pp.add_argument("--no-profile-ops", action="store_true", help="不采集算子级耗时（省一次模型加载）")
    pp.add_argument("--bandwidth", type=float, default=None, help="理论带宽 GB/s，用来算有效带宽占比")
    pp.add_argument("--json-out", default=None)
    pp.set_defaults(func=cmd_profile)

    pr = sub.add_parser("report", help="生成 Markdown 报告 + 图表（结构、预算、实测）")
    pr.add_argument("model", help="HF 模型目录")
    pr.add_argument("--onnx", default=None)
    pr.add_argument("--out-dir", default=None, help="输出目录，默认 reports/<模型名>")
    pr.add_argument("--context", type=int, default=4096)
    pr.add_argument("--batch", type=int, default=1)
    pr.add_argument("--bandwidth", type=float, default=360.0, help="理论带宽 GB/s，0 表示不估")
    pr.add_argument("--memory-gib", type=float, default=6.0, help="显存上限 GiB，0 表示不算")
    pr.add_argument("--reserve-gib", type=float, default=0.5)
    pr.add_argument("--provider", default="cpu", choices=["cpu", "cuda", "dml"])
    pr.add_argument("--threads", type=int, default=0)
    pr.add_argument("--threads-list", default=None, help="线程扩展性测试，如 1,2,4,8")
    pr.add_argument("--prompt-len", type=int, default=24)
    pr.add_argument("--decode-steps", type=int, default=8)
    pr.add_argument("--warmup", type=int, default=1)
    pr.add_argument("--decode-warmup", type=int, default=1)
    pr.add_argument("--no-profile-ops", action="store_true")
    pr.add_argument("--skip-profile", action="store_true", help="只出结构/预算，不跑 onnxruntime")
    pr.set_defaults(func=cmd_report)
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
