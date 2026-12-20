# -*- coding: utf-8 -*-
"""用 onnxruntime 实测 ONNX 模型的 prefill / decode 耗时和算子耗时。"""
import collections
import json
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ORT_TYPE_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(bfloat16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}

PROVIDER_MAP = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
}

TYPE_TO_DTYPE = {
    "tensor(float)": "fp32",
    "tensor(float16)": "fp16",
    "tensor(bfloat16)": "bf16",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
}


def _np_dtype(type_str: str):
    return ORT_TYPE_TO_NP.get(type_str, np.float32)


def _past_zero_shape(shape: List[Any]) -> List[int]:
    """把 past_key_values 的形状改成空 cache（序列维 0）。"""
    dims: List[int] = []
    for i, d in enumerate(shape):
        if isinstance(d, (int, np.integer)):
            dims.append(int(d))
        else:
            dims.append(1)
    if len(dims) == 4:
        dims[0] = 1          # batch
        dims[2] = 0          # past_sequence_length
    elif len(dims) == 3:
        # 少见布局，按 [batch, heads, seq] 处理
        dims[0] = 1
        dims[-1] = 0
    else:
        raise ValueError(f"不认识的 past_key_values 形状: {shape}")
    return dims


class OnnxRunner:
    def __init__(self, onnx_path: str, provider: str = "cpu", threads: int = 0, enable_profiling: bool = False,
                 profile_prefix: str = "llm_anatomy_profile"):
        import onnxruntime as ort

        providers = PROVIDER_MAP.get(provider.lower())
        if providers is None:
            raise ValueError(f"不支持的 provider: {provider}")
        available = ort.get_available_providers()
        if providers[0] not in available:
            raise RuntimeError(
                f"onnxruntime 没有 {providers[0]}，当前可用: {', '.join(available)}。"
                f"（CPU 版onnxruntime 不含 GPU provider）"
            )
        so = ort.SessionOptions()
        if threads and int(threads) > 0:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        self.provider_arg = provider
        self.threads = int(threads or 0)
        self.profiling = False
        prof_file_prefix = None
        if enable_profiling:
            so.enable_profiling = True
            prof_file_prefix = profile_prefix
            so.profile_file_prefix = profile_prefix
            self.profiling = True
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        self.load_seconds = time.perf_counter() - t0
        self.actual_providers = self.sess.get_providers()

        self.input_metas = [
            {"name": i.name, "shape": list(i.shape), "type": i.type}
            for i in self.sess.get_inputs()
        ]
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.input_names = [m["name"] for m in self.input_metas]
        self.kv_past_names = sorted(n for n in self.input_names if n.startswith("past_key_values"))
        self.past_to_present: Dict[str, str] = {}
        for past in self.kv_past_names:
            cand = past.replace("past_key_values", "present", 1)
            if cand in self.output_names:
                self.past_to_present[past] = cand
        self.has_kv = bool(self.kv_past_names) and len(self.past_to_present) == len(self.kv_past_names)
        self.logits_name = self._find_logits_name()

    def _meta(self, name: str) -> Dict[str, Any]:
        for m in self.input_metas:
            if m["name"] == name:
                return m
        raise KeyError(name)

    def _find_logits_name(self) -> Optional[str]:
        if "logits" in self.output_names:
            return "logits"
        # 找最后一维是词表大小的输出
        for o in self.sess.get_outputs():
            if o.name.startswith("present"):
                continue
            shape = list(o.shape)
            if shape and isinstance(shape[-1], int) and shape[-1] >= 1000:
                return o.name
        return None

    def kv_dtype(self) -> Optional[str]:
        if not self.kv_past_names:
            return None
        return TYPE_TO_DTYPE.get(self._meta(self.kv_past_names[0])["type"])

    def build_prefill_feeds(self, prompt_len: int) -> Tuple[List[str], List[np.ndarray], np.ndarray]:
        ids = (np.arange(prompt_len, dtype=np.int64) % 1000 + 1).reshape(1, -1)
        feeds: List[np.ndarray] = []
        for m in self.input_metas:
            name, shape, typ = m["name"], m["shape"], m["type"]
            dt = _np_dtype(typ)
            if name == "input_ids":
                arr = ids.astype(dt)
            elif name == "attention_mask":
                arr = np.ones((1, prompt_len), dtype=dt)
            elif name == "position_ids":
                arr = np.arange(prompt_len, dtype=dt).reshape(1, -1)
            elif name.startswith("past_key_values"):
                arr = np.zeros(_past_zero_shape(shape), dtype=dt)
            elif name == "token_type_ids":
                arr = np.zeros((1, prompt_len), dtype=dt)
            else:
                # 兜底：按 rank 猜一个零张量
                rank = len(shape) if shape else 2
                if rank == 2:
                    arr = np.zeros((1, prompt_len), dtype=dt)
                elif rank == 1:
                    arr = np.zeros((1,), dtype=dt)
                else:
                    dims = [1 if not isinstance(d, (int, np.integer)) else int(d) for d in shape]
                    arr = np.zeros(dims, dtype=dt)
            feeds.append(arr)
        return self.input_names, feeds, ids

    def build_decode_feeds(self, next_id: int, past_len: int, outputs: List[np.ndarray]) -> List[np.ndarray]:
        out_map = dict(zip(self.output_names, outputs))
        feeds: List[np.ndarray] = []
        for m in self.input_metas:
            name, typ = m["name"], m["type"]
            dt = _np_dtype(typ)
            if name == "input_ids":
                arr = np.array([[next_id]], dtype=dt)
            elif name == "attention_mask":
                arr = np.ones((1, past_len + 1), dtype=dt)
            elif name == "position_ids":
                arr = np.array([[past_len]], dtype=dt)
            elif name in self.past_to_present:
                arr = out_map[self.past_to_present[name]]
            elif name == "token_type_ids":
                arr = np.zeros((1, past_len + 1), dtype=dt)
            else:
                raise RuntimeError(f"decode 阶段不知道怎么构造输入: {name}")
            feeds.append(arr)
        return feeds

    def pick_next_id(self, outputs: List[np.ndarray]) -> int:
        out_map = dict(zip(self.output_names, outputs))
        if self.logits_name and self.logits_name in out_map:
            logits = out_map[self.logits_name]
            last = logits.reshape(-1, logits.shape[-1])[-1]
            return int(np.argmax(last))
        return int((self.last_id + 1) % 100000)


def parse_ort_profile(profile_path: str, top_n: int = 15) -> List[Dict[str, Any]]:
    with open(profile_path, "r", encoding="utf-8") as f:
        events = json.load(f)
    agg: Dict[str, Dict[str, Any]] = collections.defaultdict(
        lambda: {"op": "", "total_us": 0.0, "count": 0, "provider": ""}
    )
    for e in events:
        if e.get("cat") != "Node":
            continue
        args = e.get("args") or {}
        op = args.get("op_name") or str(e.get("name", "?")).rsplit("_", 1)[0]
        rec = agg[op]
        rec["op"] = op
        rec["total_us"] += float(e.get("dur", 0) or 0)
        rec["count"] += 1
        if args.get("provider"):
            rec["provider"] = args["provider"]
    rows = sorted(agg.values(), key=lambda r: -r["total_us"])[:top_n]
    return rows


def profile_onnx(
    onnx_path: str,
    provider: str = "cpu",
    threads: int = 0,
    prompt_len: int = 24,
    decode_steps: int = 8,
    warmup: int = 1,
    with_ops: bool = True,
    weight_bytes: Optional[float] = None,
    kv_bytes_per_token: Optional[float] = None,
    bandwidth_gbps: Optional[float] = None,
    decode_warmup: int = 1,
) -> Dict[str, Any]:
    runner = OnnxRunner(onnx_path, provider=provider, threads=threads)
    if not runner.has_kv:
        raise RuntimeError("这个 ONNX 模型没有显式 past_key_values/present 输入输出，无法做带 KV cache 的 prefill/decode 测量")

    input_names, feeds, ids = runner.build_prefill_feeds(prompt_len)
    feed_dict = dict(zip(input_names, feeds))

    for _ in range(max(0, warmup)):
        outs = runner.sess.run(None, feed_dict)

    t0 = time.perf_counter()
    outs = runner.sess.run(None, feed_dict)
    prefill_s = time.perf_counter() - t0

    next_id = runner.pick_next_id(outs)
    past_len = prompt_len
    runner.last_id = next_id
    # decode 预热：第一次 decode 往往包含运行时首次分配/编译开销，不计时
    for _ in range(max(0, decode_warmup)):
        dfeeds = runner.build_decode_feeds(next_id, past_len, outs)
        outs = runner.sess.run(None, dict(zip(input_names, dfeeds)))
        next_id = runner.pick_next_id(outs)
        runner.last_id = next_id
        past_len += 1

    decode_s: List[float] = []
    for _ in range(max(0, decode_steps)):
        dfeeds = runner.build_decode_feeds(next_id, past_len, outs)
        ddict = dict(zip(input_names, dfeeds))
        t0 = time.perf_counter()
        outs = runner.sess.run(None, ddict)
        dt = time.perf_counter() - t0
        decode_s.append(dt)
        next_id = runner.pick_next_id(outs)
        runner.last_id = next_id
        past_len += 1

    decode_ms = [round(x * 1000.0, 2) for x in decode_s]
    decode_avg_ms = statistics.mean(decode_ms) if decode_ms else 0.0
    decode_med_ms = statistics.median(decode_ms) if decode_ms else 0.0

    result: Dict[str, Any] = {
        "onnx": onnx_path,
        "provider_requested": provider,
        "provider_actual": runner.actual_providers,
        "threads": runner.threads,
        "load_seconds": round(runner.load_seconds, 3),
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "prefill_seconds": round(prefill_s, 4),
        "prefill_tps": round(prompt_len / prefill_s, 2) if prefill_s > 0 else 0.0,
        "decode_ms": decode_ms,
        "decode_avg_ms": round(decode_avg_ms, 2),
        "decode_median_ms": round(decode_med_ms, 2),
        "decode_tps": round(1000.0 / decode_avg_ms, 3) if decode_avg_ms > 0 else 0.0,
        "kv_cache_detected": runner.has_kv,
        "kv_input_count": len(runner.kv_past_names),
        "kv_dtype": runner.kv_dtype(),
        "logits_name": runner.logits_name,
    }

    if weight_bytes is not None and decode_avg_ms > 0:
        kv_tok = kv_bytes_per_token or 0.0
        bytes_read = float(weight_bytes) + kv_tok * prompt_len
        eff_bw = bytes_read / (decode_avg_ms / 1000.0) / 1e9
        result["bytes_read_per_token"] = int(bytes_read)
        result["effective_bandwidth_gbps"] = round(eff_bw, 2)
        if bandwidth_gbps:
            result["bandwidth_utilization_pct"] = round(eff_bw / bandwidth_gbps * 100.0, 1)

    if with_ops:
        prof_prefix = os.path.join(os.path.dirname(os.path.abspath(onnx_path)) or ".", "llm_anatomy_profile")
        prunner = OnnxRunner(onnx_path, provider=provider, threads=threads, enable_profiling=True,
                             profile_prefix=prof_prefix)
        pfeeds = [dict(zip(input_names, feeds))]
        pouts = prunner.sess.run(None, pfeeds[0])
        if decode_steps > 0:
            nid = prunner.pick_next_id(pouts)
            prunner.last_id = nid
            df = prunner.build_decode_feeds(nid, prompt_len, pouts)
            pouts = prunner.sess.run(None, dict(zip(prunner.input_names, df)))
        prof_file = prunner.sess.end_profiling()
        try:
            result["ops"] = parse_ort_profile(prof_file, top_n=20)
        finally:
            try:
                os.remove(prof_file)
            except OSError:
                pass
    return result


def format_profile_text(result: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"ONNX: {result['onnx']}")
    lines.append(f"Provider: {', '.join(result.get('provider_actual', []))}    threads: {result.get('threads') or '默认'}")
    lines.append(f"会话加载: {result['load_seconds']:.2f} s")
    lines.append(
        f"prefill {result['prompt_len']} token: {result['prefill_seconds']:.3f} s "
        f"({result['prefill_tps']:.1f} token/s)"
    )
    if result.get("decode_ms"):
        lines.append(
            f"decode {result['decode_steps']} 步: 平均 {result['decode_avg_ms']:.1f} ms/token "
            f"(中位 {result['decode_median_ms']:.1f}, 最快 {min(result['decode_ms']):.1f}, 最慢 {max(result['decode_ms']):.1f}), "
            f"{result['decode_tps']:.2f} token/s"
        )
    if result.get("effective_bandwidth_gbps") is not None:
        s = (
            f"每 token 读取约 {result['bytes_read_per_token'] / 1e9:.3f} GB（权重 + 当前 KV cache），"
            f"有效带宽 {result['effective_bandwidth_gbps']:.2f} GB/s"
        )
        if result.get("bandwidth_utilization_pct") is not None:
            s += f"，约为理论带宽的 {result['bandwidth_utilization_pct']:.1f}%"
        lines.append(s)
    if result.get("ops"):
        lines.append("算子耗时（prefill + 一次 decode，按总耗时排序）:")
        total_us = sum(r["total_us"] for r in result["ops"]) or 1.0
        for r in result["ops"][:12]:
            lines.append(
                f"  {r['op']:18s} {r['total_us'] / 1000.0:9.1f} ms  ({r['total_us'] / total_us * 100:4.1f}%)  x{r['count']}"
            )
    return "\n".join(lines)
