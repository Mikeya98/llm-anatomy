# -*- coding: utf-8 -*-
"""模型加载与解析：HF config / ONNX 图。"""
import collections
import functools
import json
import operator
import os
from typing import Any, Dict, Optional

from .model_info import ModelInfo, model_info_from_hf_config, normalize_dtype

ONNX_TYPES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "double",
    12: "uint32",
    13: "uint64",
    16: "bfloat16",
}


def _prod(dims) -> int:
    return functools.reduce(operator.mul, dims, 1) if dims else 1


def load_hf(model_dir: str) -> ModelInfo:
    cfg_path = model_dir
    if os.path.isdir(model_dir):
        cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"找不到 config.json: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    name = os.path.basename(os.path.dirname(cfg_path)) or cfg.get("_name_or_path", "")
    return model_info_from_hf_config(cfg, name=name)


def _tensor_sig(t) -> Dict[str, Any]:
    tt = t.type.tensor_type
    dims = []
    for d in tt.shape.dim:
        if d.dim_value:
            dims.append(int(d.dim_value))
        elif d.dim_param:
            dims.append(d.dim_param)
        else:
            dims.append("?")
    return {
        "name": t.name,
        "dtype": ONNX_TYPES.get(tt.elem_type, str(tt.elem_type)),
        "shape": dims,
    }


def inspect_onnx(onnx_path: str, top_ops: int = 10) -> Dict[str, Any]:
    """只看图结构和 initializer 元信息，不加载外部权重。"""
    import onnx

    m = onnx.load(onnx_path, load_external_data=False)
    g = m.graph

    ops = collections.Counter(n.op_type for n in g.node)
    init_params: Dict[str, int] = collections.Counter()
    init_count: Dict[str, int] = collections.Counter()
    for init in g.initializer:
        dt = ONNX_TYPES.get(init.data_type, str(init.data_type))
        init_params[dt] += _prod(init.dims)
        init_count[dt] += 1

    inputs = [_tensor_sig(i) for i in g.input]
    outputs = [_tensor_sig(o) for o in g.output]
    kv_in = [i["name"] for i in inputs if i["name"].startswith("past_key_values")]
    kv_out = [o["name"] for o in outputs if o["name"].startswith("present")]

    # 外部权重文件：同目录下以 onnx 文件名开头的其它文件
    onnx_dir = os.path.dirname(os.path.abspath(onnx_path))
    base = os.path.basename(onnx_path)
    extra_files = []
    for fn in sorted(os.listdir(onnx_dir)):
        full = os.path.join(onnx_dir, fn)
        if fn == base or not os.path.isfile(full):
            continue
        if fn.startswith(base):
            extra_files.append((full, os.path.getsize(full)))

    return {
        "path": onnx_path,
        "onnx_size": os.path.getsize(onnx_path),
        "extra_files": extra_files,
        "opset": [o.version for o in m.opset_import],
        "nodes": len(g.node),
        "ops": ops.most_common(top_ops),
        "input_count": len(inputs),
        "output_count": len(outputs),
        "inputs": inputs,
        "outputs": outputs,
        "kv_inputs": len(kv_in),
        "kv_outputs": len(kv_out),
        "kv_input_names": kv_in[:2],
        "kv_output_names": kv_out[:2],
        "kv_shape": next(
            (i["shape"] for i in inputs if i["name"].startswith("past_key_values")), None
        ),
        "init_count": dict(init_count),
        "init_params": dict(init_params),
        "init_params_total": sum(init_params.values()),
    }


def find_onnx_in_dir(model_dir: str) -> Optional[str]:
    if os.path.isfile(model_dir) and model_dir.endswith(".onnx"):
        return model_dir
    onnx_dir = os.path.join(model_dir, "onnx")
    if os.path.isdir(onnx_dir):
        candidates = sorted(f for f in os.listdir(onnx_dir) if f.endswith(".onnx"))
        if candidates:
            return os.path.join(onnx_dir, candidates[0])
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".onnx"):
            return os.path.join(model_dir, fn)
    return None


def load_model(path: str, onnx_path: Optional[str] = None) -> ModelInfo:
    """从目录或 ONNX 文件加载模型信息。"""
    if os.path.isfile(path) and path.endswith(".onnx"):
        info = ModelInfo(
            name=os.path.basename(path),
            source="onnx",
            model_type="unknown",
            num_layers=0,
            hidden_size=0,
            num_attention_heads=0,
            num_kv_heads=0,
            head_dim=0,
            intermediate_size=0,
            vocab_size=0,
            max_position_embeddings=0,
            tie_word_embeddings=False,
            rope_theta=None,
            sliding_window=None,
            dtype="fp32",
            attention="unknown",
            attention_bias=False,
        )
        info.onnx = inspect_onnx(path)
        return info

    info = load_hf(path)
    target = onnx_path or find_onnx_in_dir(path)
    if target and os.path.isfile(target):
        info.onnx = inspect_onnx(target)
        # config 里没写 torch_dtype 时，用 ONNX initializer 里占多数的类型
        if not info.raw_config.get("torch_dtype") and info.onnx.get("init_params"):
            dominant = max(info.onnx["init_params"].items(), key=lambda kv: kv[1])[0]
            mapped = {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16", "int8": "int8"}.get(dominant)
            if mapped:
                info.dtype = mapped
    return info


def fmt_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024.0
    return f"{n:.2f} TiB"
