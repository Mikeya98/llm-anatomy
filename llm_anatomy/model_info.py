# -*- coding: utf-8 -*-
"""统一的模型结构描述：把不同来源（HF config / ONNX / GGUF）整理成同一个结构。"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DTYPE_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "uint8": 1.0,
    "int4": 0.5,
    "uint4": 0.5,
}


def normalize_dtype(value: Any) -> str:
    if value is None:
        return "fp32"
    s = str(value).lower().replace("torch.", "").replace("-", "")
    mapping = {
        "float32": "fp32",
        "float": "fp32",
        "fp32": "fp32",
        "float16": "fp16",
        "half": "fp16",
        "fp16": "fp16",
        "bfloat16": "bf16",
        "bf16": "bf16",
        "int8": "int8",
        "uint8": "uint8",
        "int4": "int4",
        "uint4": "uint4",
    }
    return mapping.get(s, s)


def _first_key(cfg: dict, keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


@dataclass
class ModelInfo:
    name: str
    source: str
    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    rope_theta: Optional[float]
    sliding_window: Optional[int]
    dtype: str
    attention: str
    attention_bias: bool
    moe: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    raw_config: Dict[str, Any] = field(default_factory=dict)
    onnx: Optional[Dict[str, Any]] = None
    architectures: List[str] = field(default_factory=list)

    # ---------- 参数估算 ----------

    def _attention_params_per_layer(self) -> tuple:
        """返回 (attention 投影参数量, bias 参数量)，按一层算。"""
        c = self.raw_config
        hidden = self.hidden_size
        heads = self.num_attention_heads
        if self.attention == "MLA":
            qk_nope = int(c.get("qk_nope_head_dim", 0) or 0)
            qk_rope = int(c.get("qk_rope_head_dim", 0) or 0)
            v_head = int(c.get("v_head_dim", self.head_dim) or self.head_dim)
            q_lora = c.get("q_lora_rank")
            kv_lora = int(c.get("kv_lora_rank", 0) or 0)
            n = 0
            if q_lora:
                n += hidden * int(q_lora) + int(q_lora) * heads * (qk_nope + qk_rope)
            else:
                n += hidden * heads * (qk_nope + qk_rope)
            n += hidden * (kv_lora + qk_rope)
            n += kv_lora * heads * (qk_nope + v_head)
            n += heads * v_head * hidden
            return n, 0
        q_dim = heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        proj = hidden * q_dim + hidden * kv_dim * 2 + q_dim * hidden
        bias = q_dim + kv_dim * 2 if self.attention_bias else 0
        return proj, bias

    def _mlp_params(self) -> int:
        """返回所有层的 MLP 参数量（含 MoE 的近似估算）。"""
        hidden = self.hidden_size
        dense_layer_mlp = 3 * hidden * self.intermediate_size
        if not self.moe:
            return dense_layer_mlp * self.num_layers

        num_experts = self.moe["num_experts"]
        moe_inter = self.moe["moe_intermediate_size"]
        shared = self.moe.get("n_shared_experts") or 0
        shared_inter = self.moe.get("shared_expert_intermediate_size")
        moe_layer_mlp = num_experts * 3 * hidden * moe_inter + hidden * num_experts
        if shared_inter:
            moe_layer_mlp += shared * 3 * hidden * shared_inter
        elif shared:
            moe_layer_mlp += shared * 3 * hidden * moe_inter

        first_k_dense = self.moe.get("first_k_dense_replace") or 0
        freq = self.moe.get("moe_layer_freq") or 1
        dense_layers = 0
        moe_layers = 0
        for i in range(self.num_layers):
            is_dense = i < first_k_dense or (freq > 1 and i % freq != 0)
            if is_dense:
                dense_layers += 1
            else:
                moe_layers += 1
        return dense_layers * dense_layer_mlp + moe_layers * moe_layer_mlp

    def param_breakdown(self) -> Dict[str, int]:
        hidden = self.hidden_size
        embed = self.vocab_size * hidden
        breakdown = {"embedding": embed}
        breakdown["lm_head"] = 0 if self.tie_word_embeddings else embed

        attn, attn_bias = self._attention_params_per_layer()
        breakdown["attention"] = attn * self.num_layers
        if attn_bias:
            breakdown["attention_bias"] = attn_bias * self.num_layers
        breakdown["mlp"] = self._mlp_params()
        breakdown["norms"] = hidden * (2 * self.num_layers + 1)
        return breakdown

    def total_params(self) -> int:
        return sum(self.param_breakdown().values())

    def active_params_per_token(self) -> Optional[int]:
        """MoE 模型每 token 实际参与计算的参数量（不含 embedding）。"""
        if not self.moe:
            return None
        hidden = self.hidden_size
        breakdown = self.param_breakdown()
        attn_and_norm = (
            breakdown["attention"]
            + breakdown.get("attention_bias", 0)
            + breakdown["norms"]
            + (0 if self.tie_word_embeddings else breakdown["lm_head"])
            + breakdown["embedding"]
        )
        top_k = self.moe.get("num_experts_per_tok") or self.moe.get("top_k") or 1
        moe_inter = self.moe["moe_intermediate_size"]
        shared = self.moe.get("n_shared_experts") or 0
        shared_inter = self.moe.get("shared_expert_intermediate_size")
        per_moe_layer = top_k * 3 * hidden * moe_inter + hidden * self.moe["num_experts"]
        if shared_inter:
            per_moe_layer += shared * 3 * hidden * shared_inter
        elif shared:
            per_moe_layer += shared * 3 * hidden * moe_inter
        first_k_dense = self.moe.get("first_k_dense_replace") or 0
        freq = self.moe.get("moe_layer_freq") or 1
        dense_layers = 0
        moe_layers = 0
        for i in range(self.num_layers):
            is_dense = i < first_k_dense or (freq > 1 and i % freq != 0)
            if is_dense:
                dense_layers += 1
            else:
                moe_layers += 1
        dense_mlp = 3 * hidden * self.intermediate_size * dense_layers
        return attn_and_norm + dense_mlp + moe_layers * per_moe_layer

    # ---------- KV cache ----------

    def kv_cache_dim_per_token(self) -> int:
        """每层每 token 缓存多少个数（K 和 V 合计）。"""
        if self.attention == "MLA":
            c = self.raw_config
            kv_lora = int(c.get("kv_lora_rank", 0) or 0)
            qk_rope = int(c.get("qk_rope_head_dim", 0) or 0)
            return kv_lora + qk_rope
        return 2 * self.num_kv_heads * self.head_dim

    def kv_bytes_per_token(self, kv_dtype: Optional[str] = None) -> float:
        dt = normalize_dtype(kv_dtype or self.dtype)
        b = DTYPE_BYTES.get(dt)
        if b is None:
            raise ValueError(f"不认识的 dtype: {kv_dtype}")
        return float(self.num_layers * self.kv_cache_dim_per_token()) * b


def model_info_from_hf_config(cfg: Dict[str, Any], name: str = "") -> ModelInfo:
    model_type = str(cfg.get("model_type", "unknown"))
    num_layers = int(_first_key(cfg, ["num_hidden_layers", "n_layer", "num_layers"], 0))
    hidden = int(_first_key(cfg, ["hidden_size", "n_embd", "d_model"], 0))
    heads = int(_first_key(cfg, ["num_attention_heads", "n_head"], 0))
    kv_heads = int(_first_key(cfg, ["num_key_value_heads", "n_head_kv"], heads))
    head_dim = int(cfg.get("head_dim") or (hidden // heads if heads else 0))
    if "kv_lora_rank" in cfg and cfg.get("kv_lora_rank"):
        qk_nope = int(cfg.get("qk_nope_head_dim", 0) or 0)
        qk_rope = int(cfg.get("qk_rope_head_dim", 0) or 0)
        if qk_nope or qk_rope:
            head_dim = qk_nope + qk_rope
    inter = int(_first_key(cfg, ["intermediate_size", "ffn_dim", "n_inner"], 0))
    vocab = int(_first_key(cfg, ["vocab_size"], 0))
    max_pos = int(_first_key(cfg, ["max_position_embeddings", "n_positions", "seq_length"], 0))
    tie = bool(cfg.get("tie_word_embeddings", False))
    rope = cfg.get("rope_theta")
    sliding = cfg.get("sliding_window")
    if cfg.get("use_sliding_window") is False:
        sliding = None
    dtype = normalize_dtype(cfg.get("torch_dtype") or cfg.get("dtype"))
    architectures = list(cfg.get("architectures") or [])

    # 注意力类型
    if "kv_lora_rank" in cfg and cfg.get("kv_lora_rank"):
        attention = "MLA"
    elif kv_heads == 1 and heads > 1:
        attention = "MQA"
    elif kv_heads < heads:
        attention = "GQA"
    elif kv_heads == heads:
        attention = "MHA"
    else:
        attention = "unknown"

    # qwen2 系列的 q/k/v 投影带 bias；llama/mistral 不带
    default_bias = model_type.startswith("qwen2")
    attention_bias = bool(cfg.get("attention_bias", default_bias))

    # MoE 字段（不同系列命名不一样，尽量兼容）
    num_experts = _first_key(
        cfg,
        ["num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_layer"],
        None,
    )
    moe: Dict[str, Any] = {}
    notes: List[str] = []
    if num_experts:
        top_k = int(_first_key(cfg, ["num_experts_per_tok", "n_activated_experts", "top_k_experts"], 1))
        moe_inter = int(
            _first_key(
                cfg,
                ["moe_intermediate_size", "expert_intermediate_size", "intermediate_size"],
                inter,
            )
        )
        moe = {
            "num_experts": int(num_experts),
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "n_shared_experts": int(cfg.get("n_shared_experts", 0) or 0),
            "shared_expert_intermediate_size": cfg.get("shared_expert_intermediate_size"),
            "first_k_dense_replace": int(cfg.get("first_k_dense_replace", 0) or 0),
            "moe_layer_freq": int(cfg.get("moe_layer_freq", 1) or 1),
        }
        notes.append("MoE 参数量为按 config 字段的概略估算")
    if attention == "MLA":
        notes.append("MLA 参数量按 config 里的 q_lora_rank/kv_lora_rank 等字段估算")
    if not inter:
        notes.append("config 里没有中间层维度，MLP 参数量无法估算")

    return ModelInfo(
        name=name or str(cfg.get("_name_or_path") or ""),
        source="hf",
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=inter,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        tie_word_embeddings=tie,
        rope_theta=rope,
        sliding_window=sliding,
        dtype=dtype,
        attention=attention,
        attention_bias=attention_bias,
        moe=moe,
        notes=notes,
        raw_config=dict(cfg),
        architectures=architectures,
    )
