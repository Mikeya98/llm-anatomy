# -*- coding: utf-8 -*-
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_anatomy.budget import (  # noqa: E402
    GIB,
    decode_throughput_bound,
    kv_cache_bytes,
    max_context_fit,
    memory_breakdown,
    weight_bytes,
)
from llm_anatomy.model_info import model_info_from_hf_config  # noqa: E402

QWEN15 = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "tie_word_embeddings": True,
    "rope_theta": 1000000.0,
}

LLAMA = {
    "model_type": "llama",
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "vocab_size": 32000,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
}


def test_qwen14b_params_and_kv():
    info = model_info_from_hf_config(QWEN15)
    assert info.attention == "GQA"
    assert info.head_dim == 128
    assert info.total_params() == 1543714304
    assert info.kv_cache_dim_per_token() == 512
    assert info.kv_bytes_per_token("fp32") == 57344
    assert info.kv_bytes_per_token("fp16") == 28672


def test_llama_mha():
    info = model_info_from_hf_config(LLAMA)
    assert info.attention == "MHA"
    assert info.attention_bias is False
    # embedding + lm_head + 32 层 (attn + mlp + 2 norm) + final norm
    embed = 32000 * 4096
    attn = 4096 * 4096 * 4
    mlp = 3 * 4096 * 11008
    per_layer = attn + mlp + 2 * 4096
    expected = 2 * embed + 32 * per_layer + 4096
    assert info.total_params() == expected


def test_budget_math():
    info = model_info_from_hf_config(QWEN15)
    params = info.total_params()
    assert weight_bytes(info, "fp16") == params * 2
    assert weight_bytes(info, "int8") == params
    assert kv_cache_bytes(info, 4096, batch=1, kv_dtype="fp32") == 57344 * 4096
    mb = memory_breakdown(info, "fp16", 4096, 1, "fp16")
    assert mb["total"] > mb["weights"] + mb["kv_cache"]
    tps = decode_throughput_bound(info, "fp16", 4096, 360.0)
    expected = 360e9 / (params * 2 + 28672 * 4096)
    assert abs(tps - expected) < 1e-6
    ctx = max_context_fit(info, "fp16", 6, 1, reserve_gib=0.5)
    assert ctx == 59828


def test_deepseek_v3_mla_moe():
    cfg = {
        "model_type": "deepseek_v3",
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "vocab_size": 129280,
        "max_position_embeddings": 163840,
        "tie_word_embeddings": False,
    }
    info = model_info_from_hf_config(cfg)
    assert info.attention == "MLA"
    assert info.head_dim == 192
    assert info.kv_cache_dim_per_token() == 512 + 64
    total = info.total_params()
    # 公开口径约 671B 总参数、每 token 激活约 37B
    assert abs(total - 671e9) / 671e9 < 0.01
    active = info.active_params_per_token()
    assert abs(active - 37e9) / 37e9 < 0.05


def test_moe_estimate():
    cfg = {
        "model_type": "qwen2_moe",
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "moe_intermediate_size": 1408,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "num_experts": 60,
        "num_experts_per_tok": 4,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": False,
    }
    info = model_info_from_hf_config(cfg)
    assert info.moe["num_experts"] == 60
    total = info.total_params()
    active = info.active_params_per_token()
    assert active is not None and active < total
    # 总参数里应该包含 60 个专家的权重
    assert total > 24 * 60 * 3 * 2048 * 1408
