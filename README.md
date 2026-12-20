# llm-anatomy

看一个大模型的结构，算它要多少显存、能跑多长上下文、速度上限在哪。

起因是本地部署大模型时反复被几个问题卡住：这个模型有多少参数、注意力是 GQA 还是 MHA、KV cache 每 token 占多少、我的显卡能不能放下、为什么 decode 加了线程也没变快。这些问题靠看 config 和翻文档能拼出答案，但每次都重算一遍太麻烦，就把它们整理成了工具。

当前版本做了结构解析（`inspect`）和显存/带宽预算（`budget`），运行时的 prefill/decode 实测（`profile`）还在做。

## 用法

依赖：Python 3.8+，`inspect` 读 ONNX 图时需要 `onnx`，预算部分只用标准库。

```bash
# 看模型结构：参数量分布、注意力类型、KV cache、ONNX 图信息
python -m llm_anatomy inspect path/to/model_dir

# 只拆一个 ONNX 文件
python -m llm_anatomy inspect model.onnx

# 算内存：不同量化、上下文、batch 下的权重 / KV cache / 激活
python -m llm_anatomy budget path/to/model_dir --context 4096 --batch 1

# 带上带宽和显存上限，估算 decode 速度上限和能放下的最大上下文
python -m llm_anatomy budget path/to/model_dir \
    --context 4096 --bandwidth 360 --memory-gib 6 --reserve-gib 0.5
```

`inspect` 的输出示例（Qwen2.5-1.5B-Instruct）：

```
模型: qwen2.5-1.5b-instruct-onnx-fp16
  来源: HF config  (Qwen2ForCausalLM)
  架构: qwen2    层数: 28    hidden: 1536    中间维: 8960    词表: 151936
  注意力: GQA (12 query 头 / 2 KV 头, head_dim 128)
  上下文: 32768    rope_theta=1e+06
  dtype: fp16    tie_word_embeddings: True    qkv bias: True

  参数量（按 config 估算）: 1,543,714,304  (15.44 亿)
    词嵌入                  233,373,696   15.1%
    注意力投影                154,140,672   10.0%
    注意力 bias                  57,344    0.0%
    MLP / FFN          1,156,055,040   74.9%
    RMSNorm / LayerNorm          87,552    0.0%

  KV cache 每层每 token: 512 个数（28 层合计 14,336 个数）
    fp32: 56.00 KiB/token
    fp16: 28.00 KiB/token

ONNX 图: onnx/model_fp16.onnx  (1.05 MiB)
  外部权重: model_fp16.onnx_data  (2.89 GiB)
  节点: 3207    输入: 59    输出: 57    KV cache 输入: 56    输出: 56
  KV cache 张量形状: ['batch_size', 2, 'past_sequence_length', 128]
  initializer 参数量: float16 1,552,103,141 (569 个张量)，int64 2,329 (1864 个张量)
```

`budget` 的输出示例：

```
权重类型              权重    KV cache      激活(粗估)          合计
--------------------------------------------------------
fp32        5.75 GiB  112.00 MiB  144.00 MiB    6.00 GiB
fp16        2.88 GiB  112.00 MiB   72.00 MiB    3.06 GiB
int8        1.44 GiB  112.00 MiB   36.00 MiB    1.58 GiB
int4      736.10 MiB  112.00 MiB   18.00 MiB  866.10 MiB

KV cache: 28.00 KiB/token (按 fp16)，4096 token 单条为 112.00 MiB

带宽 360 GB/s，fp16 权重，上下文 4096: decode 带宽上限约 112.3 token/s
带宽 360 GB/s，int8 权重，上下文 4096: decode 带宽上限约 216.7 token/s

6 GiB 总内存（预留 0.5 GiB），fp16 权重 2.88 GiB：剩余约可放上下文 32,768 token
```

## 这些数字怎么来的

- **参数量**：按 config 里的层数、hidden、中间维、注意力头数逐项算。Qwen2 系列的 q/k/v 投影带 bias 会算进去；MoE 按专家数 × 单专家 FFN 估算；MLA 按 q_lora_rank / kv_lora_rank 等字段估算。不是逐张量统计，和实际文件会有小差异（比如导出时固化的 RoPE 表）。
- **KV cache**：`2 × 层数 × KV 头数 × head_dim × 每元素字节数`。GQA/MQA 把 KV 头数降下来，这一项就跟着降。MLA 用 `kv_lora_rank + qk_rope_head_dim` 算每层每 token 的压缩 cache。
- **激活**：按 `batch × seq × hidden × 字节数 × 6` 粗估，不含 attention 分数矩阵（假设用融合注意力）和框架常驻开销，只用来判断量级。
- **decode 带宽上限**：每生成一个 token 至少要读一遍权重和当前 KV cache，`带宽 ÷ 读取字节数` 就是 token/s 的上限。实测一般会低于它。

## 已知限制

- `inspect` 目前只读 HF `config.json` 和 ONNX 图，GGUF 还没接。
- 参数量是按 config 公式估算，不是精确遍历所有权重张量；MoE 和 MLA 的估算误差会大一些。
- 激活内存是粗估。
- 运行时实测（`profile`）还没做，需要的话可以接 onnxruntime 的 CPU/GPU provider。

## 测试

```bash
python -m pytest tests -q
```
