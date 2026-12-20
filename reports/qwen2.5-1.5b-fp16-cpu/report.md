# qwen2.5-1.5b-instruct 模型分析报告（model_fp16.onnx）

生成时间：2026-12-20 11:15:55  
模型：`qwen2.5-1.5b-instruct-onnx-fp16`（qwen2 / GQA / 28 层）

## 结构

| 项目 | 值 |
|---|---|
| 架构 | qwen2 |
| 层数 | 28 |
| hidden size | 1536 |
| 中间维 | 8960 |
| 词表 | 151,936 |
| 注意力 | GQA：12 个 query 头 / 2 个 KV 头 / head_dim 128 |
| 最大上下文 | 32,768 |
| RoPE theta | 1000000.0 |
| tie_word_embeddings | True |
| qkv bias | True |

### 参数量（config 估算）：1,543,714,304（15.44 亿）

| 成分 | 参数量 | 占比 |
|---|---:|---:|
| 词嵌入 | 233,373,696 | 15.1% |
| 注意力投影 | 154,140,672 | 10.0% |
| 注意力 bias | 57,344 | 0.0% |
| MLP / FFN | 1,156,055,040 | 74.9% |
| Norm | 87,552 | 0.0% |

`tie_word_embeddings=true`，lm_head 与词嵌入共用权重。

![参数分布](param_breakdown.png)

### KV cache

每层每 token：512 个数（28 层合计 14,336 个数）。

- fp32：56.00 KiB/token
- fp16：28.00 KiB/token
- 如果按 12 个 KV 头存（普通 MHA），每 token 是 168.00 KiB（fp16），现在缩小到 1/6

### ONNX 图

- 文件：`E:/Cluade_Code/models/qwen2.5-1.5b-instruct-onnx-fp16\onnx\model_fp16.onnx`（1.05 MiB）
- 外部权重：`model_fp16.onnx_data`（2.89 GiB）
- 节点 3207，输入 59，输出 57，KV cache 输入 56 / 输出 56，形状 ['batch_size', 2, 'past_sequence_length', 128]
- initializer 参数：float16 1,552,103,141（569 个张量），int64 2,329（1864 个张量）

| 算子 | 数量 |
|---|---:|
| Unsqueeze | 347 |
| Mul | 339 |
| Gather | 315 |
| Add | 314 |
| Concat | 311 |
| MatMul | 253 |
| Slice | 198 |
| Shape | 173 |
| Reshape | 172 |
| Transpose | 141 |

## 内存预算

上下文 4096 token，batch 1，KV cache 按 fp16，激活为按 hidden 缓冲 6 倍的粗估。

| 权重类型 | 权重 | KV cache | 激活（粗估） | 合计 |
|---|---:|---:|---:|---:|
| fp32 | 5.75 GiB | 112.00 MiB | 144.00 MiB | 6.00 GiB |
| fp16 | 2.88 GiB | 112.00 MiB | 72.00 MiB | 3.06 GiB |
| int8 | 1.44 GiB | 112.00 MiB | 72.00 MiB | 1.62 GiB |
| int4 | 736.10 MiB | 112.00 MiB | 72.00 MiB | 920.10 MiB |

![显存随上下文变化](memory_context.png)

### decode 带宽上限（按 360 GB/s）

| 权重类型 | 每 token 读取 | 理论上限 |
|---|---:|---:|
| fp16 | 2.98 GiB | 112.3 token/s |
| int8 | 1.55 GiB | 216.7 token/s |
| int4 | 848.10 MiB | 404.8 token/s |

### 6 GiB 内存能放多长上下文（预留 0.5 GiB）

| 权重类型 | 权重 | 剩余可放上下文 |
|---|---:|---:|
| fp32 | 5.75 GiB | 0 token |
| fp16 | 2.88 GiB | 32,768 token |
| int8 | 1.44 GiB | 32,768 token |
| int4 | 736.10 MiB | 32,768 token |

## 运行时实测（onnxruntime）

- Provider：CPUExecutionProvider，线程数：16
- 会话加载：2.686 s
- prefill 24 token：2.5978 s（9.24 token/s）
- decode：平均 1278.29 ms/token（中位 1213.67，最快 1113.57，最慢 1662.56），0.782 token/s
- 每 token 读取 2.88 GiB（权重 + 当前 KV cache），有效带宽 2.42 GB/s，约为理论带宽的 0.7%

| 算子 | 耗时 (ms) | 占比 | 次数 |
|---|---:|---:|---:|
| Cast | 5831.6 | 75.9% | 5802 |
| MatMul | 1643.6 | 21.4% | 1518 |
| Mul | 32.3 | 0.4% | 1692 |
| Gather | 21.8 | 0.3% | 2058 |
| Add | 21.1 | 0.3% | 1878 |
| Concat | 20.1 | 0.3% | 1866 |
| Unsqueeze | 19.2 | 0.2% | 2082 |
| Sigmoid | 17.2 | 0.2% | 168 |
| Reshape | 12.0 | 0.2% | 1032 |
| Transpose | 10.3 | 0.1% | 840 |
| Shape | 9.4 | 0.1% | 1038 |
| Div | 6.7 | 0.1% | 510 |

![profile](profile.png)

### 线程数对比

| 线程数 | prefill (s) | decode (ms/token) |
|---:|---:|---:|
| 1 | 3.231 | 1014.9 |
| 2 | 2.314 | 923.0 |
| 4 | 1.964 | 944.4 |
| 8 | 1.996 | 1012.2 |
| 16 | 2.202 | 1151.1 |

![线程数对比](thread_scaling.png)

## 口径说明

- 参数量按 config 公式估算，ONNX 里的实际 initializer 数会包含导出时固化的 RoPE 表等。
- 激活为粗估，不含 attention 分数矩阵和框架常驻开销。
- 带宽上限 = 理论带宽 ÷ 每 token 至少读取的字节数，实测一般低于它。
