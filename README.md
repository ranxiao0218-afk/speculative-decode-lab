# Speculative Decode Lab

先让便宜的草稿模型猜几个 token，再让目标模型一次验证。如果草稿错了，**直接从目标模型重新抽样会改变输出分布**。这个项目同时验证纠正采样、上下文对齐和解码开销。

[采样核心](decode.py) · [因果语言模型适配器](causal_lm.py) · [联合分布实验](distribution.py) · [原始计时](results/cpu.json)

## 被拒绝的 token 怎么替换？

设目标模型为 p，草稿模型为 q。每轮先从 q 依次提出 K 个候选。目标模型给出 K+1 行预测，第一行来自提示词的最后位置。

- 对候选 x，以 `min(1, p(x)/q(x))` 的概率接受。
- 一旦拒绝，从归一化的 `max(p−q, 0)` 抽出替代项。此后的候选基于已经作废的上下文，全部丢弃。
- 全部接受后，如果还有预算，从最后一行多采一个 token。遇到结束符立即停。

每个位置通过接受分支获得的概率质量是 `min(p, q)`。拒绝分支把缺少的 `max(p−q, 0)` 补上，两者之和逐项等于 p。测试包含草稿概率为零的情况。

## 怎样检查输出分布？

[两步实验](results/distribution.json)刻意让草稿与目标模型分歧很大。用 8,192 个固定种子生成两个 token，统计四种有序结果。

| 序列 | 目标概率 | 观测次数 | 观测频率 |
| --- | ---: | ---: | ---: |
| 00 | 0.64 | 5235 | 0.6390 |
| 01 | 0.16 | 1332 | 0.1626 |
| 10 | 0.07 | 552 | 0.0674 |
| 11 | 0.13 | 1073 | 0.1310 |

总变差距离为 **0.00358**。随机采样比较联合分布，贪心模式则逐 token 对照普通解码。另有[小型 Transformer 测试](tests/test_causal_lm.py)，用独立前向结果核对整块验证的每一行。

## 目标模型调用次数与时间

本机单线程 CPU、PyTorch 2.8.0、batch 1。目标模型是从头训练 160 步的字符级 GRU，草稿模型使用最长 3 字符后缀计数回退。语料只有 12 条合成工具调用，每次生成 96 个字符。下表为随机采样 5 次的平均目标调用数与耗时中位数。

| 候选块大小 K | 目标调用次数 | 毫秒 / 请求 |
| ---: | ---: | ---: |
| 0（逐词基线） | 96.0 | 40.361 |
| 1 | 49.2 | 22.169 |
| 2 | 33.6 | 15.934 |
| 4 | 21.2 | 11.316 |
| 8 | 12.6 | 8.188 |

计时包含草稿、验证和纠正采样。两条路径都重新计算完整前缀，没有 KV Cache。这个高重复语料有利于后缀模型。不能把这里的延迟比用于预测线上大模型的吞吐量。

## 复现与接入

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python distribution.py
python benchmark.py --tokens 96 --steps 160 --repeats 5
```

接入已有的同词表、同 token 编号的两个本地因果模型时，可以直接传入模型对象。适配器要求返回全位置的 `.logits`，每个模型置于单一设备上，输入长度不能超出模型上下文。

```python
from causal_lm import as_draft, as_verifier
from decode import decode

def generate(target, draft, tokenizer, prompt):
    ids = tokenizer.encode(prompt)
    result = decode(as_verifier(target.eval()), as_draft(draft.eval()),
                    ids, 64, block=4, eos=tokenizer.eos_token_id)
    return tokenizer.decode(result.tokens)
```

仓库不下载模型。真实外部权重和 GPU 路径尚未实测。
