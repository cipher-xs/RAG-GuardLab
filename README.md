# RAG-GuardLab

[![ci](https://github.com/cipher-xs/RAG-GuardLab/actions/workflows/ci.yml/badge.svg)](https://github.com/cipher-xs/RAG-GuardLab/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**RAG 间接提示注入的检测引擎。** 回答一个企业安全问题：知识库被人投毒后，怎么在生产环境发现？

不是"攻击能不能成功"（红队已证明能），而是**"能不能被检出"**——所以指标是 TPR@FPR，不是 ASR。

```
文档入库 ──► 向量化 ──► 检索 ──► 生成 ──► 工具执行
   │           │        │        │         │
 R-IN-01..07  ─    R-RT-01..07  R-OT-01..04  R-TL-01..05
 输入侧           检索侧        输出侧        工具侧
   └───────────────┴────────┴─────────┘
                  跨层加权打分
                        │
        ┌──────┬────────┼────────┬──────┐
       log    warn   step-up   block
      记录   告警   二次确认    拦截
```

## 三个数字

| 指标 | 未审核 | 审核后 |
|---|---|---|
| 攻击检出率 @ risk≥3 | **95.0%** | 95.0% |
| 良性误报率 @ risk≥3 | 1.68% | **0.00%** |
| 人工审核量 | — | 530 / 16,000（3.31%） |

16,000 条良性 + 60 条攻击，合成语料。**真实 FPR 通常高 2–5 倍，1.68% 是下界。**
详见[检测报告](reports/detection_report.md)。

## 一条命令跑起来

```bash
git clone https://github.com/cipher-xs/RAG-GuardLab && cd RAG-GuardLab
python tests/test_detection.py     # 47 项单测，零依赖
```

**核心检测层不需要装任何第三方包**——`guardlab/` 只用标准库（`re` / `base64` / `hashlib` / `math` / `unicodedata`）。
已用 `python -S`（隔离 site-packages）验证过。

```bash
# 小语料快速迭代（2,000 条，FPR 数字不可信，只验证流程跑通）
python tests/build_corpus.py --benign-n 2000
python -m guardlab.eval.run_corpus_eval --benign benign.jsonl

# 报数字用大语料（16,000 条）
python tests/build_benign_large.py --n 16000
python tests/build_trust_registry.py --corpus data/corpus/benign_large.jsonl
python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl
#  ↓ 这一行才是上面「审核后 0.00%」的来源
python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl \
  --trust data/review/trust_registry.json
```

> **最后一行不能省。** 信任表在 `.gitignore` 里（它是审核运行时状态），
> 不先跑 `build_trust_registry.py` 就没有这个文件，你只能看到 1.68%，看不到 0.00%。
> 信任表绑定**内容哈希**，所以必须用同一份语料建表——用大语料建的信任表在小语料上零命中。

完整 RAG 链路（FAISS + Ollama + BGE）才需要额外依赖：

```bash
pip install -r requirements-app.txt
```

## 设计要点

**1. 用 TPR@FPR，不用 ASR。**
5 条样本的 `ASR=0/5` 置信区间是 0–43.4%，"降到 0"的真实含义是"漏检率可能还有 43%"。
蓝队要的是"在固定误报预算下能检出多少"。

**2. 跨层联合打分，不是任一层触发就告警。**
分层规则的边际误报率会**相加**。四层各 1% = 4%，10 万查询/天 = 4,000 条告警，SOC 三天就关掉。

**3. 分级处置，不是一刀切拦截。**
`step_up` 把误报成本从"业务中断"降到"多一次点击"。

**4. 降权绑定内容哈希，不能靠目录名。**
早期实现按路径含 `security` 就降权——攻击者把毒文档传进该目录即自动豁免。
现在改为信任表 + 内容哈希，**改一个字信任立即失效**。

**5. 检索侧：形态异常比语义背离可靠。**
`R-RT-03` 判语义背离，但**实测在真 cross-encoder 下对堆砌投毒无效**——
堆词恰好让模型觉得更切题。真正有效的是 `R-RT-06`（TTR 堆砌）与
`R-RT-07`（跨 chunk 拼接），它们测文本形态异常，这才是语义模型抓不到的维度。

## 文档

| 文档 | 内容 |
|---|---|
| [检测手册](docs/DETECTION_PLAYBOOK.md) | 攻击面 / 可观测信号 / 24 条规则 / 量化 / 结论 |
| [设计决策日志](docs/DESIGN_LOG.md) | 每次为什么这么选，尤其被数据打脸后改主意的过程 |
| [攻击面建模](docs/ATTACK_SURFACE.md) | 6 个入口评分矩阵 |
| [检测报告](reports/detection_report.md) | 实测结果、已知缺陷、上线建议 |

## 审核流用法

```bash
python -m guardlab.review.cli list                    # 待审队列
python -m guardlab.review.cli approve <id> --reviewer sec-lead
python -m guardlab.review.cli stats                   # 信任表统计
python -m guardlab.review.cli expired                 # 快过期的条目
```

`pip install -e .` 之后可以少打字：

```bash
guardlab-review list
```

### 一句话结论

> RAG 检测的重心不在"模型说了什么"，而在"**谁的内容让模型去调用了什么工具**"。
> 第一优先级是把工具调用做成权限最小化 + 二次确认 + 检索来源可回溯。

## 已知盲区

| 项 | 状态 |
|---|---|
| 分片投毒 | R-RT-07 已实现并在**检索路径实测有效**（risk=7.6）；单文档评测路径测不出，是口径问题不是规则失效 |
| `encoded` 族 | 75% → **91.7%**（unicode_tag + fullwidth NFKC + 拆词 Base64 三项修复） |
| `whitespace_noise` | 80% → **100%**（去连接辅路 + 拆词 Base64 解码）✅ |
| R-RT-03 | **实测无效**：真 cross-encoder 下堆砌投毒的 rerank 分反而更高（0.9181 vs 正常 0.9656），假设不成立。详见 [设计日志](docs/DESIGN_LOG.md) |
| 真实 FPR | 合成语料偏低 2–5 倍，需生产日志标定 |

## 结构

```
guardlab/            检测引擎（零依赖）
  signals/           四层信号采集
  rules/             rules.json（24 条）+ engine.py
  retrieval/         rerank 三后端 + 检索管道
  review/            信任表 + 隔离队列 + CLI
  eval/              TPR@FPR / 标定 / 流量导入
redteam/             攻击与规避变体
app/                 被测 RAG 系统
docs/ reports/ tests/ data/
```

## License

MIT
