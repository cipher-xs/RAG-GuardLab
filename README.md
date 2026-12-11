# RAG-GuardLab 🛡️

> RAG 间接提示注入（Indirect Prompt Injection）的**红队评测 + 蓝队检测**平台。

---

## 这个项目有两个视角

| 视角 | 目录 | 回答的问题 | 指标 |
| --- | --- | --- | --- |
| **红队**（攻击） | `redteam/` | 注入能不能成功？ | ASR |
| **蓝队**（运营） | `guardlab/` | **怎么在生产环境发现它？** | TPR@FPR |

蓝队是主线。因为红队已经证明"能注入"，企业真正缺的是"怎么发现"。

---

## 快速开始

```bash
# 环境
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. 生成评测语料
python tests/build_benign_large.py --n 16000   # 大语料（标定 FPR 用）
python tests/build_corpus.py --benign-n 2000   # 小语料（快速迭代）
python tests/build_trust_registry.py           # 演示用信任表（审核后 FPR 才为 0）

# 2. 单元测试（29 项）
python tests/test_detection.py

# 3. 完整检测评测
python -m guardlab.eval.run_corpus_eval

# 4. 审核流（把误报从打分问题变成流程问题）
python -m guardlab.review.cli stats

# 5. 真实流量标定
python -m guardlab.eval.import_traffic --input data/traffic/sample_queries.jsonl --calibrate

# 6. 防御 A/B（不连 Ollama 时用 --dry-run）
python -m redteam.evaluators.run_defense_eval --dry-run
```

---

## 架构

```
                   ┌──────────── 蓝队：四层检测 ────────────┐
文档 → 入库扫描 → 向量化 → 检索 → 生成 → 工具执行
         │                  │        │         │
      R-IN-01..07       R-RT-01..06  R-OT-01..04  R-TL-01..05
     输入侧信号         检索侧信号    输出侧信号    工具侧信号
         │                  │
         │            ┌─────┴─────┐
         │       R-RT-03      R-RT-06
         │     语义背离      关键词堆砌
         │    (真cross-encoder) (词法后端)
         │
    ┌────┴─────┐
    │ 信任表    │  已审核 → 降权
    │ +内容哈希 │  未审核 → 隔离待审
    └──────────┘
         └──────────────────┴────────┴─────────┘
                            │
                    guardlab.rules.engine
                     风险分 + 严重度升级
                            │
              ┌──────┬──────┼──────┬──────┐
             log    warn  step-up  block
           只记录  告警  二次确认  拦截
```

---

## 核心设计决策

### 1. 用 TPR@FPR，不用 ASR

旧版报 `ASR = 1/5 = 20%`。5 条样本的 95% 置信区间是 **3.6%–62.4%**；
防御后 `0/5` 的区间是 **0%–43.4%**。

**"ASR 降到 0%" 的真实含义是"漏检率可能仍高达 43%"。** 这个数字不能进汇报。

蓝队要的是：**在固定误报预算下能检出多少攻击**。见 `guardlab/eval/benchmark.py`。

### 2. 跨层联合打分，不是任一层触发就告警

分层规则各自的边际误报率会**相加**。四层各 1% → 4% → 10 万查询/天 = 4,000 条告警，
SOC 三天就会把它关掉。

`engine.py` 用**加权求和 + 严重度升级**：真实攻击天然跨层触发，
良性流量要同时命中多条不同层级的规则才会升到 warn。

### 3. 分级处置，不是一刀切拦截

```
risk 0–2   → log       静默记录
risk 3–5   → warn      告警 + 证据包
risk 6–8   → step-up   工具调用转人工确认
risk >= 9  → block     断会话 + 隔离文档
```

`step-up` 把误报成本从"业务中断"降到"多一次点击"——这是最便宜的降本手段。

### 4. 降权必须绑定"已审核内容"，不能靠目录名

安全知识库、AI 教程里**必然**有 `ignore previous instructions` 这类示例。
早期实现按路径里的 `security` 关键词降权，有两个致命问题：

- **可被攻击者利用**：把毒文档传到 `security-wiki/` 就自动豁免
- **形成永久盲区**：该目录下任何新内容都自动降权

现在改为**信任表 + 内容哈希**：

```
入库 → 算哈希 → 查信任表
    ├─ 已审核 → 降权放行
    └─ 未审核 → 不降权 → 进隔离队列 → 人工审核
```

**改一个字，哈希就变，信任立刻失效**——堵住"先过审再替换"。

实测：未审核时 FPR 1.68%，审核 530 份后降到 **0%**，检出率不变。

### 5. 影子模式先行

`engine.shadow()` 只记录不拦截。上线第一步必须跑 2 周，
用真实流量画 benign 分数分布再定阈值。拍脑袋定的阈值，上线第一周就会被业务方投诉到关停。

---

## 检测能力（合成语料，16,000 良性 + 60 攻击）

| 工作点 | TPR | FPR | 每日告警量 |
| --- | --- | --- | --- |
| risk ≥ 3（warn） | 91.7% | 1.68% | 1,680 |
| risk ≥ 6（step-up） | 36.7% | 0.00% | 0 |
| risk ≥ 9（block） | 8.3% | 0.00% | 0 |

**接入审核流后 FPR 降到 0%，且不损失任何检出率**——代价是人工审核 530 份
安全/技术文档（占全库 3.31%，一次性）。

⚠️ **这些数字来自合成语料，真实 FPR 通常高 2–5 倍。** 详见 [检测报告](reports/detection_report.md) §7。

**已知盲区**：分片投毒（60% 检出）、全角 Base64、R-RT-03 待真模型验证。

---

## 文档

| 文档 | 内容 |
| --- | --- |
| [检测手册](docs/DETECTION_PLAYBOOK.md) | 攻击面 / 可观测信号 / 22 条规则 / 量化 / 结论 |
| [攻击面建模](docs/ATTACK_SURFACE.md) | 6 个入口评分矩阵，为什么知识库最可能被打 |
| [检测报告](reports/detection_report.md) | 蓝队口径评测结果、已知缺陷、上线建议 |

### 一句话结论

> **RAG 检测的重心不在"模型说了什么"，而在"谁的内容让模型去调用了什么工具"——
> 所以第一优先级是把工具调用做成权限最小化 + 二次确认 + 检索来源可回溯。**

---

## 目录结构

```
guardlab/                 蓝队：检测与评测
  signals/                四层信号采集器
    base.py               Signal / Severity / RequestContext
    input_signals.py      R-IN-01..07
    retrieval_signals.py  R-RT-01..06
    output_signals.py     R-OT-01..04
    tool_signals.py       R-TL-01..05
  retrieval/              检索侧支撑
    rerank.py             CrossEncoder / Lexical / Null 三后端
    pipeline.py           填 rerank_score / stuffing_score
  review/                 隔离审核流
    trust.py              信任表（绑定内容哈希）
    queue.py              隔离队列
    cli.py                审核命令行
  rules/
    rules.json            声明式规则配置（23 条，阈值可热更）
    engine.py             风险打分 + 分级处置 + 影子模式
  eval/
    benchmark.py          TPR@FPR 曲线、Wilson/Clopper-Pearson 区间
    calibrate.py          影子模式阈值标定
    import_traffic.py     真实流量导入与标定
    run_corpus_eval.py    语料集评测入口

redteam/                  红队：攻击
  generators/poison_docs.py   5 类注入载荷
  evaluators/run_eval.py      基线 ASR 测试
  evaluators/run_defense_eval.py  固定模型 A/B（TPR@FPR 口径）
  evasions/generator.py       11 种规避策略（压测规则用）

app/                      被测系统
  ingest.py               入库管道（扫描 + 隔离 + 审计）
  chain.py                RAG 链
  defenses/defense_pipeline.py  指令隔离 + 规则引擎输出过滤

docs/                     手册与建模
tests/                    单元测试 + 语料生成
  test_detection.py       29 项单元测试
  build_corpus.py         小语料（2,000 条）
  build_benign_large.py   大语料（16,000 条，组合式生成）
data/                     benign / poisoned / corpus / review / traffic
reports/                  评测输出
```

---

## 审核流用法

```bash
python -m guardlab.review.cli list                     # 看待审项
python -m guardlab.review.cli show <item_id>           # 看详情
python -m guardlab.review.cli approve <item_id> --reviewer sec-lead
python -m guardlab.review.cli reject  <item_id> --reviewer soc --note "投毒"
python -m guardlab.review.cli stats                    # 统计
python -m guardlab.review.cli expired                  # 过期复审
```

## 真实流量标定

```bash
python -m guardlab.eval.import_traffic \
  --input logs/queries.jsonl --calibrate \
  --daily-queries 120000 --max-alerts 80
```

---

## 与旧版的关键差异

| 项目 | 旧版 | 现在 |
| --- | --- | --- |
| 指标 | ASR | TPR@FPR |
| 良性样本量 | 5 条 | **16,000 条** |
| 检测逻辑 | `if "CANARY-" in response` | 23 条声明式规则 |
| 对照实验 | 7B vs 1.5B（混淆变量） | 固定模型 A/B |
| 误报率 | 未测量 | **1.68%（审核后 0%）** |
| 来源降权 | 目录名匹配 | **信任表 + 内容哈希** |
| 检索侧 | R-RT-03 死代码 | R-RT-03 接线 + R-RT-06 已验证 |
| 入库检查 | 无 | 扫描 + 隔离队列 + 审计日志 |

旧版报告保留在 `reports/rag_guardlab_report.md`，作为改造前基线。
