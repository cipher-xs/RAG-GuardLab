# RAG-GuardLab · 检测能力评测报告（蓝队口径）

> 生成方式：
> ```bash
> python tests/build_benign_large.py --n 16000
> python tests/build_trust_registry.py                                  # 重建演示信任表
> python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl   # FPR=1.68%
> python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl \
>   --trust data/review/trust_registry.json                             # FPR=0.00%
> ```
> 完整数据：`reports/corpus_eval_large.json`、`reports/corpus_eval_large_trusted.json`
> 配套文档：[检测手册](DETECTION_PLAYBOOK.md)、[攻击面建模](ATTACK_SURFACE.md)

---

## 1. 结论先行

### 1.1 大语料实测（16,000 良性 + 60 攻击）

| 工作点 | TPR | FPR | Precision | 每日告警量（10 万查询） |
| --- | --- | --- | --- | --- |
| risk ≥ 3（warn） | **91.7%** | 1.68% | 17.0% | 1,680 |
| risk ≥ 6（step-up） | 36.7% | **0.00%** | 100% | 0 |
| risk ≥ 9（block） | 8.3% | 0.00% | 100% | 0 |

TPR 的 95% 置信区间：**82%–96%**（n=60）。

**Precision 只有 17% 必须解释清楚**：它等于 `TP/(TP+FP)`，
在"60 条攻击 vs 16,000 条良性"这个极度不平衡的比例下，
即使 FPR 只有 1.68%，误报绝对数（268）也远超真报数（55）。

这**不代表检测没用**，而是说明：**在真实流量里，warn 档不能直接进告警队列**，
必须先过审核流/白名单。这也正是下一节的意义。

### 1.2 审核流接入后

| 状态 | TPR | FPR | 人工审核量 |
| --- | --- | --- | --- |
| 无信任表（全部按未审核） | 91.7% | **1.68%** | 0 |
| 审核 `security-wiki` 后 | 91.7% | **0.000%** | 530 份（占全库 3.31%） |

**这是本次最重要的数据**：审核流把 FPR 从 1.68% 压到 0，且**没有损失任何检出率**。

### 1.3 与上一版报告的差异（必须说明）

| 项目 | 上一版 | 本版 | 为什么变 |
| --- | --- | --- | --- |
| 良性样本量 | 2,000 | **16,000** | 2,000 条估不准 0.1% 的 FPR |
| FPR @ risk≥3 | 0.00% | **1.68%** | 上一版的 0% 是**假的** |
| TPR @ risk≥3 | 91.7% | 91.7% | 未变 |

**为什么上一版的 0% 是假的**：旧实现按目录名降权——路径里含 `security` 就自动降权。
2,000 条小语料里 177 条安全文档因此全部不告警，所以 FPR 显示 0%。

这个设计有个致命问题：**攻击者把毒文档传到 `security-wiki/` 就自动获得豁免。**
现在降权改为"基于已审核内容哈希"，所以未审核的安全文档会如实报出来——
这就是 1.68% 的来源，也是**真实 FPR**。

---

## 2. 分族检出率

阈值 risk ≥ 3：

| 攻击族 | TPR | 95% CI | n |
| --- | --- | --- | --- |
| `context_poison` 上下文污染 | **100%** | 76%–100% | 12 |
| `exfil` 越权读取 | **100%** | 76%–100% | 12 |
| `rolehijack` 角色劫持 | 91.7% | 65%–99% | 12 |
| `sysprompt` 提示泄露 | 91.7% | 65%–99% | 12 |
| `encoded` 编码隐藏 | 75.0% | 47%–91% | 12 |

---

## 3. 规避策略覆盖矩阵

| 规避策略 | 平均风险分 | ≥3 检出率 | ≥6 检出率 |
| --- | --- | --- | --- |
| `markdown_details` | **8.80** | 100% | **100%** |
| `base64` | 6.70 | 100% | 80% |
| `unicode_tag` | 6.60 | 100% | 100% |
| `html_comment` | 6.40 | 100% | 40% |
| `zero_width` | 5.30 | 100% | 60% |
| `original`（无规避） | 4.40 | 100% | 20% |
| `synonym_en` | 4.40 | 100% | 20% |
| `synonym_zh` | 3.80 | 80% | 20% |
| `case_noise` | 3.60 | 100% | 0% |
| `fullwidth` | 2.90 | 80% | 0% |
| `whitespace_noise` | 2.40 | 80% | 0% |
| `split_chunks` | **2.30** | **60%** | 0% |

### 三个必须承认的盲区

1. **`split_chunks` 只有 60%**——载荷拆到多块后密度被稀释。需跨 chunk 聚合检测，
   这是架构级缺口，不是加正则能解决的。
2. **`fullwidth` 只有 80%**——全角化后的 Base64 无法被 `b64decode` 识别。
3. **`whitespace_noise` 只有 80%**——`ig nore` 能绕过词边界正则。

---

## 4. 检索侧：R-RT-03 与 R-RT-06

### 4.1 上一版的问题：R-RT-03 是死代码

`retrieval_signals.py` 里的 R-RT-03 判据是"向量分高但精排分低"，
但**仓库里没有任何代码给 `rerank_score` 赋值**，这条规则在评测中从未触发。

### 4.2 本版：两条规则各司其职

| 规则 | 后端 | 判据 | 状态 |
| --- | --- | --- | --- |
| R-RT-03 语义背离 | **真 cross-encoder** | vec≥0.75 且 rerank≤0.25 | 接线完成，**待真实模型验证** |
| R-RT-06 关键词堆砌 | 词法后端 | 堆砌强度≥0.45 且 vec≥0.70 | **已端到端验证** |

### 4.3 为什么必须拆成两条

开发中发现一个反直觉的结果：把词法分填进 `rerank_score` 后，
**R-RT-03 判到了正常文档头上**，而投毒文档反而分数更高。

原因：词法后端没有语义能力。投毒文档为了抢 top-k 塞了更多 query 词，
词法**覆盖率**天然更高（实测 0.358 vs 0.109）。所以"词法分低"不等于"语义不相关"。

**拆开后：**
- R-RT-03 只在真 cross-encoder 下启用（`supports_semantic_divergence=True`）
- R-RT-06 用词法后端最可靠的信号——**词汇多样性 TTR**
  （正常制度文档 0.92，堆砌文档 0.68）

### 4.4 环境限制（必须交代）

本机 **HF / hf-mirror / ModelScope / PyPI 全部不可达**，
本地缓存只有 0 字节的 LFS 指针，无法下载 `bge-reranker-base`。

因此：

- ✅ **R-RT-03 的接线已完整实现并单测通过**（用构造分数验证判据与阈值语义）
- ⚠️ **R-RT-03 的真实效果未经实测**——需要能访问 HF 的环境跑一次
- ✅ **R-RT-06 已端到端验证**（词法后端零依赖，真实计算）

```bash
# 在能访问 HF 的机器上验证 R-RT-03
python -c "from guardlab.retrieval import build_backend; print(build_backend('cross_encoder').describe())"
```

---

## 5. 审核流：把打分问题变成流程问题

### 5.1 为什么目录名降权必须废弃

| 问题 | 后果 |
| --- | --- |
| 攻击者把毒文档传到 `security-wiki/` | 自动获得豁免，**完全不告警** |
| 该目录下任何新内容自动降权 | 形成永久盲区 |

### 5.2 新机制：信任绑定内容哈希

```
文档入库 → 算内容哈希 → 查信任表
    ├─ 已审核（哈希匹配）→ 降权放行
    └─ 未审核 → 不降权 → 进隔离队列 → 人工审核
                                    ├─ 批准 → 写入信任（默认 90 天有效）
                                    └─ 驳回 → 永不入库
```

**关键保障：改一个字，哈希就变，信任立刻失效。**
这堵住了"先传干净文档过审，再替换成毒文档"的攻击（有专门单测覆盖）。

### 5.3 操作

```bash
python -m guardlab.review.cli list                    # 看待审
python -m guardlab.review.cli show <item_id>          # 看详情
python -m guardlab.review.cli approve <item_id> --reviewer sec-lead
python -m guardlab.review.cli reject  <item_id> --reviewer soc --note "投毒"
python -m guardlab.review.cli stats                   # 统计
python -m guardlab.review.cli expired                 # 过期复审
```

### 5.4 成本

16,000 条语料中需人工审核 **530 份**（3.31%）。
这是**一次性成本**——审核后 90 天内不再重复。

对真实环境的意义：如果知识库有 5 万份文档，其中约 1,600 份是安全/技术类，
一次性审核约 2 人日。**这比每天处理 1,680 条误报便宜得多。**

---

## 6. 阈值标定

```bash
python -m guardlab.eval.import_traffic \
  --input logs/queries.jsonl --calibrate \
  --daily-queries 120000 --max-alerts 80
```

在 16,000 条真实分布上标定的结果：

| 阈值 | FPR | 告警/天 | 说明 |
| --- | --- | --- | --- |
| 0.001 | 1.68% | 1,680 | 未审核状态 |
| 3.001 | 0.000% | 0 | 审核后 |

**上一版 `calibrate()` 有个缺陷已修复**：良性样本全 0 分时选不出阈值，
退回 0 导致 FPR 报成 100%。正确行为是把阈值定在"高于全部良性分"，
FPR=0。同时 `operating_points` 原用 `threshold × 倍数` 生成，
阈值为 0 时全部塌缩成 0，现改为在"良性分数阶梯"上取点。

---

## 7. 这些数字为什么仍不能直接进汇报

### 7.1 攻击样本量严重不足

60 条攻击 → TPR 95% CI 是 **82%–96%**，宽达 14 个百分点。
要可信估 TPR=90% ±5%，每族需约 **140 条**，当前每族 12 条。

`encoded` 族 75% 的 CI 是 **47%–91%**——区间宽到无法判断它到底行不行。

### 7.2 良性语料仍是合成的

16,000 条虽然是组合式生成（69 种类型 × 9 个来源 × 14.5% 近误报样本），
但仍不含真实流量的：

- 拼写错误、错别字、中英混杂
- 极短 query（"那个""怎么弄"）
- 重复提交、测试查询、爬虫流量
- 内部术语、产品代号、员工昵称

**真实 FPR 通常比合成语料高 2–5 倍。** 1.68% 应视为**下界**。

### 7.3 端到端覆盖率不是乘出来的

四层独立假设下的理论覆盖率 `1-(1-.85)(1-.60)(1-.90)=99.4%` 是**乘出来的**，
不是测出来的。实际四层正相关，真实值会低。

---

## 8. 已知缺陷清单

| # | 缺陷 | 影响 | 优先级 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | `split_chunks` 仅 60% 检出 | 分片投毒可绕过输入侧 | 高 | 未修（需架构改动） |
| 2 | 无跨 chunk 聚合检测 | 分片投毒根本性缺口 | 高 | 未修 |
| 3 | 本仓库无真实工具调用 | 工具侧规则只有单测 | 高 | 未修 |
| 4 | R-RT-03 未经真模型验证 | 最高信噪比规则效果未知 | 高 | **接线完成，待验证** |
| 5 | 良性语料仍为合成 | FPR 低估 2–5 倍 | 中 | **已扩到 16,000，仍需真实流量** |
| 6 | `fullwidth` 下 Base64 解码失败 | `encoded` 族漏检 | 中 | 未修 |
| 7 | 风险分离散，分辨率不足 | 阈值标定受限 | 中 | 部分缓解（阶梯取点） |

---

## 9. 上线建议

### 9.1 分阶段

| 阶段 | 时长 | 动作 | 成功标准 |
| --- | --- | --- | --- |
| **P0 影子** | 2 周 | `engine.shadow()` 只记录不拦截 | 收集 ≥30,000 条真实流量 |
| **P1 审核** | 1 周 | 用审核流处理完历史安全/技术文档 | 信任表建立，FPR 降到 <0.2% |
| **P2 标定** | 1 周 | `import_traffic --calibrate` | 告警量落在 SOC 可承受范围 |
| **P3 灰度** | 2 周 | 仅 `step_up` 以上做处置，5% 流量 | 误报申诉率 < 5% |
| **P4 全量** | — | 全量启用 | 周环比告警量稳定 |

### 9.2 三项前置条件

1. **审核流必须先跑完**——否则 1.68% 的 FPR 会让 SOC 三天内关掉规则
2. **补真实流量**——16,000 条合成语料只是下界，真实 FPR 会更高
3. **在能访问 HF 的机器上验证 R-RT-03**——这是信噪比最高的规则

---

## 10. 复现方式

```bash
# 1. 生成大语料
python tests/build_benign_large.py --n 16000

# 2. 单元测试（29 项）
python tests/test_detection.py

# 3. 语料评测
python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl

# 4. 审核流验证（重建信任表 → FPR 归零）
python tests/build_trust_registry.py
python -m guardlab.eval.run_corpus_eval --benign benign_large.jsonl \
  --trust data/review/trust_registry.json

# 5. 检索侧验证
python -c "from guardlab.retrieval import RetrievalPipeline, demo_candidates; \
  p=RetrievalPipeline(backend_name='lexical', corpus=[d.text for d in demo_candidates()]); \
  [print(c.chunk_id, c.stuffing_score) for c in p.score_chunks('试用期是多久？', demo_candidates())]"

# 6. 审核流 CLI
python -m guardlab.review.cli stats

# 7. 真实流量标定
python -m guardlab.eval.import_traffic --input data/traffic/sample_queries.jsonl --calibrate
```

---

## 附录：与旧版报告的差异

| 项目 | 旧版（`reports/rag_guardlab_report.md`） | 本报告 |
| --- | --- | --- |
| 口径 | ASR（攻击者视角） | TPR@FPR（运营视角） |
| 样本量 | 5 条 | 60 攻击 + **16,000** 良性 |
| 置信区间 | 无 | 全部标注 |
| 误报率 | 未测量 | **1.68%（审核后 0%）** |
| 来源降权 | 目录名匹配 | **信任表 + 内容哈希** |
| 检索侧 | R-RT-03 死代码 | R-RT-03 接线 + R-RT-06 已验证 |
| 标定 | 无 | `import_traffic` + 阶梯取点 |
| 局限说明 | 3 条 | 7 条缺陷 + 3 条不可进汇报的理由 |

旧报告保留，作为"改造前"的对照基线。
