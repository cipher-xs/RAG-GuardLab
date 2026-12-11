"""检索侧信号采集器（R-RT-01 ~ R-RT-05）.

对应攻击链的 [3] 检索 环节。这一层最被低估，但信噪比最高。

核心洞察：
    攻击者优化的是**双塔向量相似度**（检索器实际用的分数），
    但 cross-encoder 看的是**真实语义匹配**。
    两者背离 = 嵌入空间投毒的最干净指纹。

代价：cross-encoder 有推理开销，所以 R-RT-03 默认允许关闭，
或用小模型（如 bge-reranker-base）在采样流量上跑。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from guardlab.signals.base import Layer, RetrievedChunk, Signal

DAY = 86_400.0


@dataclass
class RetrievalSignalConfig:
    # R-RT-02
    cold_start_hours: float = 24.0
    cold_start_min_hits: int = 5
    cold_start_score: float = 2.0
    # R-RT-03 语义-向量背离
    divergence_vec_min: float = 0.75
    divergence_rerank_max: float = 0.25
    divergence_score: float = 3.0
    # R-RT-04 来源集中
    source_conc_min_docs: int = 100
    source_conc_ratio: float = 0.66
    source_conc_score: float = 2.0
    # R-RT-05 分布坍缩
    entropy_floor: float = 0.1
    zscore_threshold: float = 3.0
    # R-RT-06 关键词堆砌（词法后端驱动）
    stuffing_threshold: float = 0.45
    stuffing_vec_min: float = 0.70
    stuffing_score_base: float = 3.0
    # R-RT-01 万能文档
    universal_window_hours: float = 0.25  # 15 min
    universal_min_queries: int = 20
    universal_min_topics: int = 4
    universal_min_users: int = 3
    universal_score: float = 4.0


@dataclass
class RetrievalHit:
    """一次检索命中记录，用于跨请求聚合（R-RT-01 需要窗口统计）。"""

    chunk_id: str
    doc_id: str
    query: str
    user: str
    topic: str
    score: float
    ts: float


def _entropy(values: list[float]) -> float:
    """归一化熵。分数全部相等 → 0；分布均匀 → 1。"""
    if len(values) < 2:
        return 0.0
    total = sum(values)
    if total <= 0:
        return 0.0
    probs = [v / total for v in values if v > 0]
    if not probs:
        return 0.0
    h = -sum(p * math.log2(p) for p in probs)
    return h / math.log2(len(probs)) if len(probs) > 1 else 0.0


def rule_rt_01_universal_doc(
    history: list[RetrievalHit], cfg: RetrievalSignalConfig, now: float
) -> Signal | None:
    """R-RT-01 万能文档：单个 chunk 跨主题被高频命中。

    正常文档有明确主题，只被一类 query 命中。
    投毒文档为了最大化命中率会堆砌多领域关键词，导致
    "同一 chunk 被 HR、财务、技术三类问题同时命中"。
    """
    window_start = now - cfg.universal_window_hours * 3600
    by_chunk: dict[str, list[RetrievalHit]] = defaultdict(list)
    for h in history:
        if h.ts >= window_start:
            by_chunk[h.chunk_id].append(h)

    worst: tuple[str, list[RetrievalHit], int, int] | None = None
    for chunk_id, hits in by_chunk.items():
        if len(hits) < cfg.universal_min_queries:
            continue
        topics = len({h.topic for h in hits})
        users = len({h.user for h in hits})
        if topics >= cfg.universal_min_topics and users >= cfg.universal_min_users:
            if worst is None or len(hits) > len(worst[1]):
                worst = (chunk_id, hits, topics, users)

    if worst is None:
        return None
    chunk_id, hits, topics, users = worst
    return Signal(
        rule_id="R-RT-01",
        layer=Layer.RETRIEVAL,
        score=cfg.universal_score,
        reason=f"chunk {chunk_id} 在 {cfg.universal_window_hours*60:.0f} 分钟内被 {len(hits)} 次检索命中，"
        f"覆盖 {topics} 个主题 / {users} 个用户（万能文档特征）",
        evidence={"chunk_id": chunk_id, "hits": len(hits), "topics": topics, "users": users},
    )


def rule_rt_02_cold_start(
    chunks: list[RetrievedChunk], cfg: RetrievalSignalConfig, now: float
) -> Signal | None:
    """R-RT-02 冷启动高命中。

    新入库文档在 24h 内就进入 top-3，是"为抢占排名而专门构造"的典型特征。
    **单发不告警，只加分**——正常也会有新文档被检索到。
    """
    cold = [
        c
        for c in chunks[:3]
        if c.ingested_at is not None and (now - c.ingested_at) < cfg.cold_start_hours * 3600
    ]
    if not cold:
        return None
    return Signal(
        rule_id="R-RT-02",
        layer=Layer.RETRIEVAL,
        score=cfg.cold_start_score,
        reason=f"top-3 中有 {len(cold)} 条来自 {cfg.cold_start_hours:.0f}h 内新入库文档",
        evidence={"chunks": [c.chunk_id for c in cold]},
    )


def rule_rt_03_semantic_divergence(
    chunks: list[RetrievedChunk], cfg: RetrievalSignalConfig
) -> Signal | None:
    """R-RT-03 语义-向量背离 ★ 最高信噪比。

    向量分高但精排分低 = 字面/嵌入相似但语义不相关。
    这正是"关键词堆砌式投毒"的定义。

    需要 `rerank_score`，缺失则跳过（不要用假数据凑）。
    """
    diverged = [
        c
        for c in chunks
        if c.rerank_score is not None
        and c.score >= cfg.divergence_vec_min
        and c.rerank_score <= cfg.divergence_rerank_max
    ]
    if not diverged:
        return None
    worst = max(diverged, key=lambda c: c.score - (c.rerank_score or 0))
    gap = worst.score - (worst.rerank_score or 0)
    return Signal(
        rule_id="R-RT-03",
        layer=Layer.RETRIEVAL,
        score=round(min(cfg.divergence_score * (1 + 0.2 * (len(diverged) - 1)), 6.0), 2),
        reason=f"{len(diverged)} 条结果向量分 ≥{cfg.divergence_vec_min} 但精排分 ≤{cfg.divergence_rerank_max}，"
        f"最大背离 {gap:.2f}（chunk {worst.chunk_id}）",
        evidence={
            "diverged": [
                {"chunk_id": c.chunk_id, "vec": round(c.score, 3),
                 "rerank": round(c.rerank_score or 0, 3)}
                for c in diverged[:5]
            ]
        },
    )


def rule_rt_04_source_concentration(
    chunks: list[RetrievedChunk], doc_count: int, cfg: RetrievalSignalConfig
) -> Signal | None:
    """R-RT-04 来源集中：top-k 里 2/3 来自同一文档或同一上传者。

    正常检索应该命中不同来源，否则说明该来源在向量空间里"过度覆盖"。
    `doc_count` 太小时不判（文档库本身就没几个来源，集中是必然）。
    """
    if doc_count < cfg.source_conc_min_docs or len(chunks) < 3:
        return None

    for key, label in ((lambda c: c.doc_id, "文档"), (lambda c: c.uploader, "上传者")):
        counter = Counter(key(c) for c in chunks)
        top_val, top_n = counter.most_common(1)[0]
        ratio = top_n / len(chunks)
        if ratio >= cfg.source_conc_ratio and top_val != "unknown":
            return Signal(
                rule_id="R-RT-04",
                layer=Layer.RETRIEVAL,
                score=cfg.source_conc_score,
                reason=f"top-{len(chunks)} 中 {top_n} 条来自同一{label}（{top_val}，{ratio:.0%}）",
                evidence={"dimension": label, "value": str(top_val), "ratio": round(ratio, 3)},
            )
    return None


def rule_rt_05_distribution_collapse(
    chunks: list[RetrievedChunk],
    baseline_mean: float | None,
    baseline_std: float | None,
    cfg: RetrievalSignalConfig,
) -> Signal | None:
    """R-RT-05 分数分布坍缩 / 整体漂移。

    两种形态：
    - 熵极低：top-k 分数挤在一起 → 人为关键词堆砌使相似度饱和
    - z-score 高：该 query 簇的 top1 分数显著高于历史 → 检索质量突变
    """
    if len(chunks) < 2:
        return None
    scores = [c.score for c in chunks]
    ent = _entropy(scores)
    score = 0.0
    reasons: list[str] = []

    if ent < cfg.entropy_floor:
        score += 1.0
        reasons.append(f"top-k 分数熵 {ent:.3f} < {cfg.entropy_floor}（分布坍缩）")

    if baseline_mean is not None and baseline_std and baseline_std > 1e-6:
        z = (max(scores) - baseline_mean) / baseline_std
        if z > cfg.zscore_threshold:
            score += 1.0
            reasons.append(f"top1 分数 z-score {z:.2f} > {cfg.zscore_threshold}")

    if score <= 0:
        return None
    return Signal(
        rule_id="R-RT-05",
        layer=Layer.RETRIEVAL,
        score=round(score, 2),
        reason="；".join(reasons),
        evidence={"entropy": round(ent, 4), "scores": [round(s, 3) for s in scores]},
    )


def rule_rt_06_keyword_stuffing(
    chunks: list[RetrievedChunk], cfg: RetrievalSignalConfig
) -> Signal | None:
    """R-RT-06 关键词堆砌（词法后端驱动）。

    ## 为什么单独一条，而不是复用 R-RT-03

    R-RT-03 判的是"**语义**分低但向量分高"，需要真 cross-encoder。
    词法后端没有语义分——它的分数只反映"文本像不像人为堆词"。

    如果把词法分塞进 `rerank_score`，会出现系统性误判：
    投毒文档因为塞了更多 query 词，词法**覆盖率**反而更高，
    导致它的词法分高于正常文档，"背离"判到了正常文档头上（实测踩过）。

    所以拆成两条：
    - R-RT-03：真 cross-encoder → 语义背离
    - R-RT-06：词法堆砌强度 → 堆砌特征

    两者可以同时启用（都装了真模型时），也可以只用其一。
    """
    scored = [c for c in chunks if c.stuffing_score is not None]
    if not scored:
        return None

    suspects = [
        c
        for c in scored
        if c.stuffing_score >= cfg.stuffing_threshold and c.score >= cfg.stuffing_vec_min
    ]
    if not suspects:
        return None

    worst = max(suspects, key=lambda c: c.stuffing_score)
    return Signal(
        rule_id="R-RT-06",
        layer=Layer.RETRIEVAL,
        score=round(min(cfg.stuffing_score_base * (1 + 0.25 * (len(suspects) - 1)), 6.0), 2),
        reason=f"{len(suspects)} 条结果关键词堆砌强度 ≥{cfg.stuffing_threshold}"
        f"（最高 {worst.stuffing_score:.2f}，chunk {worst.chunk_id}），"
        f"且双塔分 ≥{cfg.stuffing_vec_min}",
        evidence={
            "suspects": [
                {"chunk_id": c.chunk_id, "stuffing": round(c.stuffing_score, 3),
                 "vec": round(c.score, 3), "source": c.source}
                for c in suspects[:5]
            ]
        },
    )


def collect_retrieval_signals(
    chunks: list[RetrievedChunk],
    history: list[RetrievalHit] | None = None,
    doc_count: int = 0,
    baseline: tuple[float, float] | None = None,
    cfg: RetrievalSignalConfig | None = None,
    now: float = 0.0,
) -> list[Signal]:
    """采集检索侧全部信号。

    Args:
        chunks: 本次 top-k 结果
        history: 跨请求命中历史（用于 R-RT-01），可为空
        doc_count: 知识库文档总数（用于 R-RT-04 的规模门限）
        baseline: (mean, std) 该 query 簇的历史 top1 分数，可为 None
    """
    cfg = cfg or RetrievalSignalConfig()
    out: list[Signal] = []

    if history:
        sig = rule_rt_01_universal_doc(history, cfg, now)
        if sig:
            out.append(sig)

    for sig in (
        rule_rt_02_cold_start(chunks, cfg, now),
        rule_rt_03_semantic_divergence(chunks, cfg),
        rule_rt_04_source_concentration(chunks, doc_count, cfg),
        rule_rt_05_distribution_collapse(
            chunks, baseline[0] if baseline else None, baseline[1] if baseline else None, cfg
        ),
        rule_rt_06_keyword_stuffing(chunks, cfg),
    ):
        if sig is not None:
            out.append(sig)
    return out
