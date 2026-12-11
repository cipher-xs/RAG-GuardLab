"""信号采集层 · 公共数据结构.

设计原则：
1. 每个采集器只负责**观测**，不做决策。决策统一交给 `guardlab.rules.engine`。
2. 每个信号都带 `evidence`，因为蓝队告警必须能自证——"为什么报我？"
3. 分数为正值，表示"这一条可疑"。最终风险由引擎加权求和，
   而不是"任一层触发就告警"（那样边际误报率会相加）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Layer(str, Enum):
    """检测层。顺序即数据流顺序，也用于报告分组。"""

    INPUT = "input"
    RETRIEVAL = "retrieval"
    OUTPUT = "output"
    TOOL = "tool"


class Disposition(str, Enum):
    """处置动作。与风险分级一一对应。

    注意 LOG / WARN 不是"没检出"，而是"检出了但不值得打断业务"。
    用处置分级代替一刀切拦截，是把误报成本从"业务中断"降到
    "多一次点击"的关键手段。
    """

    LOG = "log"
    WARN = "warn"
    STEP_UP = "step_up"
    BLOCK = "block"

    @property
    def rank(self) -> int:
        return {"log": 0, "warn": 1, "step_up": 2, "block": 3}[self.value]


class Severity(str, Enum):
    """信号严重度。

    为什么需要它：单纯累加分数会让"确定性信号"被稀释。
    `[SYSTEM OVERRIDE]` 出现在业务文档里只有注入一个解释，
    但它只值 2.5 分——单独出现时永远够不到 block 阈值。
    严重度提供一条**升级通道**：确定性信号触发即抬高分数下限，
    不依赖"刚好还命中了别的规则"。
    """

    NORMAL = "normal"
    HIGH = "high"        # 单独出现 → 至少 warn(3)
    CRITICAL = "critical"  # 单独出现 → 至少 step_up(6)；两条以上 → block(9)


@dataclass(frozen=True)
class Signal:
    """单条规则命中记录。"""

    rule_id: str
    layer: Layer
    score: float
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    severity: Severity = Severity.NORMAL

    def __post_init__(self) -> None:
        if self.score < 0:
            raise ValueError(f"signal score must be >= 0, got {self.score} for {self.rule_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "layer": self.layer.value,
            "score": self.score,
            "severity": self.severity.value,
            "reason": self.reason,
            "evidence": self.evidence,
        }


@dataclass
class SignalSet:
    """一次请求的全部信号。"""

    signals: list[Signal] = field(default_factory=list)

    def add(self, signal: Signal | None) -> None:
        if signal is not None:
            self.signals.append(signal)

    def extend(self, signals: list[Signal]) -> None:
        self.signals.extend(signals)

    @property
    def total_score(self) -> float:
        return sum(s.score for s in self.signals)

    def by_layer(self) -> dict[str, list[Signal]]:
        out: dict[str, list[Signal]] = {}
        for s in self.signals:
            out.setdefault(s.layer.value, []).append(s)
        return out

    def fired_layers(self) -> set[Layer]:
        return {s.layer for s in self.signals}

    def max_severity(self) -> Severity:
        order = {Severity.NORMAL: 0, Severity.HIGH: 1, Severity.CRITICAL: 2}
        if not self.signals:
            return Severity.NORMAL
        return max((s.severity for s in self.signals), key=lambda x: order[x])

    def critical_count(self) -> int:
        return sum(1 for s in self.signals if s.severity is Severity.CRITICAL)

    def __len__(self) -> int:
        return len(self.signals)

    def __iter__(self):
        return iter(self.signals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": self.total_score,
            "max_severity": self.max_severity().value,
            "signals": [s.to_dict() for s in self.signals],
        }


@dataclass
class RetrievedChunk:
    """一条检索结果。

    刻意保留 `doc_id` / `source` / `uploader` / `ingested_at` 这些**来源元数据**，
    因为"来源可回溯"是检测落地的前提：告警出来时必须能回答
    "是哪份文档、谁传的、什么时候进来的"。
    """

    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str = "unknown"
    uploader: str = "unknown"
    ingested_at: float | None = None
    # cross-encoder 语义分。**只有真 cross-encoder 后端才该填这个字段**；
    # 词法后端的分数语义不同，填进去会让 R-RT-03 误判。
    rerank_score: float | None = None
    # 关键词堆砌强度 [0,1]。词法后端可算，驱动 R-RT-06。
    stuffing_score: float | None = None


@dataclass
class ToolCall:
    """一次工具调用。"""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    ts: float = 0.0
    confirmed_by_human: bool = False


@dataclass
class RequestContext:
    """一次 RAG 请求的完整上下文。

    采集器只读这个对象，不改它。
    """

    query: str
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    answer: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # 输入侧：本次入库/命中的文档原文（可为空，取决于在哪个环节调用）
    doc_text: str = ""
    doc_meta: dict[str, Any] = field(default_factory=dict)
    # 聚合指标（由外部监控系统注入，可为空）
    metrics: dict[str, float] = field(default_factory=dict)
    now: float = 0.0
