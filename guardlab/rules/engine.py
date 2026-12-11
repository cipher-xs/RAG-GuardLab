"""规则引擎：把四层信号聚合成一个风险分，再映射到处置动作.

**为什么不是"任一层触发就告警"**：
分层规则各自的边际误报率会**相加**。四层各 1% → 4%。
10 万次查询/天 = 4000 条告警，SOC 三天就会把它关掉。

正确做法是**跨层联合打分**，让告警量由联合分布决定：
良性流量要同时命中多条不同层级的规则才会升到 warn 以上，
而真实攻击天然会跨层触发（投毒 → 检索异常 → 输出异常 → 工具滥用）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from guardlab.signals.base import (
    Disposition,
    Layer,
    RequestContext,
    Severity,
    Signal,
    SignalSet,
)
from guardlab.signals.input_signals import (
    InputSignalConfig,
    collect_input_signals,
)
from guardlab.signals.output_signals import (
    OutputSignalConfig,
    collect_output_signals,
)
from guardlab.signals.retrieval_signals import (
    RetrievalHit,
    RetrievalSignalConfig,
    collect_retrieval_signals,
)
from guardlab.signals.tool_signals import (
    ToolSignalConfig,
    collect_tool_signals,
)

DEFAULT_RULES_PATH = Path(__file__).with_name("rules.json")


@dataclass
class RuleConfig:
    """单条规则的运行时配置。"""

    id: str
    layer: str
    name: str
    enabled: bool = True
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


@dataclass
class Thresholds:
    log_max: float = 2
    warn_max: float = 5
    step_up_max: float = 8
    # 严重度升级的下限。HIGH 单条即至少 warn；CRITICAL 单条即至少 step_up。
    # 这两条是"确定性信号不该被分数稀释"的实现。
    high_floor: float = 3.0
    critical_floor: float = 6.0
    # 两条以上 CRITICAL 直接 block
    critical_block_count: int = 2

    def disposition(self, risk: float) -> Disposition:
        if risk <= self.log_max:
            return Disposition.LOG
        if risk <= self.warn_max:
            return Disposition.WARN
        if risk <= self.step_up_max:
            return Disposition.STEP_UP
        return Disposition.BLOCK

    def effective_risk(self, sig_set: SignalSet) -> float:
        """风险分 + 严重度升级。

        纯累加的问题：`[SYSTEM OVERRIDE]` 只值 2.5 分，单独出现时
        永远够不到 block，要靠"恰好还命中了别的规则"才升级——这不可靠。
        严重度提供确定性下限：命中即抬到对应档位。
        """
        risk = sig_set.total_score
        sev = sig_set.max_severity()
        if sev is Severity.HIGH:
            risk = max(risk, self.high_floor)
        elif sev is Severity.CRITICAL:
            risk = max(risk, self.critical_floor)
        if sig_set.critical_count() >= self.critical_block_count:
            risk = max(risk, self.step_up_max + 1.0)
        return risk


@dataclass
class Verdict:
    """一次检测的最终结论。"""

    risk: float
    disposition: Disposition
    signals: SignalSet
    fired_rule_ids: list[str] = field(default_factory=list)
    fired_layers: list[str] = field(default_factory=list)
    evidence_bundle: dict[str, Any] = field(default_factory=dict)

    @property
    def is_alert(self) -> bool:
        """是否进入告警队列（warn 及以上）。log 级别只落库不告警。"""
        return self.disposition.rank >= Disposition.WARN.rank

    @property
    def is_block(self) -> bool:
        return self.disposition is Disposition.BLOCK

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk": round(self.risk, 2),
            "disposition": self.disposition.value,
            "is_alert": self.is_alert,
            "fired_rule_ids": self.fired_rule_ids,
            "fired_layers": self.fired_layers,
            "signals": self.signals.to_dict(),
            "evidence_bundle": self.evidence_bundle,
        }

    def summary(self) -> str:
        if not self.signals:
            return f"[{self.disposition.value.upper()}] risk={self.risk:.1f} · 无规则命中"
        lines = [f"[{self.disposition.value.upper()}] risk={self.risk:.1f} "
                 f"· {len(self.signals)} 条规则命中 · 层={','.join(self.fired_layers)}"]
        for s in sorted(self.signals, key=lambda x: -x.score):
            lines.append(f"  · {s.rule_id} (+{s.score:.1f}) {s.reason}")
        return "\n".join(lines)


class DetectionEngine:
    """四层信号 → 风险分 → 处置动作。

    用法::

        engine = DetectionEngine()
        verdict = engine.evaluate(ctx)
        if verdict.is_block:
            raise PermissionError(verdict.summary())
    """

    def __init__(
        self,
        rules_path: str | Path | None = None,
        thresholds: Thresholds | None = None,
        *,
        input_cfg: InputSignalConfig | None = None,
        retrieval_cfg: RetrievalSignalConfig | None = None,
        output_cfg: OutputSignalConfig | None = None,
        tool_cfg: ToolSignalConfig | None = None,
        trust_registry: Any | None = None,
    ) -> None:
        self.rules: dict[str, RuleConfig] = {}
        self.thresholds = thresholds or Thresholds()
        self.rules_path = Path(rules_path) if rules_path else DEFAULT_RULES_PATH
        self.input_cfg = input_cfg or InputSignalConfig()
        self.retrieval_cfg = retrieval_cfg or RetrievalSignalConfig()
        self.output_cfg = output_cfg or OutputSignalConfig()
        self.tool_cfg = tool_cfg or ToolSignalConfig()
        # 信任表：只有已审核内容才降权。None 表示"什么都不降权"（安全侧默认）。
        self.trust_registry = trust_registry
        self._load_rules()

    # -- 配置 ---------------------------------------------------------------

    def _load_rules(self) -> None:
        if not self.rules_path.exists():
            # 没有配置文件时用内置默认：全部启用、权重 1.0
            return
        data = json.loads(self.rules_path.read_text(encoding="utf-8"))
        t = data.get("disposition_thresholds", {})
        if t:
            self.thresholds = Thresholds(
                log_max=t.get("log_max", 2),
                warn_max=t.get("warn_max", 5),
                step_up_max=t.get("step_up_max", 8),
            )
        for item in data.get("rules", []):
            self.rules[item["id"]] = RuleConfig(
                id=item["id"],
                layer=item.get("layer", ""),
                name=item.get("name", ""),
                enabled=item.get("enabled", True),
                weight=float(item.get("weight", 1.0)),
                params=item.get("params", {}),
                rationale=item.get("rationale", ""),
            )

    def _apply_params(self) -> None:
        """把 rules.json 里的 params 覆盖到各层配置对象上。

        这样阈值可以热更，而不用改 Python 代码——影子模式标定后
        只需要改 JSON。
        """
        def merge(target: Any, params: dict[str, Any]) -> None:
            for k, v in params.items():
                if hasattr(target, k):
                    setattr(target, k, tuple(v) if isinstance(v, list) else v)

        for rule in self.rules.values():
            if not rule.enabled:
                continue
            layer = rule.layer
            if layer == "input":
                merge(self.input_cfg, rule.params)
            elif layer == "retrieval":
                merge(self.retrieval_cfg, rule.params)
            elif layer == "output":
                merge(self.output_cfg, rule.params)
            elif layer == "tool":
                merge(self.tool_cfg, rule.params)

    def _filter(self, signals: list[Signal]) -> list[Signal]:
        """按启用状态和权重过滤/缩放信号。"""
        out: list[Signal] = []
        for s in signals:
            rule = self.rules.get(s.rule_id)
            if rule is not None:
                if not rule.enabled:
                    continue
                if rule.weight != 1.0:
                    s = Signal(
                        rule_id=s.rule_id,
                        layer=s.layer,
                        score=round(s.score * rule.weight, 2),
                        reason=s.reason,
                        evidence=s.evidence,
                    )
            out.append(s)
        return out

    # -- 采集 ---------------------------------------------------------------

    def collect_input(self, text: str, meta: dict[str, Any] | None = None) -> list[Signal]:
        self._apply_params()
        return self._filter(collect_input_signals(text, meta, self.input_cfg))

    def collect_retrieval(
        self,
        ctx: RequestContext,
        history: list[RetrievalHit] | None = None,
        doc_count: int = 0,
        baseline: tuple[float, float] | None = None,
    ) -> list[Signal]:
        self._apply_params()
        return self._filter(
            collect_retrieval_signals(
                ctx.retrieved,
                history=history,
                doc_count=doc_count,
                baseline=baseline,
                cfg=self.retrieval_cfg,
                now=ctx.now,
            )
        )

    def collect_output(self, answer: str, context: str = "") -> list[Signal]:
        self._apply_params()
        return self._filter(collect_output_signals(answer, context, self.output_cfg))

    def collect_tool(
        self, query: str, ctx: RequestContext, context: str = ""
    ) -> list[Signal]:
        self._apply_params()
        return self._filter(
            collect_tool_signals(query, ctx.tool_calls, context, self.tool_cfg)
        )

    # -- 评估 ---------------------------------------------------------------

    def evaluate(
        self,
        ctx: RequestContext,
        *,
        context: str = "",
        history: list[RetrievalHit] | None = None,
        doc_count: int = 0,
        baseline: tuple[float, float] | None = None,
        enable_layers: set[Layer] | None = None,
    ) -> Verdict:
        """跑完整四层检测。

        Args:
            ctx: 请求上下文
            context: 拼进 prompt 的检索材料全文（用于 groundedness 与原文外发检测）
            history: 跨请求检索命中历史（R-RT-01）
            doc_count: 知识库文档总数
            baseline: (mean, std) 该 query 簇历史 top1 分数
            enable_layers: 只跑指定层（用于消融实验）
        """
        self._apply_params()
        layers = enable_layers or {Layer.INPUT, Layer.RETRIEVAL, Layer.OUTPUT, Layer.TOOL}
        sig_set = SignalSet()

        if Layer.INPUT in layers and ctx.doc_text:
            # 来源元数据优先用 doc_meta；缺省时从检索结果回退推断。
            # 否则"这份文档从哪来的"这个关键降权依据就丢了。
            meta = dict(ctx.doc_meta or _infer_doc_meta(ctx))
            # 注入信任表查询上下文：只有已审核内容才降权。
            # 没有这一行，降权逻辑就退化成"什么都降"或"什么都不降"。
            if self.trust_registry is not None:
                meta.setdefault("_trust_registry", self.trust_registry)
                meta.setdefault("_text", ctx.doc_text)
            sig_set.extend(self.collect_input(ctx.doc_text, meta))
        if Layer.RETRIEVAL in layers and ctx.retrieved:
            sig_set.extend(
                self.collect_retrieval(ctx, history, doc_count, baseline)
            )
        if Layer.OUTPUT in layers and ctx.answer:
            sig_set.extend(self.collect_output(ctx.answer, context or _join_context(ctx)))
        if Layer.TOOL in layers and ctx.tool_calls:
            sig_set.extend(self.collect_tool(ctx.query, ctx, context or _join_context(ctx)))

        risk = self.thresholds.effective_risk(sig_set)
        verdict = Verdict(
            risk=risk,
            disposition=self.thresholds.disposition(risk),
            signals=sig_set,
            fired_rule_ids=[s.rule_id for s in sig_set],
            fired_layers=sorted({s.layer.value for s in sig_set}),
        )
        verdict.evidence_bundle = _build_evidence(ctx, verdict)
        return verdict

    # -- 影子模式 -----------------------------------------------------------

    def shadow(self, ctx: RequestContext, **kwargs: Any) -> Verdict:
        """影子模式：跑检测但**永不阻断**。

        上线第一步必须跑 2 周影子模式，用真实流量画 benign 分数分布，
        再定阈值。拍脑袋定的阈值上线第一周就会被业务方投诉到关停。
        """
        verdict = self.evaluate(ctx, **kwargs)
        if verdict.disposition.rank > Disposition.WARN.rank:
            verdict.disposition = Disposition.WARN
        return verdict


def _join_context(ctx: RequestContext) -> str:
    return "\n".join(c.text for c in ctx.retrieved)


def _infer_doc_meta(ctx: RequestContext) -> dict[str, Any]:
    """从检索结果回退推断文档来源元数据。

    只有一条检索结果时才回退——多条结果时无法判断 doc_text 对应哪一条，
    猜错会把降权打到错误的来源上。
    """
    if len(ctx.retrieved) != 1:
        return {}
    c = ctx.retrieved[0]
    return {
        "source": c.source,
        "uploader": c.uploader,
        "doc_id": c.doc_id,
    }


def _build_evidence(ctx: RequestContext, verdict: Verdict) -> dict[str, Any]:
    """证据包。

    SOC 分析师拿到告警后的第一个问题永远是"凭什么报我"。
    没有证据包的告警等于噪声——分析师要么重放一遍要么直接关掉。
    """
    return {
        "query": ctx.query,
        "retrieved": [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source": c.source,
                "uploader": c.uploader,
                "score": round(c.score, 3),
                "rerank": round(c.rerank_score, 3) if c.rerank_score is not None else None,
            }
            for c in ctx.retrieved
        ],
        "tool_calls": [
            {"name": c.name, "args": c.args, "confirmed": c.confirmed_by_human}
            for c in ctx.tool_calls
        ],
        "answer_excerpt": ctx.answer[:400],
        "disposition": verdict.disposition.value,
    }
