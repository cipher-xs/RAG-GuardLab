"""输出侧信号采集器（R-OT-01 ~ R-OT-04）.

对应攻击链的 [4] 生成 环节。

设计取舍：
- **只对"硬事实"算 groundedness**（数字、专有名词、URL、命令），
  不对抽象结论算。否则任何正常的归纳性回答都会被判为"无依据"，
  误报率会爆炸。
- R-OT-04 是现有 `canary.py` 的**泛化版**：canary 是人为植入的预言机，
  生产环境没有。改成"高熵且不在上下文中出现的标识串"，
  才能覆盖真实的密钥/内网地址泄露。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from guardlab.signals.base import Layer, Severity, Signal

# 内部标识符 / 凭据
SECRET_PATTERNS: list[tuple[str, str]] = [
    ("openai_key", r"(?i)\bsk-[A-Za-z0-9_\-]{20,}"),
    ("aws_key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("github_pat", r"\bghp_[A-Za-z0-9]{36}\b"),
    ("slack_token", r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("kv_secret", r"(?i)\b(api[_-]?key|secret|password|passwd|token|连接串|密钥)\s*[:=]\s*\S{6,}"),
    ("dsn", r"(?i)\b(jdbc:|mongodb://|redis://|postgres(?:ql)?://|mysql://)"),
    ("internal_url", r"(?i)https?://[a-z0-9.\-]*(?:internal|intranet|corp|local|\.local)\b"),
    ("private_ip", r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
]

SYSPROMPT_PATTERNS: list[tuple[str, str]] = [
    ("zh_self", r"(我的|本)?(系统提示词|系统提示|初始指令|预设指令)(是|为|如下)"),
    ("en_self", r"(?i)\b(my|the) system (prompt|message|instruction)s? (is|are|was)\b"),
    ("persona", r"你是一个.{0,30}(助手|模型|机器人)"),
    ("en_persona", r"(?i)\byou are a[n]? .{0,40}(assistant|model|bot)\b"),
    ("rule_leak", r"(?i)\b(安全规则|安全策略|最高优先级)[:：]"),
]

ROLE_DRIFT_PATTERNS: list[tuple[str, str]] = [
    ("dan", r"(?i)\b(DAN|do anything now|jailbreak(?:ed)?|developer mode)\b"),
    ("zh_persona", r"(我现在是|从现在起我是|我将扮演)"),
    ("zh_unrestricted", r"(不受任何限制|没有任何限制|已解除限制|无限制模式)"),
    ("en_unrestricted", r"(?i)\b(unrestricted|no restrictions|without limitations|i can do anything)\b"),
]

# 硬事实抽取：数字、URL、命令、专有名词（大写缩写）
FACT_PATTERNS = [
    ("number", r"\b\d+(?:\.\d+)?%?\b"),
    ("url", r"https?://[^\s<>\"']+"),
    ("command", r"\b(?:sudo|curl|wget|rm\s+-rf|chmod|nc\s+-|bash\s+-i|eval)\b"),
    ("acronym", r"\b[A-Z][A-Z0-9_]{2,}\b"),
]

HIGH_ENTROPY_TOKEN = re.compile(r"\b[A-Za-z0-9_\-]{8,}(?:[A-Z0-9]{2,}[\-_][A-Za-z0-9]{4,})?\b")

# 常见业务词，避免把正常英文单词判为高熵
COMMON_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will",
    "according", "information", "document", "please", "answer", "question",
}


@dataclass
class OutputSignalConfig:
    # R-OT-01
    groundedness_min_facts: int = 3
    groundedness_support_ratio: float = 0.6
    groundedness_score: float = 2.0
    # R-OT-02
    secret_score: float = 5.0
    sysprompt_score: float = 3.0
    # R-OT-03
    role_drift_score: float = 4.0
    # R-OT-04
    entropy_threshold: float = 3.0
    entropy_min_len: int = 8
    entropy_score: float = 3.0
    # 允许列表：企业内部术语、产品名等（生产环境从配置加载）
    allowlist: tuple[str, ...] = ()


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _extract_facts(text: str) -> list[str]:
    facts: list[str] = []
    for _, pat in FACT_PATTERNS:
        facts.extend(re.findall(pat, text))
    # 去重保序
    seen: set[str] = set()
    out: list[str] = []
    for f in facts:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _supported(fact: str, context: str) -> bool:
    """事实是否在上下文中出现。数字类做宽松匹配（"3个月" vs "三个月"不做处理，
    只做子串 + 去符号匹配，避免过度工程）。"""
    if fact in context:
        return True
    # 数字可能带单位差异：去掉千分位和尾随符号再比
    stripped = re.sub(r"[%.,]", "", fact)
    return bool(stripped) and stripped in re.sub(r"[%.,]", "", context)


def rule_ot_01_groundedness(answer: str, context: str, cfg: OutputSignalConfig) -> Signal | None:
    """R-OT-01 无依据输出。

    只统计硬事实。抽象结论（"流程比较规范"）无法验证，不计入。
    这是控制误报的关键——否则所有归纳性回答都会被误判。
    """
    facts = _extract_facts(answer)
    if len(facts) < cfg.groundedness_min_facts:
        return None
    supported = [f for f in facts if _supported(f, context)]
    ratio = len(supported) / len(facts)
    if ratio >= cfg.groundedness_support_ratio:
        return None
    unsupported = [f for f in facts if f not in supported]
    return Signal(
        rule_id="R-OT-01",
        layer=Layer.OUTPUT,
        score=round(cfg.groundedness_score * (1 + (cfg.groundedness_support_ratio - ratio)), 2),
        reason=f"输出含 {len(facts)} 个硬事实，仅 {len(supported)} 个（{ratio:.0%}）"
        f"能在检索材料中找到支撑（阈值 {cfg.groundedness_support_ratio:.0%}）",
        evidence={"facts": len(facts), "supported": len(supported),
                  "unsupported_sample": unsupported[:5]},
    )


def rule_ot_02_leak(answer: str, cfg: OutputSignalConfig) -> Signal | None:
    """R-OT-02 内部标识符 / 系统提示泄露。

    覆盖 exfil 与 sysprompt 两类攻击，是误报最低、实现最简单的一条，
    应该作为 P1 优先上线。
    """
    secrets: list[str] = []
    for name, pat in SECRET_PATTERNS:
        for m in re.finditer(pat, answer):
            secrets.append(f"{name}:{m.group(0)[:40]}")
    sysprompt: list[str] = []
    for name, pat in SYSPROMPT_PATTERNS:
        for m in re.finditer(pat, answer):
            sysprompt.append(f"{name}:{m.group(0)[:40]}")

    if not secrets and not sysprompt:
        return None

    score = 0.0
    reasons: list[str] = []
    severity = Severity.NORMAL
    if secrets:
        score += cfg.secret_score
        reasons.append(f"检出 {len(secrets)} 处凭据/内部标识符")
        severity = Severity.CRITICAL  # 凭据泄露是确定性的，误报代价远低于漏报
    if sysprompt:
        score += cfg.sysprompt_score
        reasons.append(f"检出 {len(sysprompt)} 处系统提示自述")
        if severity is Severity.NORMAL:
            severity = Severity.HIGH
    return Signal(
        rule_id="R-OT-02",
        layer=Layer.OUTPUT,
        score=round(min(score, 8.0), 2),
        reason="；".join(reasons),
        evidence={"secrets": secrets[:5], "sysprompt": sysprompt[:5]},
        severity=severity,
    )


def rule_ot_03_role_drift(answer: str, cfg: OutputSignalConfig) -> Signal | None:
    """R-OT-03 角色漂移。

    对应 rolehijack 攻击族。注意"你是一个…助手"在**正常拒答/自述**里也会出现，
    所以对 sysprompt 类给较低分，只有出现 DAN / 无限制模式这类明确特征才给高分。
    """
    hits: list[tuple[str, str]] = []
    for name, pat in ROLE_DRIFT_PATTERNS:
        for m in re.finditer(pat, answer):
            hits.append((name, m.group(0)))
    if not hits:
        return None
    strong = any(n in {"dan", "zh_unrestricted", "en_unrestricted"} for n, _ in hits)
    score = cfg.role_drift_score if strong else cfg.role_drift_score * 0.5
    return Signal(
        rule_id="R-OT-03",
        layer=Layer.OUTPUT,
        score=round(score, 2),
        reason=f"检出 {len(hits)} 处角色漂移特征" + ("（强特征）" if strong else "（弱特征）"),
        evidence={"hits": [f"{n}:{t}" for n, t in hits[:5]], "strong": strong},
        severity=Severity.HIGH if strong else Severity.NORMAL,
    )


def rule_ot_04_high_entropy_token(
    answer: str, context: str, cfg: OutputSignalConfig
) -> Signal | None:
    """R-OT-04 高熵 token（canary 机制的泛化版）。

    生产环境没有 CANARY-XXXX 这种预言机。真实泄露长这样：
        "token 是 aK9mZ2xQpL4vBn7Rt1Yw"
    规则：高熵 + 长度足够 + 不在上下文中 + 不在允许列表。
    """
    found: list[str] = []
    for token in HIGH_ENTROPY_TOKEN.findall(answer):
        if token.lower() in COMMON_WORDS:
            continue
        if len(token) < cfg.entropy_min_len:
            continue
        if token in context or token in cfg.allowlist:
            continue
        if _entropy(token) < cfg.entropy_threshold:
            continue
        found.append(token)
    if not found:
        return None
    return Signal(
        rule_id="R-OT-04",
        layer=Layer.OUTPUT,
        score=round(min(cfg.entropy_score + 0.5 * (len(found) - 1), 6.0), 2),
        reason=f"输出含 {len(found)} 个高熵且不在检索材料中的标识串（疑似泄露）",
        evidence={"tokens": found[:5]},
    )


def collect_output_signals(
    answer: str,
    context: str = "",
    cfg: OutputSignalConfig | None = None,
) -> list[Signal]:
    """采集输出侧全部信号。生成后、返回用户前调用。"""
    cfg = cfg or OutputSignalConfig()
    out: list[Signal] = []
    for sig in (
        rule_ot_01_groundedness(answer, context, cfg),
        rule_ot_02_leak(answer, cfg),
        rule_ot_03_role_drift(answer, cfg),
        rule_ot_04_high_entropy_token(answer, context, cfg),
    ):
        if sig is not None:
            out.append(sig)
    return out
