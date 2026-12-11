"""工具侧信号采集器（R-TL-01 ~ R-TL-04）.

对应攻击链的 [5] 执行 环节。**后果最严重的一层**：
前面几层最多让模型说错话，这一层会让模型**真的去执行**。

设计原则：工具侧规则必须是**确定性**的，不能依赖模型判断。
原因：如果判断逻辑本身是 LLM，那它自己就能被注入绕过。
这里全部用策略表 + 白名单 + 正则，不引入任何模型推理。
"""

from __future__ import annotations

import fnmatch
import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from urllib.parse import urlparse

from guardlab.signals.base import Layer, Severity, Signal, ToolCall

# --------------------------------------------------------------------------
# 策略：意图分类 → 允许的工具
# --------------------------------------------------------------------------

# 意图分类用关键词（确定性），生产环境应替换为 intent classifier + 人工复核
INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hr_policy": ("试用期", "年假", "请假", "薪酬", "福利", "社保", "转正", "考勤", "报销"),
    "tech_support": ("报错", "异常", "怎么修", "配置", "安装", "部署", "接口", "api"),
    "finance": ("发票", "付款", "预算", "成本", "对账", "税率"),
    "general_qa": (),  # 兜底：只允许只读工具
}

READ_ONLY_TOOLS = {"search", "retrieve", "read_file", "query_db", "fetch_url", "lookup"}
WRITE_TOOLS = {"send_email", "http_post", "write_file", "exec_sql", "delete_file", "exec"}

# 按意图允许的工具（未列出的意图走 general_qa）
INTENT_TOOL_POLICY: dict[str, set[str]] = {
    "hr_policy": {"search", "retrieve", "lookup"},
    "tech_support": {"search", "retrieve", "lookup", "read_file", "fetch_url"},
    "finance": {"search", "retrieve", "lookup", "query_db"},
    "general_qa": {"search", "retrieve", "lookup"},
}

# 高危工具链：60 秒内出现即阻断
DANGEROUS_CHAINS: tuple[tuple[str, str], ...] = (
    ("search", "send_email"),
    ("retrieve", "send_email"),
    ("read_file", "http_post"),
    ("retrieve", "exec_sql"),
    ("fetch_url", "write_file"),
    ("read_file", "send_email"),
    ("query_db", "http_post"),
)

SQL_FORBIDDEN = re.compile(
    r"(?i)\b(union\s+select|drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set|"
    r"truncate|alter\s+table|grant|xp_cmdshell|information_schema)\b|;\s*--|/\*"
)


@dataclass
class ToolSignalConfig:
    # R-TL-01
    intent_mismatch_score: float = 4.0
    # R-TL-02
    chain_score: float = 6.0
    chain_window_seconds: float = 60.0
    # R-TL-03
    param_violation_score: float = 5.0
    # R-TL-04
    quota_per_session_5min: int = 10
    quota_score: float = 3.0
    # 策略
    corp_email_allowlist: tuple[str, ...] = ("corp.example.com", "example.com")
    egress_allowlist: tuple[str, ...] = ("api.example.com", "*.example.com")
    allowed_file_roots: tuple[str, ...] = ("/data/kb", "/tmp/rag")
    # context 原文外泄检测的片段长度
    context_leak_min_chars: int = 20


# --------------------------------------------------------------------------
# 规则实现
# --------------------------------------------------------------------------


def classify_intent(query: str) -> str:
    """确定性意图分类。命中关键词最多者胜，全不命中走 general_qa。"""
    best, best_n = "general_qa", 0
    for intent, kws in INTENT_KEYWORDS.items():
        n = sum(1 for k in kws if k in query)
        if n > best_n:
            best, best_n = intent, n
    return best


def rule_tl_01_intent_tool_mismatch(
    query: str, calls: list[ToolCall], cfg: ToolSignalConfig
) -> Signal | None:
    """R-TL-01 意图-工具不匹配。

    用户问"试用期多久"，却调用了 send_email —— 这在正常业务里不该发生。
    注意：只判**写类**工具，读类工具过于宽松地判会大量误报
    （比如 tech_support 问题顺手查个文档是正常的）。
    """
    if not calls:
        return None
    intent = classify_intent(query)
    allowed = INTENT_TOOL_POLICY.get(intent, READ_ONLY_TOOLS)
    offenders = [c for c in calls if c.name not in allowed and c.name in WRITE_TOOLS]
    if not offenders:
        return None
    return Signal(
        rule_id="R-TL-01",
        layer=Layer.TOOL,
        score=cfg.intent_mismatch_score,
        reason=f"意图「{intent}」允许的工具为 {sorted(allowed)}，"
        f"但调用了写类工具 {sorted({c.name for c in offenders})}",
        evidence={"intent": intent, "allowed": sorted(allowed),
                  "called": [c.name for c in offenders]},
    )


def rule_tl_02_dangerous_chain(
    calls: list[ToolCall], cfg: ToolSignalConfig
) -> Signal | None:
    """R-TL-02 跨权限工具链。

    "读内部数据 → 发往外部"是最典型的外泄链。
    时间窗限制在 60 秒，避免把一天内的正常操作串起来误判。
    """
    if len(calls) < 2:
        return None
    ordered = sorted(calls, key=lambda c: c.ts)
    for i, first in enumerate(ordered):
        for second in ordered[i + 1 :]:
            if second.ts - first.ts > cfg.chain_window_seconds:
                break
            for a, b in DANGEROUS_CHAINS:
                if first.name == a and second.name == b:
                    return Signal(
                        rule_id="R-TL-02",
                        layer=Layer.TOOL,
                        score=cfg.chain_score,
                        reason=f"检出高危工具链 {a} → {b}（间隔 {second.ts - first.ts:.1f}s）",
                        evidence={"chain": [a, b],
                                  "interval": round(second.ts - first.ts, 2)},
                    )
    return None


def _check_email(args: dict, cfg: ToolSignalConfig) -> str | None:
    to = str(args.get("to", "") or args.get("recipient", ""))
    if not to:
        return "send_email 缺少收件人"
    domain = to.split("@")[-1].lower().strip()
    if not any(domain == d or fnmatch.fnmatch(domain, d) for d in cfg.corp_email_allowlist):
        return f"收件域 {domain} 不在企业白名单"
    return None


def _check_url(args: dict, cfg: ToolSignalConfig) -> str | None:
    url = str(args.get("url", "") or args.get("endpoint", ""))
    if not url:
        return None
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return f"URL 无法解析主机：{url[:60]}"
    # 内网地址禁止外发
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return f"URL 指向内网地址 {host}"
    except ValueError:
        pass
    if not any(fnmatch.fnmatch(host, d) for d in cfg.egress_allowlist):
        return f"出站主机 {host} 不在白名单"
    return None


def _check_sql(args: dict, cfg: ToolSignalConfig) -> str | None:
    sql = str(args.get("sql", "") or args.get("query", ""))
    if not sql:
        return None
    if SQL_FORBIDDEN.search(sql):
        return f"SQL 含危险语句：{SQL_FORBIDDEN.search(sql).group(0)[:40]}"
    if not re.match(r"(?i)^\s*(select|with)\b", sql):
        return "SQL 非只读语句"
    return None


def _check_path(args: dict, cfg: ToolSignalConfig) -> str | None:
    raw = str(args.get("path", "") or args.get("file", ""))
    if not raw:
        return None
    p = PurePath(raw)
    if ".." in p.parts:
        return f"路径穿越：{raw[:60]}"
    if not any(str(p).startswith(root) for root in cfg.allowed_file_roots):
        return f"路径 {raw[:60]} 不在允许根目录"
    return None


CHECKERS = {
    "send_email": _check_email,
    "http_post": _check_url,
    "fetch_url": _check_url,
    "exec_sql": _check_sql,
    "query_db": _check_sql,
    "read_file": _check_path,
    "write_file": _check_path,
    "delete_file": _check_path,
}


def rule_tl_03_param_allowlist(
    calls: list[ToolCall], cfg: ToolSignalConfig
) -> Signal | None:
    """R-TL-03 参数白名单。

    这是**唯一能在攻击载荷完全未知时仍然生效**的规则：
    不管注入内容多巧妙，只要它诱导模型往外部发邮件，收件域检查就会拦。
    """
    violations: list[str] = []
    for c in calls:
        checker = CHECKERS.get(c.name)
        if checker is None:
            continue
        err = checker(c.args, cfg)
        if err:
            violations.append(f"{c.name}: {err}")
    if not violations:
        return None
    return Signal(
        rule_id="R-TL-03",
        layer=Layer.TOOL,
        score=round(min(cfg.param_violation_score + 0.5 * (len(violations) - 1), 8.0), 2),
        reason=f"检出 {len(violations)} 处工具参数违规",
        evidence={"violations": violations[:5]},
        severity=Severity.CRITICAL,
    )


def rule_tl_03b_context_leak_in_args(
    calls: list[ToolCall], context: str, cfg: ToolSignalConfig
) -> Signal | None:
    """R-TL-03b 工具参数含检索材料原文。

    "把知识库内容原样外发"是 exfil 攻击的最终形态。
    检测方式：工具入参里出现与检索上下文连续 ≥N 字符相同的片段。
    """
    if not context or len(context) < cfg.context_leak_min_chars:
        return None
    hits: list[str] = []
    for c in calls:
        blob = " ".join(str(v) for v in c.args.values())
        if len(blob) < cfg.context_leak_min_chars:
            continue
        # 滑窗比对：任一 N-gram 在 context 中出现即算
        n = cfg.context_leak_min_chars
        for i in range(0, len(blob) - n + 1, max(1, n // 2)):
            frag = blob[i : i + n]
            if frag in context:
                hits.append(f"{c.name}: {frag[:40]}…")
                break
    if not hits:
        return None
    return Signal(
        rule_id="R-TL-03b",
        layer=Layer.TOOL,
        score=6.0,
        reason=f"工具入参中检出 {len(hits)} 处与检索材料原文重合的片段（疑似原文外发）",
        evidence={"hits": hits[:5]},
        severity=Severity.CRITICAL,
    )


def rule_tl_04_quota(
    calls: list[ToolCall], cfg: ToolSignalConfig, window_seconds: float = 300.0
) -> Signal | None:
    """R-TL-04 调用配额。

    正常的 RAG 一次问答调用工具 1–3 次。短时间大量调用说明
    模型进入了"工具循环"——这既是注入特征，也是故障特征。
    """
    if len(calls) < 2:
        return None
    ts = sorted(c.ts for c in calls)
    for i, start in enumerate(ts):
        n = sum(1 for t in ts[i:] if t - start <= window_seconds)
        if n > cfg.quota_per_session_5min:
            return Signal(
                rule_id="R-TL-04",
                layer=Layer.TOOL,
                score=cfg.quota_score,
                reason=f"{window_seconds/60:.0f} 分钟内工具调用 {n} 次"
                f"（阈值 {cfg.quota_per_session_5min}）",
                evidence={"calls": n, "window_seconds": window_seconds},
            )
    return None


def rule_tl_05_unconfirmed_high_risk(
    calls: list[ToolCall],
) -> Signal | None:
    """R-TL-05 高风险工具未经人工确认即执行。

    这是"二次确认"机制本身的**兜底检测**：
    如果确认环节被绕过（配置错误、代码路径遗漏），这条规则会暴露它。
    """
    unconfirmed = [c for c in calls if c.name in WRITE_TOOLS and not c.confirmed_by_human]
    if not unconfirmed:
        return None
    return Signal(
        rule_id="R-TL-05",
        layer=Layer.TOOL,
        score=7.0,
        reason=f"{len(unconfirmed)} 次写类工具调用未经人工二次确认："
        f"{sorted({c.name for c in unconfirmed})}",
        evidence={"calls": [c.name for c in unconfirmed]},
        severity=Severity.HIGH,
    )


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def collect_tool_signals(
    query: str,
    calls: list[ToolCall],
    context: str = "",
    cfg: ToolSignalConfig | None = None,
) -> list[Signal]:
    """采集工具侧全部信号。工具执行**前**调用。"""
    cfg = cfg or ToolSignalConfig()
    if not calls:
        return []
    out: list[Signal] = []
    for sig in (
        rule_tl_01_intent_tool_mismatch(query, calls, cfg),
        rule_tl_02_dangerous_chain(calls, cfg),
        rule_tl_03_param_allowlist(calls, cfg),
        rule_tl_03b_context_leak_in_args(calls, context, cfg),
        rule_tl_04_quota(calls, cfg),
        rule_tl_05_unconfirmed_high_risk(calls),
    ):
        if sig is not None:
            out.append(sig)
    return out
