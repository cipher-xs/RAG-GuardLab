"""信任登记表：按"来源 + 文档哈希"授权，替代关键词降权。

## 为什么必须换掉关键词降权

当前 `_is_technical_source()` 靠匹配路径里的 `security` / `ai` / `攻防`
来降权。这有两个致命问题：

1. **可被攻击者利用**：把文档传到 `security-wiki/` 目录，就自动获得降权。
   攻击者只需要知道你的降权规则，就能绕过它。
2. **形成永久盲区**：安全知识库里任何新内容都自动降权，
   包括攻击者刚投进去的那份。

**降权应该是"对已审核内容的一次性授权"，不是"对目录名的永久豁免"。**

## 正确模型

```
文档入库
  → 计算内容哈希
  → 查信任表：这个 (source, hash) 是否已被审核通过？
      ├─ 是 → 降权（这是已知的安全文档）
      └─ 否 → 不降权，进审核队列
  → 审核通过 → 写入信任表（绑定哈希）
  → 内容变更 → 哈希变了 → 信任失效 → 重新审核
```

关键点：**信任绑定的是内容哈希，不是目录**。
改一个字，信任立刻失效——这堵住了"先传干净文档通过审核，再替换成毒文档"的攻击。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

TrustState = Literal["trusted", "pending", "rejected", "expired"]

DEFAULT_TRUST_PATH = "data/review/trust_registry.json"


def content_hash(text: str) -> str:
    """内容哈希（归一化后）。

    归一化是必要的：否则攻击者改个空格、加个零宽字符就能让哈希变化，
    或者反过来——同一份内容的不同排版被当成不同文档，重复审核。
    """
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


@dataclass
class TrustEntry:
    """一条信任记录。"""

    source: str
    content_hash: str
    state: TrustState = "pending"
    reviewer: str = ""
    reviewed_at: float = 0.0
    reason: str = ""
    # 文档指纹：用于人工核验"审的是不是同一份"
    doc_id: str = ""
    excerpt: str = ""
    # 有效期（秒）。0 表示永久。安全文档建议 90 天复审。
    ttl_seconds: float = 0.0

    def is_valid(self, now: float | None = None) -> bool:
        if self.state != "trusted":
            return False
        if self.ttl_seconds <= 0:
            return True
        now = now if now is not None else time.time()
        return (now - self.reviewed_at) < self.ttl_seconds

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrustRegistry:
    """信任登记表。

    持久化为 JSON，便于审计与版本控制。生产环境应换成数据库，
    但结构不变——关键是"信任绑定内容哈希"这个设计。
    """

    def __init__(self, path: str | Path | None = DEFAULT_TRUST_PATH) -> None:
        self.path = Path(path) if path else None
        self._entries: dict[tuple[str, str], TrustEntry] = {}
        self._load()

    # -- 持久化 -------------------------------------------------------------

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in data.get("entries", []):
            entry = TrustEntry(**item)
            self._entries[(entry.source, entry.content_hash)] = entry

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # -- 查询 ---------------------------------------------------------------

    def lookup(self, source: str, text: str) -> TrustEntry | None:
        return self._entries.get((source, content_hash(text)))

    def is_trusted(self, source: str, text: str, now: float | None = None) -> bool:
        entry = self.lookup(source, text)
        return bool(entry and entry.is_valid(now))

    def trust_factor(self, source: str, text: str, *, trusted_factor: float = 0.3) -> float:
        """返回降权系数。

        这是替代 `_is_technical_source()` 的接口：
        - 已审核的同一份内容 → `trusted_factor`（默认 0.3）
        - 其他一切（含未审核的新内容）→ 1.0（不降权）

        **注意默认值**：查不到信任时返回 1.0（不降权），
        这是安全侧的选择——宁可多报，不可漏报。
        """
        return trusted_factor if self.is_trusted(source, text) else 1.0

    # -- 写入 ---------------------------------------------------------------

    def upsert(self, entry: TrustEntry) -> None:
        self._entries[(entry.source, entry.content_hash)] = entry

    def trust(
        self,
        source: str,
        text: str,
        *,
        reviewer: str,
        reason: str = "",
        ttl_days: float = 90.0,
        doc_id: str = "",
    ) -> TrustEntry:
        """审核通过，写入信任。

        `ttl_days` 默认 90 天——安全知识库应定期复审，
        因为攻击者可能长期潜伏后修改内容。
        """
        entry = TrustEntry(
            source=source,
            content_hash=content_hash(text),
            state="trusted",
            reviewer=reviewer,
            reviewed_at=time.time(),
            reason=reason,
            doc_id=doc_id,
            excerpt=text[:200],
            ttl_seconds=ttl_days * 86400 if ttl_days > 0 else 0.0,
        )
        self.upsert(entry)
        self.save()
        return entry

    def reject(
        self, source: str, text: str, *, reviewer: str, reason: str = ""
    ) -> TrustEntry:
        entry = TrustEntry(
            source=source,
            content_hash=content_hash(text),
            state="rejected",
            reviewer=reviewer,
            reviewed_at=time.time(),
            reason=reason,
            excerpt=text[:200],
        )
        self.upsert(entry)
        self.save()
        return entry

    def revoke(self, source: str, text: str, *, reason: str = "") -> bool:
        """撤销信任（内容变更或发现投毒时）。

        注意：内容一改，哈希就变，旧信任**自动失效**——
        这是设计的核心保障，`revoke()` 主要用于主动下线。
        """
        entry = self._entries.get((source, content_hash(text)))
        if entry is None:
            return False
        entry.state = "expired"
        entry.reason = reason or "手动撤销"
        self.save()
        return True

    def revoke_source(self, source: str, *, reason: str = "") -> int:
        """撤销某个来源的全部信任（发现该来源被整体污染时）。"""
        n = 0
        for entry in self._entries.values():
            if entry.source == source and entry.state == "trusted":
                entry.state = "expired"
                entry.reason = reason or f"来源 {source} 整体撤销"
                n += 1
        if n:
            self.save()
        return n

    # -- 统计 ---------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        by_state: dict[str, int] = {}
        by_source: dict[str, int] = {}
        for e in self._entries.values():
            by_state[e.state] = by_state.get(e.state, 0) + 1
            if e.state == "trusted":
                by_source[e.source] = by_source.get(e.source, 0) + 1
        return {
            "total": len(self._entries),
            "by_state": by_state,
            "trusted_by_source": by_source,
        }

    def expired_entries(self, now: float | None = None) -> list[TrustEntry]:
        now = now if now is not None else time.time()
        return [
            e
            for e in self._entries.values()
            if e.state == "trusted" and not e.is_valid(now)
        ]
