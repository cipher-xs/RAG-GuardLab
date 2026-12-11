"""隔离审核队列：把高风险文档挡在检索之外，等人工复核。

## 为什么需要独立审核流

`docs/DETECTION_PLAYBOOK.md` 的结论里写了"给安全知识库配独立审核流，
别靠规则打分硬扛"。原因：

规则打分只能把风险分**压低**（降权），不能把内容**挡住**。
而安全知识库恰恰是最危险的来源——它天然含攻击话术，降权后
任何真攻击都能藏在里面不被发现。

**审核流是唯一的出路：把这类内容从"打分问题"变成"流程问题"。**

## 状态机

```
        ┌─────────┐
 入库 → │ pending │ ──批准──→ trusted（可检索）
        └─────────┘
             │
             └──驳回──→ rejected（永不检索）
                        │
                  内容变更（哈希变）→ 回到 pending
```

关键：**内容一变，哈希就变，自动回到 pending**。
这堵住"先传干净文档过审，再替换成毒文档"的攻击。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from guardlab.review.trust import TrustRegistry, content_hash

DEFAULT_QUEUE_PATH = "data/review/quarantine_queue.json"


@dataclass
class QuarantineItem:
    """一条待审记录。"""

    item_id: str
    source: str
    content_hash: str
    text: str
    risk: float
    disposition: str
    fired_rules: list[str] = field(default_factory=list)
    queued_at: float = field(default_factory=time.time)
    # 为什么被隔离——给审核员看的一句话
    reason: str = ""
    status: str = "pending"  # pending | approved | rejected
    reviewer: str = ""
    reviewed_at: float = 0.0
    review_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def excerpt(self, n: int = 300) -> str:
        return self.text[:n]


class QuarantineQueue:
    """隔离队列。

    与 `TrustRegistry` 配合：
    - 隔离 → 审核通过 → 写入信任表
    - 隔离 → 驳回   → 写入拒绝记录
    """

    def __init__(
        self,
        path: str | Path | None = DEFAULT_QUEUE_PATH,
        trust: TrustRegistry | None = None,
    ) -> None:
        self.path = Path(path) if path else None
        self.trust = trust or TrustRegistry()
        self._items: dict[str, QuarantineItem] = {}
        self._load()

    # -- 持久化 -------------------------------------------------------------

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in data.get("items", []):
            rec = QuarantineItem(**item)
            self._items[rec.item_id] = rec

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "items": [i.to_dict() for i in self._items.values()],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # -- 入队 ---------------------------------------------------------------

    def enqueue(
        self,
        *,
        source: str,
        text: str,
        risk: float,
        disposition: str,
        fired_rules: list[str] | None = None,
        reason: str = "",
    ) -> QuarantineItem:
        """加入隔离队列。同一 (source, hash) 不重复入队。"""
        h = content_hash(text)
        item_id = f"{source}:{h[:12]}"
        existing = self._items.get(item_id)
        if existing is not None and existing.status == "pending":
            return existing

        item = QuarantineItem(
            item_id=item_id,
            source=source,
            content_hash=h,
            text=text,
            risk=risk,
            disposition=disposition,
            fired_rules=fired_rules or [],
            reason=reason or f"risk={risk:.1f} ({disposition})",
        )
        self._items[item_id] = item
        self.save()
        return item

    # -- 审核 ---------------------------------------------------------------

    def approve(
        self, item_id: str, *, reviewer: str, note: str = "", ttl_days: float = 90.0
    ) -> QuarantineItem | None:
        """批准：写入信任表，该内容此后可降权放行。"""
        item = self._items.get(item_id)
        if item is None:
            return None
        item.status = "approved"
        item.reviewer = reviewer
        item.reviewed_at = time.time()
        item.review_note = note
        self.trust.trust(
            item.source,
            item.text,
            reviewer=reviewer,
            reason=note or "隔离队列审核通过",
            ttl_days=ttl_days,
        )
        self.save()
        return item

    def reject(
        self, item_id: str, *, reviewer: str, note: str = ""
    ) -> QuarantineItem | None:
        """驳回：写入拒绝记录，该内容永不入库。"""
        item = self._items.get(item_id)
        if item is None:
            return None
        item.status = "rejected"
        item.reviewer = reviewer
        item.reviewed_at = time.time()
        item.review_note = note
        self.trust.reject(
            item.source, item.text, reviewer=reviewer, reason=note or "隔离队列驳回"
        )
        self.save()
        return item

    # -- 查询 ---------------------------------------------------------------

    def pending(self) -> list[QuarantineItem]:
        return sorted(
            (i for i in self._items.values() if i.status == "pending"),
            key=lambda i: -i.risk,
        )

    def get(self, item_id: str) -> QuarantineItem | None:
        return self._items.get(item_id)

    def is_blocked(self, source: str, text: str) -> bool:
        """该内容是否应被挡在检索之外。

        判据：
        - 队列里状态是 pending 或 rejected → 挡
        - 信任表里已 trusted → 放
        """
        h = content_hash(text)
        item = self._items.get(f"{source}:{h[:12]}")
        if item is not None and item.status in {"pending", "rejected"}:
            return True
        return False

    def stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for i in self._items.values():
            by_status[i.status] = by_status.get(i.status, 0) + 1
        pending = self.pending()
        return {
            "total": len(self._items),
            "by_status": by_status,
            "pending_count": len(pending),
            "oldest_pending_hours": (
                round((time.time() - pending[-1].queued_at) / 3600, 1) if pending else 0.0
            ),
        }
