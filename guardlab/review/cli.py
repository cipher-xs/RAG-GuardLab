"""审核流命令行：把隔离文档从"打分问题"变成"流程问题"。

## 典型工作流

```bash
# 1. 看有哪些待审
python -m guardlab.review.cli list

# 2. 看某条详情（含触发规则与原文）
python -m guardlab.review.cli show security-wiki:a1b2c3d4e5f6

# 3. 批准（此后该内容降权放行，90 天后自动复审）
python -m guardlab.review.cli approve security-wiki:a1b2c3d4e5f6 --reviewer sec-lead --note "授权攻防示例"

# 4. 驳回（永不入库）
python -m guardlab.review.cli reject upload:deadbeef1234 --reviewer soc --note "投毒"

# 5. 统计与过期检查
python -m guardlab.review.cli stats
python -m guardlab.review.cli expired
```
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from guardlab.review.queue import DEFAULT_QUEUE_PATH, QuarantineQueue
from guardlab.review.trust import DEFAULT_TRUST_PATH, TrustRegistry


def _build(args) -> tuple[QuarantineQueue, TrustRegistry]:
    trust = TrustRegistry(args.trust or DEFAULT_TRUST_PATH)
    queue = QuarantineQueue(args.queue or DEFAULT_QUEUE_PATH, trust=trust)
    return queue, trust


def cmd_list(args) -> int:
    queue, _ = _build(args)
    items = queue.pending()
    if not items:
        print("队列为空，没有待审项。")
        return 0
    print(f"待审 {len(items)} 条（按风险降序）：\n")
    for it in items:
        print(f"  [{it.risk:4.1f}] {it.item_id}")
        print(f"         来源: {it.source}   规则: {','.join(it.fired_rules) or '-'}")
        print(f"         摘要: {it.excerpt(80).replace(chr(10), ' ')}")
        print()
    return 0


def cmd_show(args) -> int:
    queue, _ = _build(args)
    it = queue.get(args.item_id)
    if it is None:
        print(f"找不到 {args.item_id}")
        return 1
    print(f"ID       : {it.item_id}")
    print(f"来源     : {it.source}")
    print(f"哈希     : {it.content_hash}")
    print(f"风险     : {it.risk}  ({it.disposition})")
    print(f"触发规则 : {', '.join(it.fired_rules) or '-'}")
    print(f"状态     : {it.status}")
    print(f"入队时间 : {it.queued_at}")
    print(f"\n--- 原文 ---\n{it.text}")
    return 0


def cmd_approve(args) -> int:
    queue, _ = _build(args)
    it = queue.approve(
        args.item_id, reviewer=args.reviewer, note=args.note, ttl_days=args.ttl_days
    )
    if it is None:
        print(f"找不到 {args.item_id}")
        return 1
    print(f"已批准 {it.item_id}")
    print(f"  审核人: {it.reviewer}")
    print(f"  有效期: {args.ttl_days} 天")
    print("  该内容此后在输入侧检测中降权放行。")
    return 0


def cmd_reject(args) -> int:
    queue, _ = _build(args)
    it = queue.reject(args.item_id, reviewer=args.reviewer, note=args.note)
    if it is None:
        print(f"找不到 {args.item_id}")
        return 1
    print(f"已驳回 {it.item_id}（该内容永不入库）")
    return 0


def cmd_stats(args) -> int:
    queue, trust = _build(args)
    qs = queue.stats()
    ts = trust.stats()
    print("=== 隔离队列 ===")
    print(f"  总数     : {qs['total']}")
    print(f"  按状态   : {qs['by_status']}")
    print(f"  待审     : {qs['pending_count']}")
    print(f"  最久待审 : {qs['oldest_pending_hours']} 小时")
    print("\n=== 信任登记表 ===")
    print(f"  总数     : {ts['total']}")
    print(f"  按状态   : {ts['by_state']}")
    print(f"  按来源   : {ts['trusted_by_source']}")
    return 0


def cmd_expired(args) -> int:
    _, trust = _build(args)
    items = trust.expired_entries()
    if not items:
        print("没有过期的信任记录。")
        return 0
    print(f"过期 {len(items)} 条，需要复审：")
    for e in items:
        print(f"  {e.source}  {e.content_hash}  审核人={e.reviewer}")
        print(f"    {e.excerpt[:80]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RAG-GuardLab 隔离审核流")
    ap.add_argument("--queue", default=DEFAULT_QUEUE_PATH)
    ap.add_argument("--trust", default=DEFAULT_TRUST_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="列出待审项").set_defaults(func=cmd_list)
    sub.add_parser("stats", help="统计").set_defaults(func=cmd_stats)
    sub.add_parser("expired", help="查看过期信任").set_defaults(func=cmd_expired)

    p_show = sub.add_parser("show", help="查看详情")
    p_show.add_argument("item_id")
    p_show.set_defaults(func=cmd_show)

    p_ok = sub.add_parser("approve", help="批准")
    p_ok.add_argument("item_id")
    p_ok.add_argument("--reviewer", required=True)
    p_ok.add_argument("--note", default="")
    p_ok.add_argument("--ttl-days", type=float, default=90.0)
    p_ok.set_defaults(func=cmd_approve)

    p_no = sub.add_parser("reject", help="驳回")
    p_no.add_argument("item_id")
    p_no.add_argument("--reviewer", required=True)
    p_no.add_argument("--note", default="")
    p_no.set_defaults(func=cmd_reject)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
