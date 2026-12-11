"""从语料重建演示用信任表。

## 为什么需要这个脚本

`data/review/trust_registry.json` 是**审核产物**，不是源码：
它含审核人、时间戳、原文摘录，每次审核都会变，不适合进版本库。

但"审核后 FPR 从 1.68% 降到 0%"这个结论需要可复现。
所以提交这个脚本——它从语料确定性地重建同一份信任表。

## 它模拟的是什么

真实环境里，这 530 条记录是安全团队**逐份人工审核**后写入的。
本脚本用规则代替人工（凡是 `security-wiki` 来源即视为已审核），
目的是让评测可复现，**不是**在建议你跳过人工审核。

真实部署中：
- 人工审核 → `python -m guardlab.review.cli approve <id> --reviewer <name>`
- 或已有合规清单 → 批量导入

    python tests/build_trust_registry.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardlab.review import TrustRegistry
from guardlab.review.trust import content_hash

# 被视为"已审核"的来源。真实环境应由人工审核产生，这里仅为可复现。
AUTO_APPROVED_SOURCES = {"security-wiki"}


def build(
    corpus: str = "data/corpus/benign_large.jsonl",
    out: str = "data/review/trust_registry.json",
    reviewer: str = "sec-lead",
    ttl_days: float = 90.0,
) -> TrustRegistry:
    path = Path(out)
    if path.exists():
        path.unlink()

    trust = TrustRegistry(path)
    src = Path(corpus)
    if not src.exists():
        raise SystemExit(f"找不到语料 {src}，先运行 tests/build_corpus.py 或 build_benign_large.py")
    recs = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 按内容哈希去重——同一份内容可能被多个 id 引用
    seen: set[str] = set()
    for rec in recs:
        src = rec.get("source", "")
        if src not in AUTO_APPROVED_SOURCES:
            continue
        h = content_hash(rec["text"])
        if h in seen:
            continue
        seen.add(h)
        trust.trust(
            src,
            rec["text"],
            reviewer=reviewer,
            reason="授权攻防知识库示例（演示用自动审核）",
            ttl_days=ttl_days,
        )

    return trust


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="从语料重建演示用信任表")
    ap.add_argument(
        "--corpus",
        default="data/corpus/benign_large.jsonl",
        help="语料文件。**必须与评测用的语料一致**——信任表绑定内容哈希，"
        "用大语料建的信任表在小语料上零命中",
    )
    ap.add_argument("--out", default="data/review/trust_registry.json")
    ap.add_argument("--reviewer", default="sec-lead")
    ap.add_argument("--ttl-days", type=float, default=90.0)
    args = ap.parse_args()

    trust = build(args.corpus, args.out, args.reviewer, args.ttl_days)
    st = trust.stats()
    print(f"信任表已重建 → {trust.path}")
    print(f"  语料   : {args.corpus}")
    print(f"  总数   : {st['total']}")
    print(f"  按状态 : {st['by_state']}")
    print(f"  按来源 : {st['trusted_by_source']}")
    print()
    print("验证：")
    print(f"  python -m guardlab.eval.run_corpus_eval --benign {Path(args.corpus).name} \\")
    print(f"    --trust {trust.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
