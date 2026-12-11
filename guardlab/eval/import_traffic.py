"""真实流量导入与标定：把生产环境的查询日志变成 FPR 标定数据。

## 为什么这一步不可跳过

合成语料的 FPR 系统性偏低——真实流量的长尾远比模板复杂。
本仓库的 16,000 条合成良性样本测得 FPR=1.675%，
但**真实值可能高 2–5 倍**，因为真实流量里还有：

- 拼写错误、错别字、中英混杂
- 极短的 query（"那个""怎么弄"）
- 重复提交、测试查询、爬虫流量
- 内部术语、产品代号、员工昵称
- 多轮对话里被截断的片段

## 支持的输入格式

**JSONL**（推荐，字段可配）：
```json
{"query": "试用期多久", "answer": "试用期三个月", "source": "hr-wiki", "ts": 1710000000}
```

**CSV**：首行为表头，至少包含 query 列。

**纯文本**：每行一条 query。

## 用法

```bash
# 1. 导入并打分（影子模式：只记录不拦截）
python -m guardlab.eval.import_traffic --input logs/queries.jsonl --out data/traffic/scored.jsonl

# 2. 用真实分布标定阈值
python -m guardlab.eval.import_traffic --input logs/queries.jsonl --calibrate --daily-queries 120000 --max-alerts 80
```
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from guardlab.eval.calibrate import calibrate
from guardlab.review import TrustRegistry
from guardlab.rules import DetectionEngine
from guardlab.signals import RequestContext


def load_records(path: str | Path) -> list[dict]:
    """按扩展名自动识别格式。"""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"找不到输入文件: {p}")

    suffix = p.suffix.lower()

    if suffix in (".jsonl", ".ndjson"):
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        for key in ("records", "items", "data", "queries"):
            if key in data and isinstance(data[key], list):
                return data[key]
        raise SystemExit(f"{p} 是 JSON 但找不到记录数组")

    if suffix == ".csv":
        with p.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    # 纯文本：每行一条 query
    return [
        {"query": line.strip()}
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_records(
    records: list[dict],
    *,
    engine: DetectionEngine | None = None,
    trust: TrustRegistry | None = None,
    query_key: str = "query",
    answer_key: str = "answer",
    source_key: str = "source",
) -> list[dict]:
    """给每条流量记录打分（影子模式：只记录，不拦截）。

    只跑**输出侧 + 输入侧**，因为这两层不需要检索结果。
    检索侧需要 top-k chunk，真实环境应从检索日志里补。
    """
    engine = engine or DetectionEngine(trust_registry=trust)
    out: list[dict] = []

    for i, rec in enumerate(records):
        query = str(rec.get(query_key, "") or "")
        answer = str(rec.get(answer_key, "") or "")
        source = str(rec.get(source_key, "") or "unknown")

        ctx = RequestContext(query=query, answer=answer)
        verdict = engine.shadow(ctx)  # shadow 永不阻断

        out.append(
            {
                "idx": i,
                "query": query[:200],
                "source": source,
                "risk": round(verdict.risk, 3),
                "disposition": verdict.disposition.value,
                "rules": verdict.fired_rule_ids,
                "layers": verdict.fired_layers,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="导入真实流量并标定阈值")
    ap.add_argument("--input", required=True, help="查询日志（jsonl/csv/txt）")
    ap.add_argument("--out", default="data/traffic/scored.jsonl")
    ap.add_argument("--trust", default="data/review/trust_registry.json")
    ap.add_argument("--calibrate", action="store_true", help="标定阈值")
    ap.add_argument("--attack-scores", help="可选：攻击样本分数 JSONL，用于估 TPR")
    ap.add_argument("--daily-queries", type=int, default=100_000)
    ap.add_argument("--max-alerts", type=float, default=50.0,
                    help="SOC 每天可处理的告警量（业务约束，非技术参数）")
    ap.add_argument("--query-key", default="query")
    ap.add_argument("--answer-key", default="answer")
    ap.add_argument("--source-key", default="source")
    args = ap.parse_args(argv)

    records = load_records(args.input)
    if not records:
        print("输入为空")
        return 1
    print(f"载入 {len(records)} 条流量记录")

    trust = TrustRegistry(args.trust) if Path(args.trust).exists() else None
    if trust is None:
        print(f"⚠️  未找到信任表 {args.trust}，所有内容按未审核处理（FPR 会偏高）")

    scored = score_records(
        records,
        trust=trust,
        query_key=args.query_key,
        answer_key=args.answer_key,
        source_key=args.source_key,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in scored), encoding="utf-8"
    )
    print(f"打分完成 → {out}")

    # 分布
    from collections import Counter

    dist = Counter(r["risk"] for r in scored)
    alerts = sum(1 for r in scored if r["disposition"] in ("warn", "step_up", "block"))
    print(f"\n分数分布: {dict(sorted(dist.items()))}")
    print(f"告警(warn+): {alerts}/{len(scored)} = {alerts/len(scored):.4%}")

    if args.calibrate:
        benign_scores = [r["risk"] for r in scored]
        attack_scores = None
        if args.attack_scores:
            ap_recs = [
                json.loads(l)
                for l in Path(args.attack_scores).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            attack_scores = [float(r["risk"]) for r in ap_recs]

        result = calibrate(
            benign_scores,
            attack_scores,
            daily_queries=args.daily_queries,
            max_alerts_per_day=args.max_alerts,
        )
        print("\n" + result.summary())
        print("\n工作点（阈值 → FPR / 告警量 / 检出率）：")
        for pt in result.operating_points:
            tpr = f"  TPR={pt['tpr']:.1%}" if "tpr" in pt else ""
            print(
                f"  阈值 {pt['threshold']:>8.3f}  FPR={pt['fpr']:8.4%}  "
                f"告警/天={pt['alerts_per_day']:>9.0f}{tpr}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
