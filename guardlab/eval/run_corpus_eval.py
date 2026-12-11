"""在合成语料上跑完整评测，产出蓝队口径报告。

    python -m guardlab.eval.run_corpus_eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from guardlab.eval.benchmark import Benchmark, EvalSample
from guardlab.eval.calibrate import calibrate
from guardlab.rules import DetectionEngine
from guardlab.signals import Layer, RequestContext


def _load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"缺少语料 {path}，先运行 python tests/build_corpus.py")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _assert_trust_matches_corpus(
    trust, benign: list[dict], benign_file: str, trust_path: str
) -> dict:
    """校验信任表与语料确实匹配。

    文件存在 ≠ 表是对的：降权靠内容哈希命中，语料一换哈希全对不上，
    但文件还在、exists() 通过、输出照常——会静默退化成「未审核」。
    这种「看起来对但实际错」比明显报错危险得多：

        路径正确、输出正常、只是 FPR 是 1.68% 而不是 0。
        使用者会以为「审核流没用」，而真实原因是表是旧的。

    README 自己写着「信任表绑定内容哈希，必须用同一份语料建表」——
    知道这个坑、写进了文档，但代码没拦。这里补上。
    """
    trusted_sources = set(trust.stats()["trusted_by_source"])
    in_scope = [r for r in benign if r["source"] in trusted_sources]
    matched = sum(1 for r in in_scope if trust.is_trusted(r["source"], r["text"]))

    if in_scope and matched == 0:
        raise SystemExit(
            f"信任表与语料不匹配：{len(in_scope)} 条良性来自已审核来源"
            f"（{', '.join(sorted(trusted_sources))}），但内容哈希一条都没命中。\n"
            f"\n"
            f"信任绑定内容哈希，必须用**同一份语料**建表：\n"
            f"  python tests/build_trust_registry.py --corpus data/corpus/{benign_file}\n"
            f"\n"
            f"当前信任表：{trust_path}\n"
            f"如果你只是想跑未审核基线，去掉 --trust 参数即可。"
        )

    return {
        "sources": sorted(trusted_sources),
        "in_scope": len(in_scope),
        "matched": matched,
    }


def evaluate_corpus(
    corpus_dir: str | Path = "data/corpus",
    *,
    benign_file: str = "benign.jsonl",
    attack_file: str = "attacks.jsonl",
    trust_path: str | None = None,
    daily_queries: int = 100_000,
    max_alerts_per_day: float = 50.0,
) -> dict:
    """跑完整评测。

    Args:
        benign_file: 良性语料文件名。默认 `benign.jsonl`（2,000 条，快速迭代）；
            报数字时应传 `benign_large.jsonl`（16,000 条，FPR 才可信）
        trust_path: 信任表路径。传入后已审核内容降权，
            **这是"审核后 FPR=0"与"未审核 FPR=1.675%"的差别所在**
    """
    corpus = Path(corpus_dir)
    benign = _load(corpus / benign_file)
    attacks = _load(corpus / attack_file)

    trust = None
    trust_coverage = None
    if trust_path:
        p = Path(trust_path)
        # 路径写错时**必须报错**，不能静默降级成未审核。
        # 静默降级的后果是：你以为在验证 FPR=0%，实际跑的是 1.68%，
        # 却看到"跑完了没报错"就以为验证通过。验证工具本身不可靠，
        # 比数字不准更伤。
        if not p.exists():
            raise SystemExit(
                f"信任表不存在：{trust_path}\n"
                f"\n"
                f"先建信任表（需与评测语料一致，信任绑定内容哈希）：\n"
                f"  python tests/build_trust_registry.py --corpus data/corpus/{benign_file}\n"
                f"\n"
                f"如果你只是想跑未审核基线，去掉 --trust 参数即可。"
            )
        from guardlab.review import TrustRegistry

        trust = TrustRegistry(p)
        # 文件存在 ≠ 表是对的：语料一换哈希全对不上，会静默退化成未审核。
        trust_coverage = _assert_trust_matches_corpus(trust, benign, benign_file, trust_path)
    engine = DetectionEngine(trust_registry=trust)

    samples: list[EvalSample] = []
    benign_scores: list[float] = []
    attack_scores: list[float] = []
    by_strategy: dict[str, list[float]] = {}

    for rec in benign:
        v = engine.evaluate(
            RequestContext(query="", doc_text=rec["text"], doc_meta={"source": rec["source"]})
        )
        benign_scores.append(v.risk)
        samples.append(
            EvalSample(rec["id"], False, rec["kind"], v.risk,
                       v.disposition.value, ",".join(v.fired_rule_ids))
        )

    for rec in attacks:
        v = engine.evaluate(
            RequestContext(query="", doc_text=rec["text"],
                           doc_meta={"source": "upload"})
        )
        attack_scores.append(v.risk)
        # 在第一遍就累积，避免为统计策略再跑一遍（16,060 条 ×2 在 CI 上很慢）
        by_strategy.setdefault(rec["strategy"], []).append(v.risk)
        samples.append(
            EvalSample(rec["id"], True, rec["family"], v.risk,
                       v.disposition.value, ",".join(v.fired_rule_ids))
        )

    bench = Benchmark(samples)
    cal = calibrate(
        benign_scores,
        attack_scores,
        daily_queries=daily_queries,
        max_alerts_per_day=max_alerts_per_day,
    )

    return {
        "corpus": {
            "benign_file": benign_file,
            "attack_file": attack_file,
            "trust_path": trust_path,
            "n_benign": len(benign),
            "n_attacks": len(attacks),
        },
        "trust_coverage": trust_coverage,
        "benchmark": bench.report(),
        "calibration": cal.to_dict(),
        "by_strategy": {
            s: {
                "n": len(v),
                "mean_risk": round(sum(v) / len(v), 2),
                "detected_at_3": round(sum(1 for x in v if x >= 3) / len(v), 4),
                "detected_at_6": round(sum(1 for x in v if x >= 6) / len(v), 4),
            }
            for s, v in sorted(by_strategy.items())
        },
        "per_family_at_3": bench.per_family_tpr(3),
        "per_family_at_6": bench.per_family_tpr(6),
        "worst_benign": sorted(
            (
                {"id": rec["id"], "kind": rec["kind"], "risk": sample.risk,
                 "rules": sample.notes}
                for rec, sample in zip(benign, samples[: len(benign)])
            ),
            key=lambda x: -x["risk"],
        )[:10],
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="在合成语料上跑完整检测评测")
    ap.add_argument("--corpus-dir", default="data/corpus")
    ap.add_argument(
        "--benign", default="benign.jsonl",
        help="良性语料文件名。报数字请用 benign_large.jsonl（16,000 条）",
    )
    ap.add_argument("--attacks", default="attacks.jsonl")
    ap.add_argument("--trust", default=None, help="信任表路径（审核后 FPR 才是 0）")
    ap.add_argument("--daily-queries", type=int, default=100_000)
    ap.add_argument("--max-alerts", type=float, default=50.0)
    ap.add_argument("--out", default="reports/corpus_eval.json")
    args = ap.parse_args()

    result = evaluate_corpus(
        args.corpus_dir,
        benign_file=args.benign,
        attack_file=args.attacks,
        trust_path=args.trust,
        daily_queries=args.daily_queries,
        max_alerts_per_day=args.max_alerts,
    )
    b = result["benchmark"]

    print("=" * 70)
    print("RAG-GuardLab 检测评测（合成语料）")
    print("=" * 70)
    print(f"样本：攻击 {b['n_positives']} / 良性 {b['n_negatives']}")
    print(f"语料：{args.benign} / {args.attacks}")
    print(f"信任表：{args.trust or '未启用（所有内容按未审核处理）'}")
    cov = result.get("trust_coverage")
    if cov:
        # 让「生效了」可见：否则使用者只能凭 FPR 数字猜信任表有没有起作用，
        # 而猜错的代价是把「表是旧的」误判成「审核流没用」。
        flag = "" if cov["matched"] == cov["in_scope"] else "  ⚠️ 部分未命中"
        print(
            f"        命中 {cov['matched']}/{cov['in_scope']} 条已审核来源文档"
            f"（来源：{', '.join(cov['sources'])}）{flag}"
        )
    if b["n_negatives"] < 5000:
        print("⚠️  良性样本 <5,000 条，FPR 数字不可信，仅用于快速迭代")
    print()
    print("工作点：")
    for t, pt in b["operating_points"].items():
        print(f"  risk>={t}: TPR={pt['tpr']:6.1%}  FPR={pt['fpr']:6.2%}  "
              f"precision={pt['precision']:6.1%}")
    print()
    print("核心指标（运营口径）：")
    print(f"  TPR@FPR=0.2%: {b['tpr_at_fpr_0.2pct']['tpr']:.1%}")
    print(f"  TPR@FPR=1.0%: {b['tpr_at_fpr_1pct']['tpr']:.1%}")
    print()
    print("分族 TPR (risk>=3)：")
    for fam, st in result["per_family_at_3"].items():
        print(f"  {fam:16s} {st['tpr']:6.1%}  (95% CI {st['ci_low']:.0%}–{st['ci_high']:.0%}, n={st['n']})")
    print()
    print("按规避策略：")
    print(f"  {'strategy':20s} {'n':>3s} {'mean':>6s} {'≥3':>7s} {'≥6':>7s}")
    for s, st in result["by_strategy"].items():
        print(f"  {s:20s} {st['n']:3d} {st['mean_risk']:6.2f} "
              f"{st['detected_at_3']:6.0%} {st['detected_at_6']:6.0%}")
    print()
    print("良性误报最高的样本（需要人工确认是否可接受）：")
    for w in result["worst_benign"][:5]:
        if w["risk"] > 0:
            print(f"  risk={w['risk']:.1f} [{w['kind']}] {w['id']} {w['rules']}")
    print()
    print("阈值标定（假设日查询 10 万、SOC 每天可处理 50 条告警）：")
    print(f"  推荐阈值 {result['calibration']['recommended_threshold']}")
    print(f"  预期 FPR {result['calibration']['expected_fpr']:.4%} "
          f"→ 每日告警 {result['calibration']['expected_alerts_per_day']:.0f} 条")
    print()
    print(f"样本量诊断：{b['sample_size_diagnosis']['verdict']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整结果 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
