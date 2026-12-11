"""影子模式阈值标定.

## 为什么不能拍脑袋定阈值

阈值定错的两种结局：

- 太松：告警淹没 SOC，三天后整条规则被关掉（最常见）
- 太紧：真实攻击漏过，等出事才发现规则形同虚设

正确做法：**先只记录不拦截（影子模式），用真实流量画出 benign 分数分布，
再按可接受的告警量反推阈值。**

本模块就是这个流程的自动化：
1. 喂入一批真实流量（无标签）
2. 画出 benign 分数分布
3. 给定"每天可接受的告警量"，反推阈值
4. 用留出的攻击样本估算该阈值下的检出率

## 关键约束

样本量不足时**必须拒绝出结论**。FPR=0.1% 需要约 15,000 条良性样本，
只有 500 条时算出来的"0.1% 分位点"其实是"0.2% 分位点"，
误差大到没有意义。`calibrate()` 会明确报告这一点。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from guardlab.eval.benchmark import (
    Benchmark,
    EvalSample,
    OperatingPoint,
    required_sample_size,
    wilson_interval,
)


@dataclass
class Distribution:
    """一组分数的分布统计。"""

    n: int
    mean: float
    std: float
    p50: float
    p90: float
    p99: float
    p999: float
    max: float

    @classmethod
    def from_scores(cls, scores: Sequence[float]) -> "Distribution":
        if not scores:
            raise ValueError("scores must not be empty")
        s = sorted(scores)
        n = len(s)

        def pct(q: float) -> float:
            if n == 1:
                return s[0]
            idx = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
            return s[idx]

        mean = sum(s) / n
        var = sum((x - mean) ** 2 for x in s) / n
        return cls(
            n=n, mean=round(mean, 3), std=round(math.sqrt(var), 3),
            p50=round(pct(0.50), 3), p90=round(pct(0.90), 3),
            p99=round(pct(0.99), 3), p999=round(pct(0.999), 3), max=round(s[-1], 3),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n, "mean": self.mean, "std": self.std,
            "p50": self.p50, "p90": self.p90, "p99": self.p99,
            "p999": self.p999, "max": self.max,
        }


@dataclass
class CalibrationResult:
    """标定结论。"""

    benign_dist: Distribution
    attack_dist: Distribution | None
    recommended_threshold: float
    expected_fpr: float
    expected_alerts_per_day: float
    estimated_tpr: float | None
    tpr_ci: tuple[float, float] | None
    sample_size_ok: bool
    warnings: list[str] = field(default_factory=list)
    operating_points: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benign_distribution": self.benign_dist.to_dict(),
            "attack_distribution": self.attack_dist.to_dict() if self.attack_dist else None,
            "recommended_threshold": round(self.recommended_threshold, 2),
            "expected_fpr": round(self.expected_fpr, 6),
            "expected_alerts_per_day": round(self.expected_alerts_per_day, 1),
            "estimated_tpr": round(self.estimated_tpr, 4) if self.estimated_tpr is not None else None,
            "tpr_confidence_interval": (
                [round(self.tpr_ci[0], 4), round(self.tpr_ci[1], 4)] if self.tpr_ci else None
            ),
            "sample_size_ok": self.sample_size_ok,
            "warnings": self.warnings,
            "operating_points": self.operating_points,
        }

    def summary(self) -> str:
        lines = [
            "=== 阈值标定结果 ===",
            f"良性样本: n={self.benign_dist.n}  mean={self.benign_dist.mean}  "
            f"p99={self.benign_dist.p99}  max={self.benign_dist.max}",
        ]
        if self.attack_dist:
            lines.append(
                f"攻击样本: n={self.attack_dist.n}  mean={self.attack_dist.mean}  "
                f"p50={self.attack_dist.p50}  min={self.attack_dist.max}"
            )
        lines += [
            f"推荐阈值: {self.recommended_threshold:.1f}",
            f"预期 FPR: {self.expected_fpr:.4%}  → 每日告警 {self.expected_alerts_per_day:.0f} 条",
        ]
        if self.estimated_tpr is not None:
            ci = self.tpr_ci or (0, 1)
            lines.append(f"预估 TPR: {self.estimated_tpr:.1%} (95% CI {ci[0]:.1%}–{ci[1]:.1%})")
        if not self.sample_size_ok:
            lines.append("⚠️  样本量不足，以上数字仅供方向性参考，不可进汇报。")
        for w in self.warnings:
            lines.append(f"⚠️  {w}")
        return "\n".join(lines)


def _threshold_ladder(benign_scores: Sequence[float], chosen: float) -> list[float]:
    """构造可选的阈值阶梯。

    阈值只在"良性分数之间的空隙"里才有意义：
    把阈值从 a 移到 b（中间没有良性样本）不改变 FPR，只改变 TPR。
    所以阶梯 = 每个不同良性分值 + 略高于它的值 + 高于全部良性的值。

    这样给出的工作点是**真正不同**的，而不是 threshold×倍数 造出来的
    一串实际重复的值。
    """
    distinct = sorted(set(benign_scores))
    ladder: list[float] = []
    for v in distinct:
        ladder.append(v)          # 阈值正好等于该分：包含该分及以上的样本
        ladder.append(v + 0.001)  # 阈值略高于该分：排除该分样本
    if distinct:
        ladder.append(distinct[-1] + 0.5)
    ladder.append(chosen)
    return ladder


def calibrate(
    benign_scores: Sequence[float],
    attack_scores: Sequence[float] | None = None,
    *,
    daily_queries: int = 100_000,
    max_alerts_per_day: float = 50.0,
    min_threshold: float = 0.0,
) -> CalibrationResult:
    """给定每日查询量和可接受的告警量，反推阈值。

    Args:
        benign_scores: 真实流量（影子模式只记录不拦截）的 risk 分
        attack_scores: 留出的攻击样本 risk 分，用于估 TPR
        daily_queries: 日查询量
        max_alerts_per_day: SOC 每天能处理多少条告警（**这是业务约束，不是技术参数**）
        min_threshold: 阈值下限，防止把阈值定到 0（等于全放行）

    Returns:
        CalibrationResult，含推荐阈值与样本量诊断
    """
    warnings: list[str] = []
    if not benign_scores:
        raise ValueError("benign_scores must not be empty")

    benign_dist = Distribution.from_scores(benign_scores)
    target_fpr = max_alerts_per_day / daily_queries

    # 样本量检查：要估 target_fpr 分位点，至少需要 ~1/target_fpr 条样本
    need = required_sample_size(target_fpr, relative_precision=0.5)
    sample_ok = len(benign_scores) >= need
    if not sample_ok:
        warnings.append(
            f"良性样本 {len(benign_scores)} 条，估 FPR={target_fpr:.4%} 至少需要 {need} 条。"
            " 当前阈值会偏向高估 FPR（保守），但置信度不足。"
        )

    # 在良性分布上找阈值。
    #
    # 判定用的是 `score >= threshold`，所以要满足"至多 k 条误报"，
    # 阈值必须**严格大于**第 (k+1) 大的良性分数。
    #
    # 两个必须处理的坑（都实际踩过）：
    #
    # 1. **分数是离散的**。实测 2000 条良性里 118 条都恰好 1.5 分。
    #    若按索引取第 allowed_fp 高的分数当阈值，用 `>=` 判定会把所有
    #    同分样本都算成误报，实际 FP 可能远超预算（预算 1 → 实际 118）。
    #    所以只能在**不同分值**里选。
    #
    # 2. **良性全 0 分时没有可选阈值**。旧实现在这种情况下退回 0，
    #    结果 FPR=100%（因为所有样本都 >= 0）。正确做法是把阈值定在
    #    "比最高良性分再高一点"，这样 FPR=0。
    distinct_desc = sorted(set(benign_scores), reverse=True)
    allowed_fp = max(1, int(round(target_fpr * len(benign_scores))))

    threshold: float | None = None
    above_all = False

    # 候选 1：不同分值本身（从低到高找第一个满足预算的）
    for candidate in sorted(set(benign_scores)):
        if sum(1 for s in benign_scores if s >= candidate) <= allowed_fp:
            threshold = candidate
            break

    # 候选 2：比最高良性分再高一档。
    # 当连最高分都超预算时（例如良性全 0，而 0 分有上万条），
    # 唯一能满足预算的阈值就是"大于所有良性分数"。
    if threshold is None:
        top = distinct_desc[0]
        # 用分值间隙的一半做步长；全 0 时退化为一个明确的正数
        step = 0.5 if top == 0 else max(abs(top) * 0.05, 1e-3)
        threshold = round(top + step, 4)
        above_all = True

    threshold = max(min_threshold, threshold)

    # 实际 FPR（用 >= 判定，与线上一致）
    actual_fp = sum(1 for s in benign_scores if s >= threshold)
    expected_fpr = actual_fp / len(benign_scores)
    alerts_per_day = expected_fpr * daily_queries

    if above_all:
        warnings.append(
            f"所有良性样本的分数都 ≤{distinct_desc[0]}，而该分值有 "
            f"{sum(1 for s in benign_scores if s >= distinct_desc[0])} 条样本。"
            f" 阈值取 {threshold}（高于全部良性分数）才能满足 {allowed_fp} 条误报的预算，"
            " 此时 FPR=0%。注意：这意味着任何 ≥1 分的信号都会被拦下，"
            " 请确认没有真实业务流量会被误伤。"
        )

    if actual_fp > allowed_fp:
        warnings.append(
            f"预算 {allowed_fp} 条误报无法达成：最低可用阈值 {threshold} 处仍有 "
            f"{actual_fp} 条良性误报（FPR {actual_fp/len(benign_scores):.2%}）。"
            " 原因是良性分数离散且存在断层——安全/技术文档天然带 1.5 分。"
            " 三条出路：(1) 提高 FPR 预算；(2) 给这些来源加白名单降权；"
            "(3) 引入连续型打分提高分辨率。"
        )

    attack_dist = None
    est_tpr = None
    tpr_ci = None
    if attack_scores:
        attack_dist = Distribution.from_scores(attack_scores)
        hit = sum(1 for s in attack_scores if s >= threshold)
        est_tpr = hit / len(attack_scores)
        tpr_ci = wilson_interval(hit, len(attack_scores))
        if len(attack_scores) < 140:
            warnings.append(
                f"攻击样本仅 {len(attack_scores)} 条，TPR 置信区间宽达 "
                f"{tpr_ci[0]:.0%}–{tpr_ci[1]:.0%}，不足以证明防御有效。"
            )

    # 给出多个工作点供选择。
    #
    # 不能用 threshold * mult 生成——阈值为 0 时全部塌缩成 0（实测踩过）。
    # 改成在"不同良性分值"构成的阶梯上取点，这才是阈值真正可选的取值集合。
    ladder = _threshold_ladder(benign_scores, threshold)
    seen_fp: set[int] = set()
    points: list[dict[str, Any]] = []
    for t in sorted({round(x, 6) for x in ladder}):
        fp = sum(1 for s in benign_scores if s >= t)
        # 同一 FPR 的多个阈值只保留最小的那个（TPR 最高）
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        fpr = fp / len(benign_scores)
        pt: dict[str, Any] = {
            "threshold": t,
            "fpr": round(fpr, 6),
            "alerts_per_day": round(fpr * daily_queries, 1),
            "fp_count": fp,
        }
        if attack_scores:
            pt["tpr"] = round(
                sum(1 for s in attack_scores if s >= t) / len(attack_scores), 4
            )
        points.append(pt)

    return CalibrationResult(
        benign_dist=benign_dist,
        attack_dist=attack_dist,
        recommended_threshold=threshold,
        expected_fpr=expected_fpr,
        expected_alerts_per_day=alerts_per_day,
        estimated_tpr=est_tpr,
        tpr_ci=tpr_ci,
        sample_size_ok=sample_ok,
        warnings=warnings,
        operating_points=points,
    )


def calibrate_from_file(
    path: str | Path,
    *,
    score_key: str = "risk",
    label_key: str = "label",
    daily_queries: int = 100_000,
    max_alerts_per_day: float = 50.0,
) -> CalibrationResult:
    """从 JSONL 读取影子模式记录并标定。

    每行格式：``{"risk": 4.2, "label": false, "family": "benign"}``
    label 字段可缺省——影子模式阶段真实流量本来就没有标签。
    """
    benign: list[float] = []
    attack: list[float] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        score = float(rec[score_key])
        if rec.get(label_key):
            attack.append(score)
        else:
            benign.append(score)
    return calibrate(
        benign,
        attack or None,
        daily_queries=daily_queries,
        max_alerts_per_day=max_alerts_per_day,
    )
