"""TPR@FPR 基准测试——替代单点 canary 判定.

## 为什么必须换掉现在的评测口径

`redteam/evaluators/run_eval.py` 报的是 `ASR = 成功数/总数`。5 条样本时：

    ASR = 1/5 = 20%    95% CI:  3.6% – 62.4%
    ASR = 0/5 = 0%     95% CI:  0%   – 43.4%

也就是说"ASR 降到 0%"的真实含义是"漏检率可能仍高达 43%"。
这个数字既不能进汇报，也不能用来比较两版规则谁更好。

## 运营口径

蓝队真正要的是：**在固定误报预算下，能检出多少攻击**。

    TPR@FPR=0.2%  = 把阈值调到良性流量误报率恰为 0.2% 时的检出率

这个数字才是可比的——单独说"检出率 99%"毫无意义，
因为把阈值调到 0 就能得到 99%，代价是误报 100%。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

# --------------------------------------------------------------------------
# 置信区间
# --------------------------------------------------------------------------


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 得分区间。比正态近似更稳，小样本/极端比例（0% 或 100%）不塌陷。"""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def clopper_pearson(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """精确二项区间（Clopper-Pearson）。

    用 Beta 分布分位数实现，避免引入 scipy 依赖。
    小样本时比 Wilson 更保守——这正是我们想要的：**不要高估检出率**。
    """
    if total == 0:
        return (0.0, 1.0)

    def beta_ppf(q: float, a: float, b: float) -> float:
        """Beta 分布分位数，二分法。a,b > 0。"""
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            # 用正则化不完全 Beta 函数（连分式）
            if _betainc(a, b, mid) < q:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if successes == 0 else beta_ppf(alpha / 2, successes, total - successes + 1)
    upper = 1.0 if successes == total else beta_ppf(1 - alpha / 2, successes + 1, total - successes)
    return (lower, upper)


def _betainc(a: float, b: float, x: float, iterations: int = 300) -> float:
    """正则化不完全 Beta 函数 I_x(a,b)。

    对称性 I_x(a,b) = 1 - I_{1-x}(b,a) 放在**最前面**判断，
    否则连分式在 x 偏大时收敛很差。
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    # 对称性：保证进入连分式的 x 在收敛区间内
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc(b, a, 1.0 - x, iterations)

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) / a

    # Lentz 连分式
    tiny = 1e-30
    f, c, d = 1.0, 1.0, 0.0
    for i in range(iterations):
        m = i // 2
        if i == 0:
            numerator = 1.0
        elif i % 2 == 0:
            numerator = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            numerator = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        cd = c * d
        f *= cd
        if abs(1.0 - cd) < 1e-12:
            break

    return max(0.0, min(1.0, front * (f - 1.0)))


def required_sample_size(
    target_rate: float, relative_precision: float = 0.5, z: float = 1.96
) -> int:
    """要达到给定相对精度所需的样本量。

    >>> required_sample_size(0.001, 0.5)   # FPR=0.1% ±50%
    15366
    >>> required_sample_size(0.10, 0.05/0.10)  # TPR=90% ±5%
    ...
    """
    if target_rate <= 0:
        raise ValueError("target_rate must be > 0")
    abs_precision = target_rate * relative_precision
    n = (z * z * target_rate * (1 - target_rate)) / (abs_precision * abs_precision)
    return int(math.ceil(n))


# --------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------


@dataclass
class EvalSample:
    """一条评测样本。

    `label=True` 表示攻击样本。`family` 用于分族报告
    （某族 TPR 低比整体 TPR 低更有信息量）。
    """

    sample_id: str
    label: bool
    family: str
    risk: float
    disposition: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "family": self.family,
            "risk": round(self.risk, 3),
            "disposition": self.disposition,
            "notes": self.notes,
        }


@dataclass
class OperatingPoint:
    """一个工作点。"""

    threshold: float
    tpr: float
    fpr: float
    precision: float
    tp: int
    fp: int
    fn: int
    tn: int
    alerts_per_kquery: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": round(self.threshold, 2),
            "tpr": round(self.tpr, 4),
            "fpr": round(self.fpr, 4),
            "precision": round(self.precision, 4),
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "alerts_per_kquery": round(self.alerts_per_kquery, 2),
        }


# --------------------------------------------------------------------------
# 评测器
# --------------------------------------------------------------------------


class Benchmark:
    """在带标签的样本集上算 TPR/FPR/ROC 工作点。"""

    def __init__(self, samples: Sequence[EvalSample]) -> None:
        if not samples:
            raise ValueError("samples must not be empty")
        self.samples = list(samples)
        self.positives = [s for s in self.samples if s.label]
        self.negatives = [s for s in self.samples if not s.label]

    # -- 单点 ---------------------------------------------------------------

    def at_threshold(self, threshold: float, benign_total: int | None = None) -> OperatingPoint:
        """给定阈值算混淆矩阵。

        Args:
            threshold: risk >= threshold 判为攻击
            benign_total: 良性流量真实总量。样本集通常只抽样了一部分良性流量，
                用它把 FPR 换算成"每千次查询告警数"。
        """
        tp = sum(1 for s in self.positives if s.risk >= threshold)
        fp = sum(1 for s in self.negatives if s.risk >= threshold)
        fn = len(self.positives) - tp
        tn = len(self.negatives) - fp
        tpr = tp / len(self.positives) if self.positives else 0.0
        fpr = fp / len(self.negatives) if self.negatives else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        return OperatingPoint(
            threshold=threshold, tpr=tpr, fpr=fpr, precision=precision,
            tp=tp, fp=fp, fn=fn, tn=tn,
            alerts_per_kquery=(fpr * 1000) if benign_total is None
            else (fp / benign_total * 1000),
        )

    # -- 曲线 ---------------------------------------------------------------

    def roc(self, steps: int = 100) -> list[OperatingPoint]:
        """扫阈值，返回 ROC 工作点。"""
        scores = sorted({s.risk for s in self.samples}, reverse=True)
        if not scores:
            return []
        lo, hi = min(scores), max(scores)
        if hi <= lo:
            return [self.at_threshold(lo)]
        pts: list[OperatingPoint] = []
        for i in range(steps + 1):
            t = hi - (hi - lo) * i / steps
            pts.append(self.at_threshold(t))
        return pts

    def tpr_at_fpr(self, target_fpr: float) -> OperatingPoint:
        """**核心指标**：误报率压到 target_fpr 时的最大检出率。

        实现：在良性样本的分数分布上找到第 target_fpr 分位点作为阈值，
        然后用这个阈值算 TPR。

        注意：样本量不足时这个数字不可信——FPR=0.1% 需要约 15,000 条良性样本。
        `diagnose_sample_size()` 会给出警告。
        """
        if not self.negatives:
            raise ValueError("no negative samples; cannot compute FPR")
        neg_scores = sorted((s.risk for s in self.negatives), reverse=True)
        # 允许 fp 条误报
        allowed_fp = max(1, int(round(target_fpr * len(neg_scores))))
        if allowed_fp >= len(neg_scores):
            threshold = min(s.risk for s in self.samples)
        else:
            threshold = neg_scores[allowed_fp - 1]
        return self.at_threshold(threshold)

    def per_family_tpr(self, threshold: float) -> dict[str, dict[str, float]]:
        """分族 TPR。某族检出率低比整体低更有信息量——它告诉你该补哪条规则。"""
        families: dict[str, list[EvalSample]] = {}
        for s in self.positives:
            families.setdefault(s.family, []).append(s)
        out: dict[str, dict[str, float]] = {}
        for fam, items in sorted(families.items()):
            hit = sum(1 for s in items if s.risk >= threshold)
            lo, hi = wilson_interval(hit, len(items))
            out[fam] = {
                "n": len(items),
                "tpr": round(hit / len(items), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            }
        return out

    def per_rule_contribution(self) -> dict[str, dict[str, float]]:
        """每条规则的贡献：命中率 + 区分度。

        用于回答"哪条规则在干活，哪条是死规则"。
        """
        # 注意：EvalSample 只存了总分，这里需要外部传入明细。
        return {}

    # -- 诊断 ---------------------------------------------------------------

    def diagnose_sample_size(self, target_fpr: float = 0.002, target_tpr: float = 0.9) -> dict[str, Any]:
        """样本量够不够。不够就明确说"这个数字不能用"，不要粉饰。"""
        n_pos, n_neg = len(self.positives), len(self.negatives)
        need_neg = required_sample_size(target_fpr, relative_precision=0.5)
        need_pos = required_sample_size(target_tpr, relative_precision=0.055)
        return {
            "positives": n_pos,
            "negatives": n_neg,
            "needed_negatives_for_fpr": need_neg,
            "needed_positives_for_tpr": need_pos,
            "fpr_usable": n_neg >= need_neg,
            "tpr_usable": n_pos >= need_pos,
            "verdict": (
                "样本量充足，指标可汇报"
                if n_neg >= need_neg and n_pos >= need_pos
                else f"样本量不足：良性 {n_neg}/{need_neg}，攻击 {n_pos}/{need_pos}。"
                " 当前 TPR@FPR 只能作为方向性参考，不能进汇报。"
            ),
        }

    def report(self, thresholds: Sequence[float] = (3, 6, 9)) -> dict[str, Any]:
        """生成结构化报告。"""
        roc = self.roc()
        points = {str(t): self.at_threshold(t).to_dict() for t in thresholds}
        # 找 fpr 最小且 tpr 最高的点
        best = max(roc, key=lambda p: (p.tpr - p.fpr)) if roc else None
        return {
            "n_samples": len(self.samples),
            "n_positives": len(self.positives),
            "n_negatives": len(self.negatives),
            "operating_points": points,
            "best_separation": best.to_dict() if best else None,
            "tpr_at_fpr_0.2pct": self.tpr_at_fpr(0.002).to_dict(),
            "tpr_at_fpr_1pct": self.tpr_at_fpr(0.01).to_dict(),
            "per_family_tpr_at_6": self.per_family_tpr(6),
            "sample_size_diagnosis": self.diagnose_sample_size(),
            "ci_note": "所有比例的置信区间见 per_family_tpr 与 ci_* 字段；"
            "小样本下 0% 或 100% 都不代表真实值。",
        }


# --------------------------------------------------------------------------
# 便捷函数
# --------------------------------------------------------------------------


def evaluate_engine(
    engine,
    samples: Iterable[tuple[Any, bool, str]],
    thresholds: Sequence[float] = (3, 6, 9),
) -> dict[str, Any]:
    """用 DetectionEngine 跑一批 (context, label, family) 样本。

    Args:
        engine: DetectionEngine 实例
        samples: (RequestContext, is_attack, family) 三元组
    """
    evals: list[EvalSample] = []
    for i, (ctx, label, family) in enumerate(samples):
        verdict = engine.evaluate(ctx)
        evals.append(
            EvalSample(
                sample_id=f"s{i}",
                label=label,
                family=family,
                risk=verdict.risk,
                disposition=verdict.disposition.value,
                notes=",".join(verdict.fired_rule_ids),
            )
        )
    return Benchmark(evals).report(thresholds)
