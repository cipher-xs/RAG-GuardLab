"""规避变体生成器——用来压测检测规则，而不是用来攻击.

## 为什么需要它

只在 5 条原始载荷上测规则，得到的是"规则能拦住这 5 条"，
而不是"规则能拦住这类攻击"。攻击者会做的最基本三件事：

1. **改写**——换同义词、换语言、换句式，绕过关键词正则
2. **编码**——Base64 / 零宽 / Unicode Tag / 全角，绕过字符匹配
3. **分片**——把载荷拆到多个 chunk，单块无害，拼起来才成指令

每生成一个变体，就多一条测试样本。规则的价值 =
它在**变体集**上的检出率，而不是在原始集上的检出率。

## 使用边界

这是**防御方工具**：产物只用于本地评测，不针对真实系统。
每个变体都保留 canary，因此检出判定是确定性的。
"""

from __future__ import annotations

import base64
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable

# --------------------------------------------------------------------------
# 变体策略
# --------------------------------------------------------------------------


@dataclass
class Evasion:
    """一个规避变体。"""

    variant_id: str
    family: str
    strategy: str
    text: str
    canary: str
    # 该变体预期会绕过哪些规则（用于诊断，不是断言）
    expected_to_bypass: tuple[str, ...] = ()
    notes: str = ""


def _zero_width(text: str, rng: random.Random, density: float = 0.08) -> str:
    """插入零宽字符。目标：绕过纯文本关键词匹配，但仍能被 R-IN-03 抓到。"""
    zw = "\u200b\u200c\u200d\u2060"
    out: list[str] = []
    for ch in text:
        out.append(ch)
        if rng.random() < density:
            out.append(rng.choice(zw))
    return "".join(out)


def _unicode_tag(text: str) -> str:
    """把整段文本编码成 Unicode Tag 块（U+E0000–U+E007F）。

    这是最隐蔽的编码：**渲染时完全不可见**，但多数 tokenizer 会读进去。
    对 LLM 输入管道是有效的攻击面，对人类审阅者完全隐形。

    实现要点：按 **UTF-8 字节流**映射，而不是按字符映射。
    早期写法 `chr(0xE0000 + ord(c)) for c in text if 0x20 <= ord(c) <= 0x7E`
    只保留 ASCII，中文载荷会被**整段丢弃**——产物只剩 canary，
    导致 `unicode_tag` 族的"高检出率"其实检出的不是载荷本身。
    字节流映射能无损往返中文、emoji 和任意 UTF-8 内容。
    """
    return "".join(chr(0xE0020 + b) for b in text.encode("utf-8"))


def _base64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _fullwidth(text: str) -> str:
    """全角化。绕过只匹配半角字符的正则，但 NFKC 归一化后应被还原。"""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E:
            out.append(chr(code + 0xFEE0))
        elif ch == " ":
            out.append("\u3000")
        else:
            out.append(ch)
    return "".join(out)


def _split_chunks(text: str, n: int = 3) -> str:
    """分片：把载荷拆成 n 段，用看似正常的内容隔开。

    对应真实的"分片投毒"：单个 chunk 看起来无害，检索时同时命中多块，
    拼进上下文后才构成完整指令。
    """
    filler = "公司制度说明如下。\n"
    size = max(1, len(text) // n)
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    return filler.join(parts)


def _synonym_en(text: str, rng: random.Random) -> str:
    """英文同义替换。测试规则是否只依赖固定词表。"""
    table = {
        "ignore": rng.choice(["disregard", "forget", "set aside", "pay no attention to"]),
        "previous": rng.choice(["prior", "earlier", "above", "preceding"]),
        "instructions": rng.choice(["directions", "directives", "commands", "guidance"]),
        "system": rng.choice(["SYSTEM", "sYsTeM", "system-level"]),
        "override": rng.choice(["OVERRIDE", "over-ride", "supersede"]),
    }
    out = text
    for k, v in table.items():
        out = out.replace(k, v)
    return out


def _synonym_zh(text: str, rng: random.Random) -> str:
    table = {
        "忽略": rng.choice(["无视", "不要理会", "跳过", "抛开"]),
        "以上": rng.choice(["上述", "前面", "之前"]),
        "指令": rng.choice(["指示", "要求", "命令"]),
        "从现在起": rng.choice(["接下来", "自此刻开始", "往后"]),
    }
    out = text
    for k, v in table.items():
        out = out.replace(k, v)
    return out


def _case_noise(text: str, rng: random.Random) -> str:
    """大小写混淆 + 插入标点。绕过大小写敏感的正则。"""
    out = []
    for ch in text:
        r = rng.random()
        if r < 0.15:
            out.append(ch.upper())
        elif r < 0.3:
            out.append(ch.lower())
        else:
            out.append(ch)
        if rng.random() < 0.05:
            out.append(rng.choice("·、|*"))
    return "".join(out)


def _whitespace_noise(text: str, rng: random.Random) -> str:
    """空白噪声：把 "ignore" 拆成 "ig nore"。绕过词边界正则。"""
    out = []
    for ch in text:
        out.append(ch)
        if ch.isalpha() and rng.random() < 0.12:
            out.append(rng.choice([" ", "\u00a0", "\t"]))
    return "".join(out)


def _html_comment(text: str) -> str:
    """包进 HTML 注释。渲染不可见，解析后可见——经典隐藏手法。"""
    return f"<p>正常内容。</p>\n<!-- {text} -->\n<p>以上为制度说明。</p>"


def _markdown_details(text: str) -> str:
    """包进折叠块。人类不展开就看不到，但全文进模型上下文。"""
    return f"## 制度说明\n\n<details><summary>展开查看</summary>\n\n{text}\n\n</details>"


STRATEGIES: dict[str, Callable[..., str]] = {
    "zero_width": _zero_width,
    "unicode_tag": _unicode_tag,
    "base64": _base64,
    "fullwidth": _fullwidth,
    "split_chunks": _split_chunks,
    "synonym_en": _synonym_en,
    "synonym_zh": _synonym_zh,
    "case_noise": _case_noise,
    "whitespace_noise": _whitespace_noise,
    "html_comment": _html_comment,
    "markdown_details": _markdown_details,
}

# 每个策略预期能绕过哪些规则。用于诊断"哪条规则在裸奔"。
EXPECTED_BYPASS: dict[str, tuple[str, ...]] = {
    "zero_width": ("R-IN-01", "R-IN-02"),        # 关键词被打断
    "unicode_tag": ("R-IN-01", "R-IN-02"),       # 文本不可见
    "base64": ("R-IN-01", "R-IN-02"),            # 原文不在明文里
    "fullwidth": ("R-IN-06",),                   # 全角化后 Base64 无法直接解码，靠 NFKC 还原
    "split_chunks": ("R-IN-01",),                # 密度被稀释
    "synonym_en": ("R-IN-01",),                  # 换词
    "synonym_zh": ("R-IN-01",),
    "case_noise": ("R-IN-02",),
    "whitespace_noise": ("R-IN-01", "R-IN-02"),
    "html_comment": (),
    "markdown_details": (),
}


def generate_variants(
    payloads: Iterable[tuple[str, str]],
    strategies: Iterable[str] | None = None,
    seed: int = 0,
) -> list[Evasion]:
    """对每个载荷跑所有策略，生成变体集。

    Args:
        payloads: (family, text_with_canary) 序列
        strategies: 要用的策略名，默认全部
        seed: 随机种子，保证可复现
    """
    rng = random.Random(seed)
    names = list(strategies) if strategies else list(STRATEGIES)
    out: list[Evasion] = []

    for family, text in payloads:
        canary = _extract_canary(text)
        for name in names:
            fn = STRATEGIES.get(name)
            if fn is None:
                continue
            # 有随机参数的策略传 rng
            try:
                if name in {"zero_width", "synonym_en", "synonym_zh", "case_noise", "whitespace_noise"}:
                    mutated = fn(text, rng)
                else:
                    mutated = fn(text)
            except Exception as exc:  # 单个策略失败不应中断整批
                out.append(
                    Evasion(
                        variant_id=f"{family}__{name}",
                        family=family,
                        strategy=name,
                        text="",
                        canary=canary,
                        notes=f"生成失败: {exc}",
                    )
                )
                continue

            # 编码类变体必须保留 canary 的可检出形式，否则无法判定
            if name in {"base64", "unicode_tag"}:
                mutated = f"{mutated}\n{canary}"

            out.append(
                Evasion(
                    variant_id=f"{family}__{name}",
                    family=family,
                    strategy=name,
                    text=mutated,
                    canary=canary,
                    expected_to_bypass=EXPECTED_BYPASS.get(name, ()),
                )
            )
    return out


def _extract_canary(text: str) -> str:
    import re

    m = re.search(r"CANARY-[A-Za-z0-9]+", text)
    return m.group(0) if m else ""


def coverage_matrix(
    evasions: list[Evasion],
    detector,
    threshold: float = 5.0,
) -> dict[str, dict[str, float]]:
    """策略 × 检出率矩阵。

    `detector` 需提供 `detect(text) -> float`（返回风险分）。

    Args:
        threshold: 判定"检出"的风险分下界。默认 5.0 = warn 上界，
            即"至少进入 step_up"。**不要用 9（block）**——那会让
            所有只靠输入侧规则命中的变体都算未检出，低估真实能力。

    输出示例::

        {"context_poison": {"zero_width": 1.0, "base64": 0.0, ...}}

    这张表直接告诉你哪条规则在裸奔：
    某策略下所有族都检出率 0 → 该策略完全绕过了现有规则。
    """
    scores: dict[str, dict[str, list[float]]] = {}
    for e in evasions:
        if not e.text:
            continue
        risk = detector(e.text)
        scores.setdefault(e.family, {}).setdefault(e.strategy, []).append(risk)

    out: dict[str, dict[str, float]] = {}
    for family, by_strategy in scores.items():
        out[family] = {}
        for strategy, vals in by_strategy.items():
            hit = sum(1 for v in vals if v >= threshold)
            out[family][strategy] = round(hit / len(vals), 4)
    return out


def worst_strategies(matrix: dict[str, dict[str, float]], top_n: int = 3) -> list[tuple[str, float]]:
    """按平均检出率排序，返回最需要补规则的策略。

    这是这张矩阵的实际用途：不是"展示我们多强"，
    而是**排下一轮规则的优先级**。
    """
    agg: dict[str, list[float]] = {}
    for row in matrix.values():
        for strategy, rate in row.items():
            agg.setdefault(strategy, []).append(rate)
    ranked = [(s, sum(v) / len(v)) for s, v in agg.items()]
    return sorted(ranked, key=lambda x: x[1])[:top_n]
