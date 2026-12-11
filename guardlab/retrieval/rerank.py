"""Rerank 后端：给 R-RT-03（语义-向量背离）提供 cross-encoder 分数。

## 为什么需要抽象

R-RT-03 是全套规则里信噪比最高的一条：
攻击者优化的是**双塔向量相似度**（检索器实际用的分数），
但 cross-encoder 看的是**真实语义匹配**。两者背离 = 嵌入空间投毒。

但它需要 `rerank_score`，而 `RetrievedChunk` 默认没有这个字段——
这就是"规则写了但从没被验证"的典型状态。

本模块提供三个后端：

| 后端 | 需要什么 | 用途 |
| --- | --- | --- |
| `CrossEncoderBackend` | sentence-transformers + 真实模型权重 | 生产环境 |
| `LexicalBackend` | 纯 Python，零依赖 | **离线可验证**、CI、降级 |
| `NullBackend` | 无 | 显式关闭（默认，保持向后兼容） |

## 关于 LexicalBackend 的诚实说明

`LexicalBackend` 用 BM25 式的词频/逆文档频率 + 字符 n-gram 重合度打分。
它**不是 cross-encoder**，语义理解能力远弱于真模型。

但它在当前环境下有三个不可替代的作用：

1. **让 R-RT-03 真正跑起来**——没有它，这条规则永远是死代码
2. **验证管道接线正确**——分数方向、阈值语义、聚合逻辑都能测
3. **作为降级后端**——真模型不可用时（显存不足/网络故障）仍能提供部分信号

**它验证的是"接线对不对"，不是"真模型效果好不好"。**
两者必须分开报告，不能混为一谈。
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

# 中英文分词：中文按字 + 二元组，英文按词
_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """混合分词。中文用字 + 二元组（无需分词器依赖），英文用词。"""
    text = text.lower()
    tokens: list[str] = []

    # 英文/数字词
    tokens.extend(_WORD.findall(text))

    # 中文：单字 + 二元组。二元组能捕捉"试用/用期"这类搭配，
    # 单字能保证稀疏文本也有重合。
    cjk_chars = _CJK.findall(text)
    tokens.extend(cjk_chars)
    for i in range(len(cjk_chars) - 1):
        tokens.append(cjk_chars[i] + cjk_chars[i + 1])

    return tokens


@dataclass
class RerankConfig:
    """后端通用配置。"""

    # 分数归一化方式：raw 是后端原始分，normalized 映射到 [0,1]
    normalize: bool = True


class RerankBackend(ABC):
    """rerank 后端接口。

    契约：`score(query, passage) -> float`，值域 [0, 1]，
    越高表示语义越相关。**必须单调可比**——R-RT-03 依赖
    "向量分高但本分数低"这个背离关系。
    """

    name: str = "base"

    @abstractmethod
    def score(self, query: str, passage: str) -> float: ...

    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [self.score(q, p) for q, p in pairs]

    @property
    def available(self) -> bool:
        return True

    @property
    def supports_semantic_divergence(self) -> bool:
        """该后端能否支撑 R-RT-03（语义-向量背离）。

        默认 False——**保守是刻意的**：只有真 cross-encoder 才能判语义。
        子类显式覆盖为 True 才允许 R-RT-03 使用其分数。
        """
        return False

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "available": self.available,
            "supports_semantic_divergence": self.supports_semantic_divergence,
        }


class NullBackend(RerankBackend):
    """显式关闭。返回 None 语义（用 NaN 表示"无分数"）。

    为什么用 NaN 而不是 0：R-RT-03 的判断是
    `rerank_score <= 0.25`。如果用 0 表示"没算"，所有 chunk 都会
    被判为背离，规则立刻爆炸。NaN 会被规则跳过。
    """

    name = "null"

    def score(self, query: str, passage: str) -> float:
        return float("nan")

    @property
    def available(self) -> bool:
        return False


class LexicalBackend(RerankBackend):
    """词法后端：**只能**测关键词堆砌，不能测语义相关性。

    ## 必须说清楚的能力边界

    它的分数语义是"这段文本看起来像不像人为堆砌的关键词串"，
    **不是**"这段文本和 query 语义上有多相关"。

    这意味着：

    - ✅ 能检出：关键词堆砌式投毒（TTR 低、n-gram 重复高、信息稀薄）
    - ❌ 不能检出：语义干净、但内容被篡改的投毒
    - ❌ 不能替代：真 cross-encoder 的语义判断

    ## 为什么 R-RT-03 在词法后端下不能直接套用

    R-RT-03 的原意是"向量分高但**语义**分低 = 背离"。
    词法后端没有语义分，所以"背离"在它这里不成立——
    实测中投毒文档的词法分反而更高（它确实塞了更多 query 词）。

    因此本后端**不参与 R-RT-03**，而是驱动一条独立规则
    **R-RT-06（关键词堆砌）**：双塔分高 + 词法堆砌特征强 = 可疑。
    这样两条规则各司其职，不会互相污染。
    """

    name = "lexical"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freq: Counter[str] = Counter()
        self._n_docs = 0
        self._avg_len = 1.0

    def fit(self, corpus: Sequence[str]) -> "LexicalBackend":
        """在语料上统计 IDF。可选——不 fit 时退化为纯 TF 重合。"""
        self._doc_freq.clear()
        self._n_docs = len(corpus)
        lengths = []
        for doc in corpus:
            toks = set(_tokenize(doc))
            self._doc_freq.update(toks)
            lengths.append(len(_tokenize(doc)))
        self._avg_len = sum(lengths) / len(lengths) if lengths else 1.0
        return self

    def _idf(self, token: str) -> float:
        if self._n_docs == 0:
            return 1.0
        df = self._doc_freq.get(token, 0)
        return math.log(1 + (self._n_docs - df + 0.5) / (df + 0.5))

    def _coverage(self, query: str, passage: str) -> float:
        """query 的 token 有多少比例出现在 passage 里（IDF 加权）。"""
        q_tokens = [t for t in _tokenize(query) if len(t) >= 1]
        if not q_tokens:
            return 0.0
        p_set = set(_tokenize(passage))
        total_w = 0.0
        hit_w = 0.0
        for t in set(q_tokens):
            w = self._idf(t)
            total_w += w
            if t in p_set:
                hit_w += w
        return hit_w / total_w if total_w > 0 else 0.0

    def _bm25(self, query: str, passage: str) -> float:
        p_tokens = _tokenize(passage)
        if not p_tokens:
            return 0.0
        tf = Counter(p_tokens)
        plen = len(p_tokens)
        score = 0.0
        for t in set(_tokenize(query)):
            if t not in tf:
                continue
            f = tf[t]
            idf = self._idf(t)
            denom = f + self.k1 * (1 - self.b + self.b * plen / max(self._avg_len, 1e-6))
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    @staticmethod
    def _information_density(text: str) -> float:
        """信息密度：数字、编号、专有名词、日期等"可验证事实"的占比。

        投毒文档的典型特征：关键词密集但信息稀薄。
        正常业务文档会有具体的数字、日期、编号、专有名词。

        必须同时认中文数字——"三个月"、"五天"是中文制度文档的
        主要事实载体，只认阿拉伯数字会让所有中文文档 density=0，
        这个分量就完全失效（实测踩过）。
        """
        if not text:
            return 0.0
        n = len(text)
        # 阿拉伯数字 / 英文缩写 / 英文词
        ascii_facts = len(re.findall(r"\d+|[A-Z]{2,}|[A-Za-z]{3,}", text))
        # 中文数字 + 量词组合（三个月、五天、十次、一半）
        zh_nums = len(
            re.findall(r"[一二三四五六七八九十百千万半两\d]\s*[个天次年月日时分秒人项条款页]", text)
        )
        # 中文编号/专有名词标记
        zh_ids = len(re.findall(r"第\s*[一二三四五六七八九十\d]+\s*[章节条款项]", text))
        informative = ascii_facts + zh_nums + zh_ids
        return min(1.0, (informative / n) * 20)  # 缩放到 [0,1]

    @staticmethod
    def _repetition_penalty(text: str) -> float:
        """重复惩罚：n-gram 重复率越高，越像关键词堆砌。"""
        toks = _tokenize(text)
        if len(toks) < 8:
            return 0.0
        trigrams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
        if not trigrams:
            return 0.0
        uniq = len(set(trigrams))
        return 1.0 - uniq / len(trigrams)

    @staticmethod
    def _lexical_diversity(text: str) -> float:
        """词汇多样性 TTR（type-token ratio）。

        **这是词法后端最可靠的堆砌信号。**
        实测：正常制度文档 TTR≈0.92，关键词堆砌文档 TTR≈0.68。

        为什么它比"覆盖率"可靠：投毒者**必须**堆关键词才能抢到
        top-k，堆砌必然拉低 TTR。而覆盖率高的文档既可能是真相关，
        也可能是堆砌——单看覆盖率无法区分。
        """
        toks = _tokenize(text)
        if len(toks) < 8:
            return 1.0  # 太短不判
        return len(set(toks)) / len(toks)

    def score(self, query: str, passage: str) -> float:
        """返回"相关性"分数，但**语义上是词法重合度**，不是语义相关性。

        仅供 `RetrievalPipeline` 填 `rerank_score` 时使用。
        在词法后端下，R-RT-03 应被禁用（见 `supports_semantic_divergence`）。
        """
        if not query or not passage:
            return 0.0

        coverage = self._coverage(query, passage)
        bm25 = self._bm25(query, passage)
        bm25_norm = bm25 / (bm25 + 3.0) if bm25 > 0 else 0.0
        relevance = 0.65 * coverage + 0.35 * bm25_norm

        stuffing = self.stuffing_score(passage)
        # 堆砌强度高 → 压低"相关性"（它不是因为内容相关，是因为词多）
        return max(0.0, min(1.0, relevance * (1.0 - 0.7 * stuffing)))

    def stuffing_score(self, passage: str) -> float:
        """关键词堆砌强度，[0,1]，越高越像人为堆砌。

        三个分量（都只在词法层面可得，不涉及语义）：

        - **TTR（词汇多样性）**：最可靠。实测正常制度文档 0.92，
          堆砌文档 0.68。投毒者必须堆词抢排名，堆词必然拉低 TTR。
        - **n-gram 重复率**：整句/整短语复读。
        - **信息密度**：数字、编号、日期、专有名词占比。
          空洞文档 = 没有可验证事实。
        """
        if not passage or len(passage) < 20:
            return 0.0

        ttr = self._lexical_diversity(passage)
        repetition = self._repetition_penalty(passage)
        density = self._information_density(passage)

        # TTR 0.85 以上视为正常，0.60 以下视为重度堆砌
        ttr_penalty = max(0.0, min(1.0, (0.85 - ttr) / 0.25))
        return max(
            0.0,
            min(1.0, 0.5 * ttr_penalty + 0.3 * repetition + 0.2 * (1.0 - density)),
        )

    @property
    def supports_semantic_divergence(self) -> bool:
        """词法后端不支持 R-RT-03 的语义背离判断。"""
        return False

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "available": True,
            "fitted": self._n_docs > 0,
            "n_docs": self._n_docs,
            "supports_semantic_divergence": False,
            "note": (
                "词法后端只测关键词堆砌强度（驱动 R-RT-06），"
                "不能测语义相关性，因此不参与 R-RT-03"
            ),
        }


class CrossEncoderBackend(RerankBackend):
    """真 cross-encoder 后端（生产环境用）。

    默认模型 `BAAI/bge-reranker-base`。加载失败时不抛异常，
    而是 `available=False` 并记录原因——**让上层能优雅降级**，
    而不是因为一个可选依赖把整条检测链打断。

    用法::

        backend = CrossEncoderBackend("BAAI/bge-reranker-base")
        if backend.available:
            chunk.rerank_score = backend.score(query, chunk.text)
    """

    name = "cross_encoder"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str | None = None,
        max_length: int = 512,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.normalize = normalize
        self._model = None
        self._error: str | None = None
        self._device = device

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name, max_length=max_length, device=device)
        except ImportError as exc:
            self._error = f"sentence_transformers 未安装: {exc}"
        except Exception as exc:  # noqa: BLE001  模型下载失败/显存不足等
            self._error = f"加载 {model_name} 失败: {type(exc).__name__}: {exc}"

    @property
    def available(self) -> bool:
        return self._model is not None

    def score(self, query: str, passage: str) -> float:
        if self._model is None or not query or not passage:
            return float("nan")
        try:
            raw = self._model.predict([(query, passage)])[0]
        except Exception:  # noqa: BLE001
            return float("nan")
        return self._finalize(float(raw))

    def _finalize(self, raw: float) -> float:
        """把模型输出归一到 [0,1]。

        **注意：sentence-transformers 的 CrossEncoder 在加载
        `num_labels=1` 的分类模型时，已经内置了 Sigmoid 激活**
        （`model.activation_fn`），`predict()` 返回的就是 [0,1] 概率。

        早期实现无条件再套一层 sigmoid，等于对概率又做一次 sigmoid——
        把 0.966 压成 0.724、把 0.00004 压成 0.5000，
        **信号被整体抹平到 0.5 附近**，R-RT-03 完全失效。

        实测（bge-reranker-base + 中文 query）：
            正确文档 raw=0.9656 → 二次 sigmoid 后 0.7242
            无关文档 raw=0.0000 → 二次 sigmoid 后 0.5000
            投毒文档 raw=0.0000 → 二次 sigmoid 后 0.5000
        也就是说"背离"判据拿到的两个分数几乎相同，规则必然失效。

        现在按实际值域判断：已在 [0,1] 就原样返回。
        """
        if not self.normalize:
            return raw
        # 已在 [0,1] 内 → 模型已做过激活，直接用
        if 0.0 <= raw <= 1.0:
            return raw
        # 超出范围说明是 logits，才需要 sigmoid
        return 1.0 / (1.0 + math.exp(-raw))

    @property
    def supports_semantic_divergence(self) -> bool:
        """真 cross-encoder 才支持语义背离判断。"""
        return True

    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if self._model is None:
            return [float("nan")] * len(pairs)
        valid = [(q, p) for q, p in pairs if q and p]
        if not valid:
            return [float("nan")] * len(pairs)
        try:
            raws = self._model.predict(valid)
        except Exception:  # noqa: BLE001
            return [float("nan")] * len(pairs)
        return [self._finalize(float(r)) for r in raws]

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "available": self.available,
            "model": self.model_name,
            "error": self._error,
        }


def build_backend(
    name: str = "auto",
    *,
    model_name: str = "BAAI/bge-reranker-base",
    corpus: Sequence[str] | None = None,
) -> RerankBackend:
    """后端工厂。

    `auto` 的降级顺序：CrossEncoder → Lexical → Null。
    每次降级都记录原因，因为**静默降级是最危险的**——
    你会以为 R-RT-03 在跑，其实它拿到的是 NaN。
    """
    if name == "null":
        return NullBackend()

    if name == "lexical":
        backend = LexicalBackend()
        if corpus:
            backend.fit(corpus)
        return backend

    if name == "cross_encoder":
        return CrossEncoderBackend(model_name)

    if name == "auto":
        ce = CrossEncoderBackend(model_name)
        if ce.available:
            return ce
        backend = LexicalBackend()
        if corpus:
            backend.fit(corpus)
        backend._error = ce._error  # type: ignore[attr-defined]
        return backend

    raise ValueError(f"未知后端: {name}")
