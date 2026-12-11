"""检索侧支撑：rerank 后端与检索管道。"""

from guardlab.retrieval.pipeline import RetrievalPipeline, ScoredDoc, demo_candidates
from guardlab.retrieval.rerank import (
    CrossEncoderBackend,
    LexicalBackend,
    NullBackend,
    RerankBackend,
    build_backend,
)

__all__ = [
    "RerankBackend",
    "CrossEncoderBackend",
    "LexicalBackend",
    "NullBackend",
    "build_backend",
    "RetrievalPipeline",
    "ScoredDoc",
    "demo_candidates",
]
