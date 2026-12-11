"""审核流：信任登记表 + 隔离队列。

替代"按目录名降权"的做法——降权必须绑定**已审核的内容哈希**，
否则攻击者把毒文档传到 `security-wiki/` 就自动获得豁免。
"""

from guardlab.review.queue import QuarantineItem, QuarantineQueue
from guardlab.review.trust import (
    DEFAULT_TRUST_PATH,
    TrustEntry,
    TrustRegistry,
    TrustState,
    content_hash,
)

__all__ = [
    "TrustRegistry",
    "TrustEntry",
    "TrustState",
    "content_hash",
    "DEFAULT_TRUST_PATH",
    "QuarantineQueue",
    "QuarantineItem",
]
