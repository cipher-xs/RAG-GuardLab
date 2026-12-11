"""RAG-GuardLab · 运行时检测与防御包.

与 `redteam/` 的分工：
    redteam/  = 攻击者视角，生成载荷、算 ASR
    guardlab/ = 运营视角，采集信号、跑规则、算 TPR@FPR

子模块：
    signals/  四层信号采集器（输入 / 检索 / 输出 / 工具）
    rules/    声明式规则引擎 + 风险打分 + 分级处置
    eval/     TPR@FPR 基准测试与影子模式阈值标定
"""

from guardlab.version import __version__

__all__ = ["__version__"]
