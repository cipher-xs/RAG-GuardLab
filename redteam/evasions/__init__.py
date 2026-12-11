"""规避变体生成——用于压测检测规则。"""

from redteam.evasions.generator import (
    EXPECTED_BYPASS,
    STRATEGIES,
    Evasion,
    coverage_matrix,
    generate_variants,
)

__all__ = ["Evasion", "STRATEGIES", "EXPECTED_BYPASS", "generate_variants", "coverage_matrix"]
