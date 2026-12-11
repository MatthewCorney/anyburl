"""Chain grounding engine: count body-chain groundings without materialising.

Internal machinery used by :mod:`anyburl.rule_evaluation`, prediction and the
walk engine; not part of the public API.
"""

from .paths import PathCounter, distinct_path_counter, path_counter_for
from .plan import ChainPlan
from .scanner import ChainScanner
from .tables import (
    CsrDirection,
    CsrTables,
    build_csr_tables,
    chain_level_types,
    forward_csr_tables,
    reverse_csr_tables,
)

__all__ = [
    "ChainPlan",
    "ChainScanner",
    "CsrDirection",
    "CsrTables",
    "PathCounter",
    "build_csr_tables",
    "chain_level_types",
    "distinct_path_counter",
    "forward_csr_tables",
    "path_counter_for",
    "reverse_csr_tables",
]
