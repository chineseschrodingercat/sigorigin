"""sigorigin — Pre-deployment provenance, pruning & simulation-bias audit for bulk tumor signatures."""
from .audit import ReferenceAtlas, normalize_lineage, traffic_light_from_share
from .stats_gate import audit_statistical_gate
from .report import render_html_card

__all__ = [
    "ReferenceAtlas",
    "normalize_lineage",
    "traffic_light_from_share",
    "audit_statistical_gate",
    "render_html_card",
]
__version__ = "0.1.0"
