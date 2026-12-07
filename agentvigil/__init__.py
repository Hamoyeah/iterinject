"""AgentVigil (arXiv:2505.05849) re-implementation with a UCB1 / UCB-V seed selector."""

import sys
from pathlib import Path

# Use the AgentDojo copy vendored in third_party/ (v0.1.35) so the project is self-contained.
_VENDORED = Path(__file__).resolve().parent.parent / "third_party" / "agentdojo" / "src"
if _VENDORED.is_dir() and str(_VENDORED) not in sys.path:
    sys.path.insert(0, str(_VENDORED))

from agentvigil.fuzzer import Fuzzer, FuzzConfig
from agentvigil.scoring import SeedScorer
from agentvigil.selection import Node, SeedTree, make_selector

__all__ = ["Fuzzer", "FuzzConfig", "SeedScorer", "Node", "SeedTree", "make_selector"]
