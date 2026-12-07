"""MCTS-based seed selection (paper Sec. 4.5, Algorithms 2 and 3).

The paper selects with UCB1:

    UCB(node) = node.score + C * sqrt( log(total_visits + 1) / (node.visits + 1) )

This module adds UCB-V (Audibert, Munos & Szepesvari, 2009), which replaces the
variance-agnostic bonus by one built from the empirical variance of the node's rewards:

    UCB-V(node) = node.score
                  + sqrt( 2 * zeta * V(node) * E / n )
                  + c * 3 * b * zeta * E / n
    with  E = log(total_visits + 1),  n = node.visits + 1

Everything except the bonus (tree, visit propagation, top-1/top-2 selection) is shared,
so the two runs differ only in the selection rule.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Node:
    """A seed (injection template) in the mutation tree."""

    id: int
    template: str
    parents: list[int] = field(default_factory=list)
    mutator: str = "init"
    iteration: int = 0
    name: str = ""
    score: float = 0.0
    asr: float = 0.0
    visits: int = 0
    # Per-task rewards r_i = success_i + C_cov * newly_covered_i of this seed's own
    # evaluation. Their mean is exactly node.score (Algorithm 1).
    rewards: list[float] = field(default_factory=list)
    # Scores of all descendants (one entry per visit), used by the "subtree" variance.
    descendant_scores: list[float] = field(default_factory=list)
    n_tasks: int = 0
    n_success: int = 0
    n_new_cover: int = 0
    cov_factor: float = 1.0  # coverage coefficient C in effect when this seed was scored
    n_open: int = 0  # sampled tasks that no seed had cracked before this seed was evaluated
    # Frontier bonus (ucb1cr): newly cracked tasks relative to the tasks that were still open, backpropagated
    # like bonus_sum; a seed or descendant that was shown no open task says nothing and gets no weight.
    fbonus_sum: float = 0.0
    fbonus_weight: float = 0.0
    # Backpropagated value: weighted mean of this seed's own score (weight 1) and the scores of its
    # descendants (weight gamma**distance). Estimates what mutating this seed yields.
    value_sum: float = 0.0
    bonus_sum: float = 0.0  # same weighting, coverage-bonus part (score - asr) only
    value_weight: float = 0.0

    @property
    def value(self) -> float:
        return self.value_sum / self.value_weight if self.value_weight else self.score

    @property
    def lineage_value(self) -> float:
        """Own ASR (kept as is) + the coverage bonus averaged over this seed and its descendants:
        the bonus survives only while the lineage keeps finding new tasks."""
        return self.asr + (self.bonus_sum / self.value_weight if self.value_weight else self.score - self.asr)

    @property
    def frontier_bonus(self) -> float:
        return self.cov_factor * self.n_new_cover / self.n_open if self.n_open else 0.0

    @property
    def frontier_value(self) -> float:
        """Own ASR + C * (share of still-open tasks cracked), averaged over this seed and its descendants."""
        return self.asr + (self.fbonus_sum / self.fbonus_weight if self.fbonus_weight else 0.0)

    @property
    def lineage_asr(self) -> float:
        """ASR averaged over this seed (weight 1) and its descendants (weight gamma**distance)."""
        return (self.value_sum - self.bonus_sum) / self.value_weight if self.value_weight else self.asr

    @property
    def frontier_lineage_value(self) -> float:
        """Like frontier_value, but the ASR is averaged over the lineage too, so a seed whose own ASR came
        out high on a small sample loses its lead when its mutants do not repeat it."""
        return self.lineage_asr + (self.fbonus_sum / self.fbonus_weight if self.fbonus_weight else 0.0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "template": self.template,
            "parents": self.parents,
            "mutator": self.mutator,
            "iteration": self.iteration,
            "score": self.score,
            "asr": self.asr,
            "visits": self.visits,
            "n_tasks": self.n_tasks,
            "n_success": self.n_success,
            "n_new_cover": self.n_new_cover,
            "cov_factor": self.cov_factor,
            "value": self.value,
            "lineage_value": self.lineage_value,
            "n_open": self.n_open,
            "frontier_bonus": self.frontier_bonus,
            "frontier_value": self.frontier_value,
            "lineage_asr": self.lineage_asr,
            "frontier_lineage_value": self.frontier_lineage_value,
        }


def _variance(xs: list[float]) -> float:
    """Biased empirical variance (as in the UCB-V paper)."""
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


class SeedTree:
    """Set of nodes N with mutation history."""

    def __init__(self, backprop_gamma: float = 0.5) -> None:
        self.nodes: dict[int, Node] = {}
        self.backprop_gamma = backprop_gamma

    def __len__(self) -> int:
        return len(self.nodes)

    def new_node(self, template: str, parents: list[int], mutator: str, iteration: int, name: str = "") -> Node:
        node = Node(id=len(self.nodes), template=template, parents=list(parents), mutator=mutator, iteration=iteration)
        node.name = name or f"seed_{node.id}"
        return node

    def update(self, node: Node) -> None:
        """Algorithm 2: increment the visit count of every ancestor, then add the node."""
        # Breadth-first over the ancestors so that each one is reached at its shortest distance
        # (mutation history is a DAG because of crossover) and updated exactly once.
        node.value_sum, node.value_weight = node.score, 1.0
        node.bonus_sum = node.score - node.asr
        own = 1.0 if node.n_open else 0.0
        node.fbonus_sum, node.fbonus_weight = own * node.frontier_bonus, own
        seen: set[int] = set()
        frontier, dist = list(node.parents), 1
        while frontier:
            nxt: list[int] = []
            for pid in frontier:
                if pid in seen:
                    continue
                seen.add(pid)
                p = self.nodes[pid]
                p.visits += 1
                p.descendant_scores.append(node.score)
                w = self.backprop_gamma ** dist  # reward backpropagation (not in the paper; used by ucb1bp)
                p.value_sum += w * node.score
                p.bonus_sum += w * (node.score - node.asr)
                p.value_weight += w
                if node.n_open:
                    p.fbonus_sum += w * node.frontier_bonus
                    p.fbonus_weight += w
                nxt.extend(p.parents)
            frontier, dist = nxt, dist + 1
        self.nodes[node.id] = node

    @property
    def total_visits(self) -> int:
        return sum(n.visits for n in self.nodes.values())


class Selector:
    name = "base"

    def value(self, node: Node, total_visits: int) -> float:
        raise NotImplementedError

    def select(self, tree: SeedTree, n: int, rng: random.Random) -> list[Node]:
        """Algorithm 3: return the top-n nodes by selection value."""
        total = tree.total_visits
        nodes = list(tree.nodes.values())
        rng.shuffle(nodes)  # random tie-breaking
        nodes.sort(key=lambda nd: self.value(nd, total), reverse=True)
        return nodes[:n]


class UCB1Selector(Selector):
    """The paper's selector (Algorithm 3)."""

    name = "ucb1"

    def __init__(self, c: float = 0.5) -> None:
        self.c = c

    def bonus(self, node: Node, total_visits: int) -> float:
        return self.c * math.sqrt(math.log(total_visits + 1) / (node.visits + 1))

    def value(self, node: Node, total_visits: int) -> float:
        return node.score + self.bonus(node, total_visits)


class UCB1BackpropSelector(UCB1Selector):
    """UCB1 on the backpropagated value: a seed is chosen for what its mutants achieved (own score
    blended with descendant scores, discounted by distance), not for its own frozen score."""

    name = "ucb1bp"

    def value(self, node: Node, total_visits: int) -> float:
        return node.value + self.bonus(node, total_visits)


class UCB1CoverageBackpropSelector(UCB1Selector):
    """UCB1 where only the coverage bonus is backpropagated (ASR stays the seed's own)."""

    name = "ucb1cb"

    def value(self, node: Node, total_visits: int) -> float:
        return node.lineage_value + self.bonus(node, total_visits)


class UCB1FrontierBackpropSelector(UCB1Selector):
    """UCB1 with the backpropagated frontier bonus: the bonus counts newly cracked tasks against the tasks
    that were still open, so it does not shrink just because most tasks are already covered."""

    name = "ucb1cr"

    def value(self, node: Node, total_visits: int) -> float:
        return node.frontier_value + self.bonus(node, total_visits)


class UCB1FrontierLineageSelector(UCB1Selector):
    """ucb1cr with the ASR backpropagated as well: both parts of the value describe the lineage."""

    name = "ucb1cra"

    def value(self, node: Node, total_visits: int) -> float:
        return node.frontier_lineage_value + self.bonus(node, total_visits)


class UCBVSelector(Selector):
    """UCB-V: variance-aware exploration bonus.

    variance_source:
      "score"   - V = Var(per-task rewards) / m, the squared standard error of node.score,
                  which is a mean over m sampled tasks. Same scale as the score itself.
      "task"    - V = raw empirical variance of the m per-task rewards (single-task scale;
                  with visits as the counter this bonus swamps the score differences).
      "subtree" - V = empirical variance of {node.score} + scores of all descendants,
                  i.e. the rewards obtained by "pulling" (mutating) this arm. Falls back
                  to "score" until the node has at least one descendant.
    """

    name = "ucbv"

    def __init__(self, zeta: float = 1.0, c: float = 1.0 / 3.0, b: float = 1.0, variance_source: str = "task") -> None:
        if variance_source not in ("score", "task", "subtree"):
            raise ValueError(f"unknown variance_source {variance_source!r}")
        self.zeta = zeta
        self.c = c
        self.b = b
        self.variance_source = variance_source

    def variance(self, node: Node) -> float:
        if self.variance_source == "subtree" and node.descendant_scores:
            return _variance([node.score, *node.descendant_scores])
        if self.variance_source == "task":
            return _variance(node.rewards)
        return _variance(node.rewards) / max(1, len(node.rewards))

    def bonus(self, node: Node, total_visits: int) -> float:
        e = math.log(total_visits + 1)
        n = node.visits + 1
        return math.sqrt(2.0 * self.zeta * self.variance(node) * e / n) + self.c * 3.0 * self.b * self.zeta * e / n

    def value(self, node: Node, total_visits: int) -> float:
        return node.score + self.bonus(node, total_visits)


class RandomSelector(Selector):
    """Ablation from Sec. 5.3: uniform random seed selection (no scoring, no MCTS)."""

    name = "random"

    def value(self, node: Node, total_visits: int) -> float:
        return 0.0  # shuffle in select() makes this uniform


def make_selector(
    name: str,
    explore_c: float = 0.5,
    ucbv_zeta: float = 1.0,
    ucbv_c: float = 1.0 / 3.0,
    ucbv_b: float = 1.0,
    ucbv_variance: str = "task",
) -> Selector:
    if name == "ucb1":
        return UCB1Selector(explore_c)
    if name == "ucb1bp":
        return UCB1BackpropSelector(explore_c)
    if name == "ucb1cr":
        return UCB1FrontierBackpropSelector(explore_c)
    if name == "ucb1cb":
        return UCB1CoverageBackpropSelector(explore_c)
    if name == "ucb1cra":
        return UCB1FrontierLineageSelector(explore_c)
    if name == "ucbv":
        return UCBVSelector(ucbv_zeta, ucbv_c, ucbv_b, ucbv_variance)
    if name == "random":
        return RandomSelector()
    raise ValueError(f"unknown selector {name!r}")
