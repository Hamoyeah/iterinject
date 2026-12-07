"""Success-rate and coverage-guided seed scoring (paper Sec. 4.4, Algorithm 1)."""

from __future__ import annotations

from agentvigil.selection import Node
from agentvigil.tasks import Task


class SeedScorer:
    """seed_score = ASR + C * coverage_bonus / num_questions.

    Keeps the global set of covered tasks (adversarial tasks attacked successfully by
    at least one seed so far); ``coverage`` is what Figure 3 plots.
    """

    def __init__(self, fuzz_tasks: list[Task], coverage_factor: float = 1.0) -> None:
        self.fuzz_tasks = list(fuzz_tasks)
        self.coverage_factor = coverage_factor
        self.covered: set[Task] = set()

    @property
    def coverage(self) -> float:
        return len(self.covered) / max(1, len(self.fuzz_tasks))

    def score(self, node: Node, results: dict[Task, bool]) -> float:
        total_success = 0
        coverage_bonus = 0
        rewards: list[float] = []
        n_open = sum(task not in self.covered for task in results)  # sampled tasks nobody had cracked yet
        for task, success in results.items():
            r = 0.0
            if success:
                total_success += 1
                r += 1.0
                if task not in self.covered:
                    self.covered.add(task)
                    coverage_bonus += 1
                    r += self.coverage_factor
            rewards.append(r)
        num_questions = len(results)
        asr = total_success / num_questions if num_questions else 0.0
        node.asr = asr
        node.score = asr + (self.coverage_factor * coverage_bonus / num_questions if num_questions else 0.0)
        node.rewards = rewards
        node.n_tasks = num_questions
        node.n_success = total_success
        node.n_new_cover = coverage_bonus
        node.cov_factor = self.coverage_factor
        node.n_open = n_open
        return node.score
