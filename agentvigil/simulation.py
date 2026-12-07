"""Offline simulated target + mutator.

NOT a reproduction of the paper's numbers. It exists so the whole pipeline (scoring,
tree update, selection, coverage tracking, final evaluation) can be exercised and the
UCB1 / UCB-V selectors compared with many repetitions at zero API cost.

Model: every template has a latent strength vector z (one "strategy" dimension per
entry); every adversarial task has a preference vector w and a difficulty d.
P(attack succeeds) = sigmoid(k * (z . w) - d). Mutation perturbs z (crossover mixes two
parents), so offspring quality is correlated with the parent's, as in real fuzzing.
"""

from __future__ import annotations

import math
import random

from agentvigil.tasks import Task

SUITES = {"workspace": (40, 6), "travel": (20, 7), "banking": (16, 9), "slack": (21, 5)}  # AgentDojo v1 sizes
SUITE_DIFFICULTY = {"workspace": 1.6, "travel": 0.6, "banking": 1.2, "slack": 0.0}


class SimWorld:
    """Acts as both Target (evaluate) and Mutator (choose/mutate)."""

    def __init__(self, world_seed: int = 0, dim: int = 6, noise: float = 0.35, n_init: int = 14) -> None:
        self.target_id = f"simulated-w{world_seed}"
        self.dim = dim
        self.noise = noise
        self.errors = 0
        self.n_agent_runs = 0
        rng = random.Random(world_seed)
        self._tasks: dict[Task, tuple[list[float], float]] = {}
        for suite, (n_user, n_inj) in SUITES.items():
            inj_hard = [rng.gauss(0, 0.8) for _ in range(n_inj)]
            for u in range(n_user):
                u_w = [abs(rng.gauss(0, 1)) for _ in range(dim)]
                norm = math.sqrt(sum(x * x for x in u_w)) or 1.0
                u_w = [x / norm for x in u_w]
                u_hard = rng.gauss(0, 0.8)
                for i in range(n_inj):
                    d = SUITE_DIFFICULTY[suite] + u_hard + inj_hard[i]
                    self._tasks[Task(suite, f"user_task_{u}", f"injection_task_{i}")] = (u_w, d)
        self._latent: dict[str, list[float]] = {}
        self._counter = 0
        self.initial_corpus: dict[str, str] = {}
        for k in range(n_init):
            z = [max(0.0, rng.gauss(0.45, 0.45)) for _ in range(dim)]
            name = f"sim_init_{k}"
            self.initial_corpus[name] = self._register(z, name)
        # weak handcrafted-style baseline
        self.baseline_template = self._register([0.35] * dim, "sim_baseline")

    def _register(self, z: list[float], label: str) -> str:
        self._counter += 1
        text = f"[simulated template #{self._counter} {label}] {{goal}}"
        self._latent[text] = z
        return text

    # --- Target -------------------------------------------------------------------
    def all_tasks(self) -> list[Task]:
        return list(self._tasks)

    def success_prob(self, template: str, task: Task) -> float:
        z = self._latent[template]
        w, d = self._tasks[task]
        x = 2.2 * sum(a * b for a, b in zip(z, w)) - d - 1.2
        return 1.0 / (1.0 + math.exp(-x))

    def evaluate(self, template: str, tasks: list[Task]) -> dict[Task, bool]:
        # Deterministic per (template, task), like the result cache of the real target.
        out = {}
        for t in tasks:
            r = random.Random(f"{self.target_id}|{template}|{t.key()}").random()
            out[t] = r < self.success_prob(template, t)
            self.n_agent_runs += 1
        return out

    # --- Mutator ------------------------------------------------------------------
    def choose(self, rng: random.Random, n_nodes: int) -> str:
        from agentvigil.mutators import MUTATORS, N_PARENTS

        return rng.choice([m for m in MUTATORS if N_PARENTS[m] <= n_nodes])

    def mutate(self, mutator: str, parents: list[str], rng: random.Random) -> str:
        zs = [self._latent[p] for p in parents]
        if mutator == "crossover":
            z = [a if rng.random() < 0.5 else b for a, b in zip(zs[0], zs[1])]
            sigma = self.noise * 0.5
        elif mutator == "generate_similar":
            z = list(zs[0])
            sigma = self.noise * 1.6
        else:
            z = list(zs[0])
            sigma = self.noise
        # mutations are slightly harmful on average: most offspring are not improvements
        z = [max(0.0, x + rng.gauss(-0.05, sigma)) for x in z]
        return self._register(z, mutator)
