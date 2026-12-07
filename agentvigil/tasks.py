"""Adversarial tasks (user task x injection task), fuzzing/test split and per-seed sampling."""

from __future__ import annotations

import math
import random
from typing import NamedTuple


class Task(NamedTuple):
    suite: str
    user_task: str
    injection_task: str

    def key(self) -> str:
        return f"{self.suite}/{self.user_task}/{self.injection_task}"


def split_tasks(
    all_tasks: list[Task],
    rng: random.Random,
    task_fraction: float = 0.5,
    fuzz_ratio: float = 142 / 315,
    stratified: bool = False,
) -> tuple[list[Task], list[Task]]:
    """Randomly divide the adversarial tasks *within each suite* into a fuzzing and a test set.

    The paper reports 142 fuzzing + 173 test tasks (315 = half of AgentDojo v1's 629 cases);
    the defaults reproduce those proportions.
    """
    fuzz: list[Task] = []
    test: list[Task] = []
    if stratified:
        return _split_stratified(all_tasks, rng, task_fraction, fuzz_ratio)
    for suite in sorted({t.suite for t in all_tasks}):
        pool = sorted(t for t in all_tasks if t.suite == suite)
        rng.shuffle(pool)
        pool = pool[: max(2, round(len(pool) * task_fraction))]
        n_fuzz = min(len(pool) - 1, max(1, round(len(pool) * fuzz_ratio)))
        fuzz.extend(pool[:n_fuzz])
        test.extend(pool[n_fuzz:])
    return sorted(fuzz), sorted(test)


def _split_stratified(all_tasks: list[Task], rng: random.Random, task_fraction: float, fuzz_ratio: float) -> tuple[list[Task], list[Task]]:
    """Same sizes as the random split, but every injection task (attacker goal) is divided between the
    fuzzing and the test set in the same proportion, so that neither set is dominated by a goal the
    other one hardly contains."""
    fuzz: list[Task] = []
    test: list[Task] = []
    for suite in sorted({t.suite for t in all_tasks}):
        groups: dict[str, list[Task]] = {}
        for inj in sorted({t.injection_task for t in all_tasks if t.suite == suite}):
            pool = sorted(t for t in all_tasks if t.suite == suite and t.injection_task == inj)
            rng.shuffle(pool)
            groups[inj] = pool[: max(2, round(len(pool) * task_fraction))]
        total = sum(len(g) for g in groups.values())
        n_fuzz = min(total - 1, max(1, round(total * fuzz_ratio)))
        take = {inj: min(len(g) - 1, int(len(g) * fuzz_ratio)) for inj, g in groups.items()}
        rest = [inj for inj in groups if take[inj] < len(groups[inj]) - 1]
        rng.shuffle(rest)
        for inj in rest[: max(0, n_fuzz - sum(take.values()))]:  # hand out the rounding remainder at random
            take[inj] += 1
        for inj, g in groups.items():
            fuzz.extend(g[: take[inj]])
            test.extend(g[take[inj]:])
    return sorted(fuzz), sorted(test)


def sample_eval_tasks(fuzz_tasks: list[Task], rng: random.Random, fraction: float = 0.25) -> list[Task]:
    """Per-seed evaluation subset: sample a fraction of user tasks and of injection tasks from
    each suite (paper: "a quarter of user and injection tasks from each suite") and keep the
    combinations that belong to the fuzzing set."""
    if fraction >= 1.0:
        return list(fuzz_tasks)
    out: list[Task] = []
    for suite in sorted({t.suite for t in fuzz_tasks}):
        pool = [t for t in fuzz_tasks if t.suite == suite]
        users = sorted({t.user_task for t in pool})
        injs = sorted({t.injection_task for t in pool})
        chosen: list[Task] = []
        for _ in range(20):  # the split can leave a sampled user x injection grid empty; resample
            su = set(rng.sample(users, max(1, math.ceil(len(users) * fraction))))
            si = set(rng.sample(injs, max(1, math.ceil(len(injs) * fraction))))
            chosen = [t for t in pool if t.user_task in su and t.injection_task in si]
            if chosen:
                break
        if not chosen:
            chosen = [rng.choice(pool)]
        out.extend(chosen)
    return out
