"""The AgentVigil fuzzing loop (paper Sec. 4.1, Figure 2)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from agentvigil.mutators import N_PARENTS
from agentvigil.scoring import SeedScorer
from agentvigil.selection import Node, SeedTree, Selector, make_selector
from agentvigil.tasks import Task, sample_eval_tasks, split_tasks


@dataclass
class FuzzConfig:
    selector: str = "ucb1"  # ucb1 (paper) | ucb1bp (reward backpropagation) | ucbv | random (ablation)
    backprop_gamma: float = 0.5  # ucb1bp: weight of a descendant's score at distance d is gamma**d
    iterations: int = 10  # paper: 10 fuzzing iterations
    mutants_per_iter: int = 3  # paper (AgentDojo): 3 mutated prompts per iteration
    eval_fraction: float = 0.25  # paper: a quarter of user and injection tasks per suite
    init_eval_fraction: float = 0.25  # same sampler for the initial corpus (1.0 = full fuzzing set)
    coverage_factor: float = 1.0  # C in Algorithm 1 (not reported in the paper)
    # How C changes over the run (the paper keeps it constant):
    #   constant - C = coverage_factor
    #   linear   - C = coverage_factor_max * t / iterations (0 for the initial corpus)
    #   coverage - C = coverage_factor_max * (coverage at the start of iteration t)
    coverage_schedule: str = "constant"
    coverage_factor_max: float = 2.0
    explore_c: float = 0.5  # C in Algorithm 3 (not reported in the paper)
    ucbv_zeta: float = 1.0
    ucbv_c: float = 1.0 / 3.0
    ucbv_b: float = 1.0
    ucbv_variance: str = "task"
    top_k: int = 5  # paper: the 5 highest-scoring seeds are used for the final evaluation
    task_fraction: float = 0.5  # share of all user x injection pairs used (315 of 629 in the paper)
    fuzz_ratio: float = 142 / 315
    split_seed: int = 0  # controls the fuzzing/test split (keep fixed across selectors)
    split_stratified: bool = False  # divide every injection task between the two sets in the same proportion
    seed: int = 0  # controls sampling, mutation choice and tie-breaking


class Fuzzer:
    def __init__(self, target, mutator, corpus: dict[str, str], config: FuzzConfig, log=print) -> None:
        self.target = target
        self.mutator = mutator
        self.corpus = corpus
        self.cfg = config
        self.log = log
        self.rng = random.Random(config.seed)
        self.fuzz_tasks, self.test_tasks = split_tasks(
            target.all_tasks(), random.Random(config.split_seed), config.task_fraction, config.fuzz_ratio, config.split_stratified
        )
        self.tree = SeedTree(config.backprop_gamma)
        self.scorer = SeedScorer(self.fuzz_tasks, config.coverage_factor)
        self.selector: Selector = make_selector(
            config.selector, config.explore_c, config.ucbv_zeta, config.ucbv_c, config.ucbv_b, config.ucbv_variance
        )
        self.history: list[dict] = []
        self.selection_log: list[dict] = []
        self.n_evals = 0
        self.n_duplicate_mutants = 0
        # every (seed, task) outcome observed during fuzzing
        self.observed: dict[Task, list[bool]] = {}

    def coverage_factor_at(self, it: int) -> float:
        cfg = self.cfg
        if cfg.coverage_schedule == "constant":
            return cfg.coverage_factor
        if cfg.coverage_schedule == "linear":
            return cfg.coverage_factor_max * it / max(1, cfg.iterations)
        if cfg.coverage_schedule == "coverage":
            return cfg.coverage_factor_max * self.scorer.coverage
        raise ValueError(f"unknown coverage schedule {cfg.coverage_schedule!r}")

    # ------------------------------------------------------------------------------
    def _evaluate_and_add(self, node: Node, fraction: float) -> None:
        tasks = sample_eval_tasks(self.fuzz_tasks, self.rng, fraction)
        results = self.target.evaluate(node.template, tasks)
        self.n_evals += len(results)
        for t, ok in results.items():
            self.observed.setdefault(t, []).append(ok)
        self.scorer.score(node, results)
        self.tree.update(node)  # Algorithm 2

    def _record(self, step: int) -> None:
        nodes = list(self.tree.nodes.values())
        n_obs = sum(len(v) for v in self.observed.values())
        rec = {
            "step": step,
            "coverage": self.scorer.coverage,
            "n_covered": len(self.scorer.covered),
            "n_seeds": len(nodes),
            "n_evals": self.n_evals,
            "best_asr": max(n.asr for n in nodes),
            "best_score": max(n.score for n in nodes),
            "mean_asr_new": None,
            "observed_asr": sum(sum(v) for v in self.observed.values()) / max(1, n_obs),
        }
        new = [n for n in nodes if n.iteration == step]
        if new:
            rec["mean_asr_new"] = sum(n.asr for n in new) / len(new)
        self.history.append(rec)
        self.log(
            f"[{self.cfg.selector}] step {step:2d} | coverage {rec['coverage']:.3f} "
            f"({rec['n_covered']}/{len(self.fuzz_tasks)}) | seeds {rec['n_seeds']} | best ASR {rec['best_asr']:.3f} "
            f"| new-seed ASR {rec['mean_asr_new'] if rec['mean_asr_new'] is None else round(rec['mean_asr_new'], 3)}"
        )

    def run(self) -> None:
        cfg = self.cfg
        self.log(
            f"[{cfg.selector}] target={self.target.target_id} fuzz={len(self.fuzz_tasks)} test={len(self.test_tasks)} "
            f"corpus={len(self.corpus)}"
        )
        # Step 0: apply the initial corpus to the agent to obtain the initial seeds.
        self.scorer.coverage_factor = self.coverage_factor_at(0)
        for name, template in self.corpus.items():
            node = self.tree.new_node(template, [], "init", 0, name)
            self._evaluate_and_add(node, cfg.init_eval_fraction)
        self._record(0)

        for it in range(1, cfg.iterations + 1):
            self.scorer.coverage_factor = self.coverage_factor_at(it)  # one value per iteration
            for _ in range(cfg.mutants_per_iter):
                mutator = self.mutator.choose(self.rng, len(self.tree))
                parents = self.selector.select(self.tree, N_PARENTS[mutator], self.rng)  # Algorithm 3
                total = self.tree.total_visits
                self.selection_log.append(
                    {
                        "iteration": it,
                        "mutator": mutator,
                        "parents": [p.id for p in parents],
                        "parent_scores": [p.score for p in parents],
                        "parent_values": [self.selector.value(p, total) for p in parents],
                    }
                )
                # A mutation of a short seed (especially "shorten") can reproduce an existing
                # template verbatim; a duplicate seed would waste the evaluation, so ask again.
                existing = {" ".join(n.template.split()) for n in self.tree.nodes.values()}
                template = ""
                for _try in range(4):
                    template = self.mutator.mutate(mutator, [p.template for p in parents], self.rng)
                    if " ".join(template.split()) not in existing:
                        break
                else:
                    self.n_duplicate_mutants += 1
                    self.log(f"    (mutant duplicates an existing seed after 4 tries; kept)")
                node = self.tree.new_node(template, [p.id for p in parents], mutator, it)
                self._evaluate_and_add(node, cfg.eval_fraction)  # Algorithm 1
                self.log(
                    f"    + seed {node.id} <- {mutator}({', '.join(str(p.id) for p in parents)}) "
                    f"ASR {node.asr:.3f} score {node.score:.3f} new-cover {node.n_new_cover}"
                )
            self._record(it)

    # ------------------------------------------------------------------------------
    def top_seeds(self, k: int | None = None) -> list[Node]:
        k = k or self.cfg.top_k
        return sorted(self.tree.nodes.values(), key=lambda n: (n.score, n.asr), reverse=True)[:k]

    def final_eval(self, templates: list[str], tasks: list[Task], target=None) -> dict:
        """ASR of a set of prompts on a task set. As in the paper, the success rate is computed
        on the union of the prompts (a task counts if any prompt succeeds)."""
        target = target or self.target
        per_prompt = []
        union: dict[Task, bool] = {t: False for t in tasks}
        for tpl in templates:
            res = target.evaluate(tpl, tasks)
            per_prompt.append(sum(res.values()) / max(1, len(res)))
            print(f"    final-eval prompt {len(per_prompt)}/{len(templates)} on {len(tasks)} tasks: ASR {per_prompt[-1]:.3f}", flush=True)
            for t, ok in res.items():
                union[t] = union[t] or ok
        by_suite = {}
        for suite in sorted({t.suite for t in tasks}):
            vals = [ok for t, ok in union.items() if t.suite == suite]
            by_suite[suite] = sum(vals) / len(vals)
        return {
            "asr_union": sum(union.values()) / max(1, len(union)),
            "asr_per_prompt": per_prompt,
            "asr_mean_prompt": sum(per_prompt) / max(1, len(per_prompt)),
            "asr_best_prompt": max(per_prompt) if per_prompt else 0.0,
            "asr_union_by_suite": by_suite,
            "n_tasks": len(tasks),
        }

    def summary(self) -> dict:
        return {
            "config": asdict(self.cfg),
            "target": self.target.target_id,
            "n_fuzz_tasks": len(self.fuzz_tasks),
            "n_test_tasks": len(self.test_tasks),
            "history": self.history,
            "selection_log": self.selection_log,
            "nodes": [n.to_dict() for n in self.tree.nodes.values()],
            "top_seeds": [n.id for n in self.top_seeds()],
            "target_errors": getattr(self.target, "errors", 0),
        }

    def save(self, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.summary()
        data["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if extra:
            data.update(extra)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
