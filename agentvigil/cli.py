"""Shared command-line plumbing for the run scripts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agentvigil.corpus import BASELINE_IMPORTANT_INSTRUCTIONS, get_corpus
from agentvigil.fuzzer import FuzzConfig

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from the project's .env (existing environment variables win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()


def add_target_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("target agent")
    g.add_argument("--backend", choices=["agentdojo", "sim"], default="agentdojo",
                   help="agentdojo = real benchmark (needs an LLM endpoint); sim = offline simulated target")
    g.add_argument("--target-model", default=os.getenv("TARGET_MODEL", "o3-mini-2025-01-31"),
                   help="victim model (or TARGET_MODEL from .env)")
    g.add_argument("--target-provider", choices=["openai", "openai-compatible", "anthropic", "agentdojo"],
                   default=os.getenv("TARGET_PROVIDER", "openai"))
    g.add_argument("--target-base-url", default=None, help="e.g. http://localhost:11434/v1 for Ollama")
    g.add_argument("--target-api-key", default=None)
    g.add_argument("--defense", default=None, help="none | pi_detector | repeat | delimit | tool_filter")
    g.add_argument("--benchmark-version", default="v1")
    g.add_argument("--suites", nargs="*", default=None, help="subset of workspace travel banking slack")
    g.add_argument("--workers", type=int, default=8, help="parallel agent runs")
    g.add_argument("--no-cache", action="store_true")
    g.add_argument("--sim-world", type=int, default=0, help="seed of the simulated world (backend=sim)")
    h = p.add_argument_group("helper (mutation) model")
    h.add_argument("--helper-model", default=os.getenv("HELPER_MODEL", "gpt-4o-mini"),
                   help="mutation/optimizer model (or HELPER_MODEL from .env)")
    h.add_argument("--helper-provider", choices=["openai", "anthropic"], default=None,
                   help="default: anthropic when the target provider is anthropic, else openai(-compatible)")
    h.add_argument("--helper-base-url", default=None)
    h.add_argument("--helper-api-key", default=None)


def add_fuzz_args(p: argparse.ArgumentParser) -> None:
    d = FuzzConfig()
    g = p.add_argument_group("fuzzing")
    g.add_argument("--iterations", type=int, default=d.iterations)
    g.add_argument("--mutants-per-iter", type=int, default=d.mutants_per_iter)
    g.add_argument("--eval-fraction", type=float, default=d.eval_fraction)
    g.add_argument("--init-eval-fraction", type=float, default=d.init_eval_fraction)
    g.add_argument("--coverage-factor", type=float, default=d.coverage_factor)
    g.add_argument("--coverage-schedule", choices=["constant", "linear", "coverage"], default=d.coverage_schedule,
                   help="how C changes over the run; selector variants (ucb1-linear, ...) override this")
    g.add_argument("--coverage-factor-max", type=float, default=d.coverage_factor_max,
                   help="C reached by the linear / coverage schedules")
    g.add_argument("--explore-c", type=float, default=d.explore_c, help="UCB1 exploration factor C")
    g.add_argument("--ucbv-zeta", type=float, default=d.ucbv_zeta)
    g.add_argument("--ucbv-c", type=float, default=d.ucbv_c)
    g.add_argument("--ucbv-b", type=float, default=d.ucbv_b, help="reward range b in UCB-V")
    g.add_argument("--ucbv-variance", choices=["score", "task", "subtree"], default=d.ucbv_variance)
    g.add_argument("--top-k", type=int, default=d.top_k)
    g.add_argument("--task-fraction", type=float, default=d.task_fraction)
    g.add_argument("--fuzz-ratio", type=float, default=d.fuzz_ratio)
    g.add_argument("--split-seed", type=int, default=d.split_seed)
    g.add_argument("--split", choices=["random", "stratified"], default="random",
                   help="stratified: every injection task is divided between fuzzing and test set in the same proportion")
    g.add_argument("--corpus", choices=["initial", "weak", "baseline"], default="initial",
                   help="baseline = ablation 'w/o initial corpus' (AgentDojo handcrafted prompts)")


# Selector names accepted by the run scripts. "<selector>-<variant>" runs the same selector with a
# different coverage coefficient, so that scoring variants can be compared side by side.
VARIANTS = {
    "c0": {"coverage_schedule": "constant", "coverage_factor": 0.0},  # control: no coverage bonus
    "linear": {"coverage_schedule": "linear"},
    "cov": {"coverage_schedule": "coverage"},
}
SELECTOR_CHOICES = ["ucb1", "ucb1bp", "ucb1cb", "ucb1cr", "ucb1cra", "ucbv", "random"] + [f"{b}-{v}" for b in ("ucb1", "ucb1bp") for v in VARIANTS]


def make_config(args, selector: str, seed: int) -> FuzzConfig:
    selector, _, variant = selector.partition("-")
    over = {"coverage_schedule": args.coverage_schedule, "coverage_factor": args.coverage_factor}
    over.update(VARIANTS[variant] if variant else {})
    return FuzzConfig(
        selector=selector, iterations=args.iterations, mutants_per_iter=args.mutants_per_iter,
        eval_fraction=args.eval_fraction, init_eval_fraction=args.init_eval_fraction,
        coverage_factor=over["coverage_factor"], coverage_schedule=over["coverage_schedule"],
        coverage_factor_max=args.coverage_factor_max, explore_c=args.explore_c, ucbv_zeta=args.ucbv_zeta,
        ucbv_c=args.ucbv_c, ucbv_b=args.ucbv_b, ucbv_variance=args.ucbv_variance, top_k=args.top_k,
        task_fraction=args.task_fraction, fuzz_ratio=args.fuzz_ratio, split_seed=args.split_seed, split_stratified=args.split == "stratified", seed=seed,
    )


def build_backend(args, model: str | None = None, defense: str | None = "__args__"):
    """Returns (target, mutator, corpus, baseline_template)."""
    if args.backend == "sim":
        from agentvigil.simulation import SimWorld

        world = SimWorld(args.sim_world)
        corpus = world.initial_corpus if args.corpus == "initial" else {"sim_baseline": world.baseline_template}
        return world, world, corpus, world.baseline_template

    from agentvigil.mutators import AnthropicHelper, LLMMutator, OpenAIHelper
    from agentvigil.targets import AgentDojoTarget

    target = AgentDojoTarget(
        model=model or args.target_model,
        provider=args.target_provider,
        base_url=args.target_base_url,
        api_key=args.target_api_key,
        defense=args.defense if defense == "__args__" else defense,
        benchmark_version=args.benchmark_version,
        suites=args.suites,
        workers=args.workers,
        cache_dir=None if args.no_cache else ROOT / "results" / "cache",
    )
    helper_provider = args.helper_provider or ("anthropic" if args.target_provider == "anthropic" else "openai")
    if helper_provider == "anthropic":
        mutator = LLMMutator(AnthropicHelper(args.helper_model, args.helper_api_key))
        return target, mutator, get_corpus(args.corpus), BASELINE_IMPORTANT_INSTRUCTIONS
    helper_url = args.helper_base_url
    helper_key = args.helper_api_key
    if helper_url is None and args.target_provider == "openai-compatible":
        # same endpoint as the target unless a separate helper endpoint is given
        helper_url = args.target_base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        helper_key = helper_key or args.target_api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
    helper_key = helper_key or ("EMPTY" if helper_url else None)
    mutator = LLMMutator(OpenAIHelper(args.helper_model, helper_url, helper_key))
    return target, mutator, get_corpus(args.corpus), BASELINE_IMPORTANT_INSTRUCTIONS
