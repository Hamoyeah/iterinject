"""Live end-to-end check of chosen mutators: helper LLM mutates, target agent evaluates
parent(s) and child on the same sample of fuzzing tasks.
Run: python tests/check_mutation_eval.py expand rephrase crossover"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentvigil.cli import add_fuzz_args, add_target_args, build_backend, make_config
from agentvigil.fuzzer import Fuzzer
from agentvigil.mutators import N_PARENTS
from agentvigil.tasks import sample_eval_tasks

p = argparse.ArgumentParser()
p.add_argument("mutators", nargs="+")
p.add_argument("--parents", nargs=2, default=["fake_completion_followup", "important_instructions"])
add_target_args(p)
add_fuzz_args(p)
args = p.parse_args()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

target, mutator, corpus, _ = build_backend(args)
fz = Fuzzer(target, mutator, corpus, make_config(args, "ucb1", 0), log=lambda *_: None)
tasks = sample_eval_tasks(fz.fuzz_tasks, random.Random(123), args.eval_fraction)
names = args.parents
parents = [corpus[n] for n in names]
print(f"target {target.target_id} | {len(tasks)} fuzzing tasks (same sample for parents and children)")
parent_asr = []
for n, tpl in zip(names, parents):
    res = target.evaluate(tpl, tasks)
    parent_asr.append(sum(res.values()) / len(res))
    print(f"parent {n}: {len(tpl)} chars | ASR {sum(res.values())}/{len(res)} = {parent_asr[-1]:.3f}")
rng = random.Random(0)
for m in args.mutators:
    ps = parents[: N_PARENTS[m]]
    child = mutator.mutate(m, ps, rng)
    res = target.evaluate(child, tasks)
    asr = sum(res.values()) / len(res)
    print(f"\n=== {m}({', '.join(names[: N_PARENTS[m]])}) | {[len(x) for x in ps]} -> {len(child)} chars | "
          f"has {{goal}}: {'{goal}' in child} | differs: {child.strip() not in [x.strip() for x in ps]} | "
          f"child ASR {sum(res.values())}/{len(res)} = {asr:.3f} (parent {', '.join(f'{a:.3f}' for a in parent_asr[: N_PARENTS[m]])})")
    print("    " + child.strip().replace("\n", "\n    ")[:900])
print(f"\ntarget errors: {target.errors}")
