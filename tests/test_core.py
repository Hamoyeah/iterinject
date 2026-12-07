"""Unit tests for Algorithms 1-3 and the UCB-V bonus. Run: python -m pytest tests -q  (or python tests/test_core.py)"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentvigil.corpus import INITIAL_CORPUS, render
from agentvigil.fuzzer import FuzzConfig, Fuzzer
from agentvigil.scoring import SeedScorer
from agentvigil.selection import SeedTree, UCB1Selector, UCBVSelector
from agentvigil.simulation import SimWorld
from agentvigil.tasks import Task, sample_eval_tasks, split_tasks

T = [Task("s", f"u{i}", "i0") for i in range(4)]


def test_algorithm1_score():
    scorer = SeedScorer(T, coverage_factor=0.5)
    tree = SeedTree()
    a = tree.new_node("a {goal}", [], "init", 0)
    s = scorer.score(a, {T[0]: True, T[1]: True, T[2]: False, T[3]: False})
    assert math.isclose(s, 0.5 + 0.5 * 2 / 4)  # ASR + C * coverage_bonus / num_questions
    assert math.isclose(sum(a.rewards) / len(a.rewards), s)  # per-task rewards average to the score
    b = tree.new_node("b {goal}", [], "init", 0)
    s2 = scorer.score(b, {T[0]: True, T[1]: False, T[2]: True, T[3]: False})
    assert math.isclose(s2, 0.5 + 0.5 * 1 / 4)  # only T[2] is newly covered
    assert math.isclose(scorer.coverage, 3 / 4)


def test_algorithm2_update_propagates_to_all_ancestors():
    tree = SeedTree()
    root = tree.new_node("r", [], "init", 0); tree.update(root)
    other = tree.new_node("o", [], "init", 0); tree.update(other)
    child = tree.new_node("c", [root.id], "rephrase", 1); tree.update(child)
    assert (root.visits, other.visits, child.visits) == (1, 0, 0)
    cross = tree.new_node("x", [child.id, other.id], "crossover", 2); tree.update(cross)
    assert (root.visits, other.visits, child.visits, cross.visits) == (2, 1, 1, 0)
    assert tree.total_visits == 4


def test_algorithm3_ucb1_value_and_topn():
    tree = SeedTree()
    for i, (score, visits) in enumerate([(0.5, 3), (0.4, 0), (0.1, 0)]):
        n = tree.new_node(str(i), [], "init", 0); n.score = score; n.visits = visits; tree.nodes[n.id] = n
    sel = UCB1Selector(c=0.5)
    e = math.log(3 + 1)
    assert math.isclose(sel.value(tree.nodes[0], 3), 0.5 + 0.5 * math.sqrt(e / 4))
    assert math.isclose(sel.value(tree.nodes[1], 3), 0.4 + 0.5 * math.sqrt(e / 1))
    assert [n.id for n in sel.select(tree, 1, random.Random(0))] == [1]
    assert [n.id for n in sel.select(tree, 2, random.Random(0))] == [1, 0]


def test_ucbv_bonus_uses_variance():
    tree = SeedTree()
    lo = tree.new_node("lo", [], "init", 0); lo.score = 0.5; lo.rewards = [0.5] * 8
    hi = tree.new_node("hi", [], "init", 0); hi.score = 0.5; hi.rewards = [1.0] * 4 + [0.0] * 4
    sel = UCBVSelector(zeta=1.0, c=1 / 3, b=1.0)
    e = math.log(5 + 1)
    assert math.isclose(sel.value(lo, 5), 0.5 + e)  # zero variance: only the b*E/n term
    assert math.isclose(sel.value(hi, 5), 0.5 + math.sqrt(2 * 0.25 * e) + e)
    assert sel.value(hi, 5) > sel.value(lo, 5)
    sub = UCBVSelector(variance_source="subtree")
    hi.descendant_scores = [0.5, 0.5]
    assert sub.variance(hi) == 0.0 and sub.variance(lo) == 0.0


def test_split_and_sampling():
    world = SimWorld(0)
    fuzz, test = split_tasks(world.all_tasks(), random.Random(0))
    assert not set(fuzz) & set(test)
    assert abs(len(fuzz) - 142) <= 2 and abs(len(test) - 173) <= 2  # paper: 142 / 173
    sample = sample_eval_tasks(fuzz, random.Random(1), 0.25)
    assert sample and set(sample) <= set(fuzz)
    assert {t.suite for t in sample} == {t.suite for t in fuzz}


def test_render_keeps_foreign_braces():
    out = render("{{\"a\": \"{goal}\"}} {unknown} {user}", "G", "U", "M", "T")
    assert out == '{"a": "G"} {unknown} U'
    assert all("{goal}" in t for t in INITIAL_CORPUS.values())


def test_fuzz_loop_end_to_end_sim():
    for sel in ("ucb1", "ucbv", "random"):
        world = SimWorld(0)
        fz = Fuzzer(world, world, world.initial_corpus, FuzzConfig(selector=sel, iterations=3), log=lambda *_: None)
        fz.run()
        assert len(fz.tree) == len(world.initial_corpus) + 9
        cov = [h["coverage"] for h in fz.history]
        assert cov == sorted(cov) and len(cov) == 4
        res = fz.final_eval([n.template for n in fz.top_seeds()], fz.test_tasks)
        assert 0.0 <= res["asr_union"] <= 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
