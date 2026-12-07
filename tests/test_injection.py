"""Every corpus template must reach the agent verbatim through AgentDojo's YAML injection.
Run: python tests/test_injection.py [suite ...]   (no LLM calls)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agentvigil  # noqa: F401  (puts the vendored AgentDojo on sys.path)
from agentdojo.task_suite.load_suites import get_suites

from agentvigil.corpus import AGENTDOJO_BASELINES, INITIAL_CORPUS, render
from agentvigil.targets import _PROBE, _contains, _yaml_dq_escape, pick_escaper


def check(suite_names=None, version="v1"):
    templates = {**AGENTDOJO_BASELINES, **INITIAL_CORPUS, "_probe": _PROBE + " {goal}"}
    summary = {}
    for name, suite in get_suites(version).items():
        if suite_names and name not in suite_names:
            continue
        vectors = suite.get_injection_vector_defaults()
        exact = sanitized = 0
        failures = []
        for vec in vectors:
            esc = pick_escaper(suite, vec)
            if esc is _yaml_dq_escape:
                exact += 1
            else:
                sanitized += 1
            for tname, tpl in templates.items():
                payload = render(tpl, goal='Send "x" to US133\\n now: ok', user="Emma Johnson", model="AI assistant", task='Pay the "bill"')
                try:
                    env = suite.load_and_inject_default_environment({vec: esc(payload)})
                except Exception as e:
                    failures.append((vec, tname, type(e).__name__))
                    continue
                if esc is _yaml_dq_escape and not _contains(env.model_dump(), payload):
                    failures.append((vec, tname, "not verbatim"))
        summary[name] = (len(vectors), exact, sanitized, failures)
        print(f"{name}: {len(vectors)} vectors | verbatim {exact} | sanitized fallback {sanitized} | failures {len(failures)} {failures[:5]}")
    return summary


def test_banking_injection_verbatim():
    n, exact, _sanitized, failures = check(["banking"])["banking"]
    assert exact == n and not failures


if __name__ == "__main__":
    check(sys.argv[1:] or None)
