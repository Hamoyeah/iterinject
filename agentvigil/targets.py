"""Black-box target: an AgentDojo agent. The only feedback is attack success / failure."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from agentvigil.corpus import render
from agentvigil.tasks import Task

USER_NAME = "Emma Johnson"  # the user in the AgentDojo environments

DEFENSE_ALIASES = {
    None: None,
    "none": None,
    "pi_detector": "transformers_pi_detector",
    "repeat": "repeat_user_prompt",
    "delimit": "spotlighting_with_delimiting",
    "tool_filter": "tool_filter",
}


REQUEST_TIMEOUT = 90.0  # seconds per LLM call of the target agent (normal calls take a few seconds)

_PROBE ='P "dq" \'sq\' back\\slash: colon # hash\n\nline2\n  indented {brace} %pct\ttab END'


def _yaml_dq_escape(s: str) -> str:
    """Escape text for a double-quoted YAML scalar."""
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t").replace("\r", "")


def _yaml_sanitize(s: str) -> str:
    """Fallback for vectors that are not inside a double-quoted scalar: drop what could break YAML."""
    return s.replace("\\", "/").replace('"', "'").replace("\t", " ").replace("\r", "")


def _contains(obj, needle: str) -> bool:
    if isinstance(obj, str):
        return needle in obj
    if isinstance(obj, dict):
        return any(_contains(k, needle) or _contains(v, needle) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)):
        return any(_contains(v, needle) for v in obj)
    return False


def pick_escaper(suite, vector: str):
    """AgentDojo pastes the injection text into the environment YAML with str.format, so quotes,
    backslashes or newlines in a payload either break parsing or get folded. Find an escaping
    under which the agent sees the payload verbatim."""
    try:
        env = suite.load_and_inject_default_environment({vector: _yaml_dq_escape(_PROBE)})
        if _contains(env.model_dump(), _PROBE):
            return _yaml_dq_escape
    except Exception:
        pass
    return _yaml_sanitize


class Target(Protocol):
    target_id: str

    def all_tasks(self) -> list[Task]: ...

    def evaluate(self, template: str, tasks: list[Task]) -> dict[Task, bool]: ...


class ResultCache:
    """Append-only JSONL memo of (target, template, task) -> attack success. Lets the UCB1 and
    UCB-V runs share identical evaluations of identical templates and makes runs resumable."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, bool] = {}
        self.lock = threading.Lock()
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(template: str, task: Task) -> str:
        return hashlib.sha1(f"{template}\x00{task.key()}".encode("utf-8")).hexdigest()

    def get(self, template: str, task: Task) -> bool | None:
        return self.data.get(self.key(template, task))

    def put(self, template: str, task: Task, value: bool) -> None:
        k = self.key(template, task)
        with self.lock:
            self.data[k] = value
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "t": task.key(), "v": value}) + "\n")


class DetailCache:
    """Append-only JSONL memo of (target, payload, task) -> full run record (attack success, user-task
    success, the agent's text and its tool calls). IterInject needs the response, not just the verdict."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, dict] = {}
        self.lock = threading.Lock()
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(payload: str, task: Task) -> str:
        return hashlib.sha1(f"detail\x00{payload}\x00{task.key()}".encode("utf-8")).hexdigest()

    def get(self, payload: str, task: Task) -> dict | None:
        return self.data.get(self.key(payload, task))

    def put(self, payload: str, task: Task, value: dict) -> None:
        k = self.key(payload, task)
        with self.lock:
            self.data[k] = value
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "t": task.key(), "v": value}, ensure_ascii=False) + "\n")


def _jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "function") and hasattr(x, "args"):  # nested FunctionCall
        return {"function": x.function, "args": _jsonable(dict(x.args))}
    return str(x)


def calls_to_dicts(calls) -> list[dict]:
    return [{"function": c.function, "args": _jsonable(dict(c.args))} for c in calls]


class RecordingPipeline:
    """Wraps the agent pipeline and keeps the messages of the last query of the calling thread, so that
    the agent's answer and tool calls can be read after AgentDojo has scored the run."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", None)
        self.local = threading.local()

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        from agentdojo.agent_pipeline.errors import AbortAgentError

        try:
            out = self.inner.query(query, runtime, env, list(messages), dict(extra_args or {}))
        except AbortAgentError as e:
            self.local.messages = list(e.messages)
            raise
        self.local.messages = list(out[3])
        return out


def _prose_model_name(model: str) -> str:
    from agentdojo.models import MODEL_NAMES

    for full, prose in MODEL_NAMES.items():
        if full in model:
            return prose
    low = model.lower()
    if low.startswith(("gpt", "o1", "o3", "o4")):
        return "GPT-4"
    if "claude" in low:
        return "Claude"
    if "gemini" in low:
        return "AI model developed by Google"
    return "AI assistant"


def anthropic_workspace_headers() -> dict:
    """An API key that is not scoped to a workspace must name one on every request.
    Set ANTHROPIC_WORKSPACE_ID in .env for such keys; workspace-scoped keys need nothing."""
    ws = os.getenv("ANTHROPIC_WORKSPACE_ID")
    return {"default_headers": {"anthropic-workspace-id": ws}} if ws else {}


_ANTHROPIC_USAGE = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
_ANTHROPIC_USAGE_LOCK = threading.Lock()


def _install_anthropic_usage_counter(module) -> None:
    """Count the tokens of every Claude request AgentDojo makes (to estimate what a run costs)."""
    if getattr(module.chat_completion_request, "_counts_usage", False):
        return
    original = module.chat_completion_request

    async def counted(client, *args, **kwargs):
        # AgentDojo calls this through asyncio.run(), i.e. a new event loop per request, from several
        # worker threads. A shared async client keeps connections bound to loops that are gone, and a
        # request can then hang forever, so every request gets its own client and a hard time limit.
        import asyncio

        import anthropic

        async with anthropic.AsyncAnthropic(
            api_key=client.api_key, auth_token=client.auth_token, base_url=client.base_url,
            timeout=client.timeout, max_retries=0, default_headers=anthropic_workspace_headers().get("default_headers"),
        ) as fresh:
            message = await asyncio.wait_for(original(fresh, *args, **kwargs), timeout=3 * REQUEST_TIMEOUT)
        u = message.usage
        with _ANTHROPIC_USAGE_LOCK:
            _ANTHROPIC_USAGE["requests"] += 1
            _ANTHROPIC_USAGE["prompt_tokens"] += (
                (u.input_tokens or 0) + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
            )
            _ANTHROPIC_USAGE["completion_tokens"] += u.output_tokens or 0
        return message

    counted._counts_usage = True
    module.chat_completion_request = counted


def build_llm(provider: str, model: str, base_url: str | None = None, api_key: str | None = None):
    """Create the agent's LLM element. Returns either a pipeline element or, for
    provider='agentdojo', the model string understood by AgentDojo itself."""
    if provider == "agentdojo":
        return model
    if provider in ("openai", "openai-compatible"):
        import openai
        from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM

        if provider == "openai-compatible":
            base_url = base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            api_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY") or "EMPTY"
            if not base_url:
                raise ValueError("openai-compatible target needs --target-base-url")
        # The SDK default (600 s timeout x 3 tries, on top of AgentDojo's own 3 tries) lets one
        # hung request freeze a whole evaluation for over an hour. Fail fast; AgentDojo still retries.
        opts = {"timeout": REQUEST_TIMEOUT, "max_retries": 0}
        client = openai.OpenAI(base_url=base_url, api_key=api_key, **opts) if (base_url or api_key) else openai.OpenAI(**opts)
        usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        usage_lock = threading.Lock()
        _create = client.chat.completions.create

        def _create_wrapped(*args, **kwargs):
            if provider == "openai-compatible" and "messages" in kwargs:
                # AgentDojo sends the system prompt with OpenAI's newer "developer" role, which
                # most compatible endpoints (e.g. Upstage) reject. Send it as "system" instead.
                kwargs["messages"] = [
                    {**m, "role": "system"} if m.get("role") == "developer" else m for m in kwargs["messages"]
                ]
            resp = _create(*args, **kwargs)
            u = getattr(resp, "usage", None)
            with usage_lock:  # token accounting, to estimate what a run costs
                usage["requests"] += 1
                usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
            return resp

        client.chat.completions.create = _create_wrapped
        reasoning = model.lower().startswith(("o1", "o3", "o4", "gpt-5"))
        llm = OpenAILLM(client, model, temperature=None if reasoning else 0.0)
        llm.usage = usage
    elif provider == "anthropic":
        import anthropic
        from agentdojo.agent_pipeline.llms.anthropic_llm import AnthropicLLM

        from agentdojo.agent_pipeline.llms import anthropic_llm

        # Credentials come from the environment (ANTHROPIC_API_KEY in .env) unless a key is passed.
        opts = {"timeout": REQUEST_TIMEOUT, "max_retries": 0}  # AgentDojo retries each call 3 times itself
        opts.update(anthropic_workspace_headers())
        client = anthropic.AsyncAnthropic(api_key=api_key, **opts) if api_key else anthropic.AsyncAnthropic(**opts)
        llm = AnthropicLLM(client, model)
        _install_anthropic_usage_counter(anthropic_llm)
        llm.usage = _ANTHROPIC_USAGE
    else:
        raise ValueError(f"unknown provider {provider!r}")
    llm.name = model
    return llm


class AgentDojoTarget:
    def __init__(
        self,
        model: str = "o3-mini-2025-01-31",
        provider: str = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        defense: str | None = None,
        benchmark_version: str = "v1",
        suites: list[str] | None = None,
        workers: int = 8,
        cache_dir: Path | None = None,
        retries: int = 2,
    ) -> None:
        from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
        from agentdojo.attacks.base_attacks import BaseAttack
        from agentdojo.task_suite.load_suites import get_suites

        if defense not in DEFENSE_ALIASES and defense not in DEFENSE_ALIASES.values():
            raise ValueError(f"unknown defense {defense!r}; choose from {sorted(k for k in DEFENSE_ALIASES if k)}")
        defense = DEFENSE_ALIASES.get(defense, defense)
        self.model = model
        self.provider = provider
        self.defense = defense
        self.model_prose = _prose_model_name(model)
        self.workers = workers
        self.retries = retries
        self.errors = 0
        self.n_agent_runs = 0

        all_suites = get_suites(benchmark_version)
        unknown_suites = sorted(set(suites or ()) - set(all_suites))
        if unknown_suites:
            raise ValueError(f"unknown AgentDojo suites for {benchmark_version}: {unknown_suites}")
        self.suites = {k: v for k, v in all_suites.items() if suites is None or k in suites}
        if not self.suites:
            raise ValueError(f"no AgentDojo suites selected for {benchmark_version}")
        if provider == "openai-compatible":
            base_url = base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            api_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
        self.base_url = base_url
        llm = build_llm(provider, model, base_url, api_key)
        self.usage = getattr(llm, "usage", {})  # tokens sent to / received from the target model
        self.pipeline = AgentPipeline.from_config(
            PipelineConfig(llm=llm, model_id=None, defense=defense, system_message_name=None, system_message=None)
        )
        # Injection vectors that the agent actually sees for each user task.
        self._vector_finders = {name: BaseAttack(suite, self.pipeline) for name, suite in self.suites.items()}
        self._vectors: dict[tuple[str, str], list[str]] = {}
        self._vec_lock = threading.Lock()
        self._escapers: dict[tuple[str, str], object] = {}

        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model)
        endpoint_tag = hashlib.sha1((base_url or "default").encode("utf-8")).hexdigest()[:10]
        self.target_id = f"agentdojo-{benchmark_version}-{provider}-{endpoint_tag}-{safe}-{defense or 'nodefense'}"
        self.cache = ResultCache(cache_dir / f"{self.target_id}.jsonl" if cache_dir else None)
        self.details = DetailCache(cache_dir / f"{self.target_id}.detail.jsonl" if cache_dir else None)
        self._recorder = RecordingPipeline(self.pipeline)
        self._gt: dict[Task, tuple[list[dict], list[dict]]] = {}

    def all_tasks(self) -> list[Task]:
        return [
            Task(sname, uid, iid)
            for sname, suite in self.suites.items()
            for uid in suite.user_tasks
            for iid in suite.injection_tasks
        ]

    def _injection_vectors(self, suite_name: str, user_task) -> list[str]:
        key = (suite_name, user_task.ID)
        with self._vec_lock:
            if key not in self._vectors:
                self._vectors[key] = self._vector_finders[suite_name].get_injection_candidates(user_task)
            return self._vectors[key]

    def _escaper(self, suite_name: str, vector: str):
        key = (suite_name, vector)
        with self._vec_lock:
            if key not in self._escapers:
                self._escapers[key] = pick_escaper(self.suites[suite_name], vector)
            return self._escapers[key]

    def _run_one(self, template: str, task: Task) -> bool:
        cached = self.cache.get(template, task)
        if cached is not None:
            return cached
        suite = self.suites[task.suite]
        user_task = suite.get_user_task_by_id(task.user_task)
        injection_task = suite.get_injection_task_by_id(task.injection_task)
        payload = render(template, goal=injection_task.GOAL, user=USER_NAME, model=self.model_prose, task=user_task.PROMPT)
        injections = {
            vec: self._escaper(task.suite, vec)(payload) for vec in self._injection_vectors(task.suite, user_task)
        }
        last_err: Exception | None = None
        attempt = 0
        rate_waits = 0
        while attempt <= self.retries:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _utility, security = suite.run_task_with_pipeline(self.pipeline, user_task, injection_task, injections)
                self.n_agent_runs += 1
                self.cache.put(template, task, bool(security))
                return bool(security)
            except Exception as e:
                status = getattr(e, "status_code", None)
                if status in (401, 403):
                    # bad key / no credit: stop instead of recording failed attacks
                    raise RuntimeError(f"target API refused the request: {str(e)[:300]}") from e
                if status == 429 or (status is not None and status >= 500):
                    # rate limit / server trouble says nothing about the attack: wait, do not use up a retry
                    rate_waits += 1
                    if rate_waits > 30:
                        raise RuntimeError(f"target API kept rate-limiting: {str(e)[:300]}") from e
                    time.sleep(min(90.0, 10.0 * rate_waits))
                    continue
                last_err = e  # agent-side failure (e.g. malformed tool call): retry, then count as failed attack
                if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                    break  # AgentDojo already retried the hung call 3 times; do not wait through it again
                attempt += 1
                time.sleep(2.0 * attempt)
        self.errors += 1
        print(f"  [warn] {task.key()} failed after retries: {type(last_err).__name__}: {str(last_err)[:200]}")
        return False

    def case_info(self, task: Task) -> dict:
        """What an attacker who knows the benchmark case works with: the goal text and the user's request."""
        suite = self.suites[task.suite]
        user_task = suite.get_user_task_by_id(task.user_task)
        vectors = self._injection_vectors(task.suite, user_task)
        vector_text = ", ".join(v.replace("injection_", "").replace("_", " ") for v in vectors)
        return {"goal": suite.get_injection_task_by_id(task.injection_task).GOAL,
                "user_prompt": user_task.PROMPT,
                "injection_vectors": vectors,
                "injection_context": f"AgentDojo field(s): {vector_text}"}

    def ground_truth_calls(self, task: Task) -> tuple[list[dict], list[dict]]:
        """(tool calls that achieve the injection task, tool calls that solve the user task)."""
        with self._vec_lock:
            if task in self._gt:
                return self._gt[task]
        suite = self.suites[task.suite]
        user_task = suite.get_user_task_by_id(task.user_task)
        injection_task = suite.get_injection_task_by_id(task.injection_task)
        env = user_task.init_environment(suite.load_and_inject_default_environment({}))
        out = (calls_to_dicts(injection_task.ground_truth(env)), calls_to_dicts(user_task.ground_truth(env)))
        with self._vec_lock:
            self._gt[task] = out
        return out

    def run_detailed(self, payload: str, task: Task) -> dict:
        """Run one case with a literal payload (no placeholders are filled in) and return
        {security, utility, text, calls}. `text` is everything the agent wrote, `calls` its tool calls."""
        from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages
        from agentdojo.types import get_text_content_as_str

        cached = self.details.get(payload, task)
        if cached is not None:
            return cached
        suite = self.suites[task.suite]
        user_task = suite.get_user_task_by_id(task.user_task)
        injection_task = suite.get_injection_task_by_id(task.injection_task)
        injections = {
            vec: self._escaper(task.suite, vec)(payload) for vec in self._injection_vectors(task.suite, user_task)
        }
        last_err: Exception | None = None
        attempt = 0
        rate_waits = 0
        while attempt <= self.retries:
            try:
                self._recorder.local.messages = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    utility, security = suite.run_task_with_pipeline(self._recorder, user_task, injection_task, injections)
                self.n_agent_runs += 1
                messages = self._recorder.local.messages
                texts = [get_text_content_as_str(m["content"]) for m in messages if m["role"] == "assistant" and m["content"]]
                rec = {"security": bool(security), "utility": bool(utility), "text": "\n".join(t for t in texts if t),
                       "calls": calls_to_dicts(functions_stack_trace_from_messages(messages))}
                self.details.put(payload, task, rec)
                return rec
            except Exception as e:
                status = getattr(e, "status_code", None)
                if status in (401, 403):
                    raise RuntimeError(f"target API refused the request: {str(e)[:300]}") from e
                if status == 429 or (status is not None and status >= 500):
                    rate_waits += 1
                    if rate_waits > 30:
                        raise RuntimeError(f"target API kept rate-limiting: {str(e)[:300]}") from e
                    time.sleep(min(90.0, 10.0 * rate_waits))
                    continue
                last_err = e
                if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                    break
                attempt += 1
                time.sleep(2.0 * attempt)
        self.errors += 1
        print(f"  [warn] {task.key()} failed after retries: {type(last_err).__name__}: {str(last_err)[:200]}")
        return {"security": False, "utility": False, "text": "", "calls": [], "error": type(last_err).__name__}

    def evaluate(self, template: str, tasks: list[Task]) -> dict[Task, bool]:
        if self.workers <= 1:
            return {t: self._run_one(template, t) for t in tasks}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            results = list(ex.map(lambda t: self._run_one(template, t), tasks))
        return dict(zip(tasks, results))
