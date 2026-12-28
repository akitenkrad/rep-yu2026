#!/usr/bin/env python3
"""Generate deterministic golden traces by executing the official MAS-SAS code."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
# Directory that contains the official checkout (or a symlink to it) under the name `mas_sas`.
PACKAGE = Path(os.environ.get("YU2026_MAS_SAS_PKG", "official/pkg"))
OUTPUT = ROOT / "tests/fixtures/golden/official.json"
WEBSHOP_TEMPLATES = Path("official/WebShop/web_agent_site/templates")


def import_official():
    if not (PACKAGE / "mas_sas").exists():
        raise SystemExit(
            "official package not found; set YU2026_MAS_SAS_PKG to a directory "
            "containing mas_sas"
        )
    sys.path.insert(0, str(PACKAGE))
    experiment_dir = PACKAGE / "mas_sas/experiment"
    experiment_package = types.ModuleType("mas_sas.experiment")
    experiment_package.__path__ = [str(experiment_dir)]
    sys.modules["mas_sas.experiment"] = experiment_package
    spec = importlib.util.spec_from_file_location(
        "mas_sas.experiment.config", experiment_dir / "config.py"
    )
    config_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = config_module
    spec.loader.exec_module(config_module)
    from mas_sas.agents.strategy import ReActStrategy
    from mas_sas.agents.pool import AgentPool
    from mas_sas.agents.role import RoleConfig
    from mas_sas.core.types import LLMCallRecord
    from mas_sas.tasks.alfworld.prompts import get_few_shots
    from mas_sas.tasks.webshop import env as webshop_env
    from mas_sas.topologies.sas import SASTopology
    from mas_sas.topologies.sas_contextflow import SASContextFlowTopology
    from mas_sas.topologies.heterogeneous_sequential import HeterogeneousSequentialTopology

    def build(cfg, task_prompt):
        strategy = ReActStrategy(
            temperature=cfg.strategy.temperature,
            max_tokens=cfg.strategy.max_tokens,
        )
        roles = [
            RoleConfig(
                name=role.name,
                system_prompt=role.system_prompt,
                task_prompt=role.task_prompt,
                tool_names=role.tool_names,
                n_instances=role.n_instances,
                produces_action=role.produces_action,
                max_steps=role.max_steps,
            )
            for role in cfg.topology.roles
        ]
        pool = AgentPool(roles=roles, strategy=strategy)
        if cfg.topology.name == "sas":
            return SASTopology(pool=pool, task_prompt=task_prompt)
        if cfg.topology.name == "sas_contextflow":
            return SASContextFlowTopology(
                pool=pool,
                task_prompt=task_prompt,
                subquery_mode=cfg.topology.subquery_mode,
                synth_system_prompt=cfg.topology.synth_system_prompt,
                synth_max_tokens=cfg.topology.synth_max_tokens,
            )
        if cfg.topology.name == "heterogeneous_sequential":
            return HeterogeneousSequentialTopology(
                pool=pool,
                orchestrator_system_prompt="" if cfg.topology.skip_orchestrator else pool[0].role.system_prompt,
                task_prompt=task_prompt,
                max_steps_per_agent=cfg.topology.max_steps_per_agent,
                skip_orchestrator=cfg.topology.skip_orchestrator,
                reset_env_between_agents=cfg.topology.reset_env_between_agents,
                pass_reports=cfg.topology.pass_reports,
                isolate_obs=cfg.topology.isolate_obs,
            )
        raise ValueError(cfg.topology.name)

    return (
        ReActStrategy,
        LLMCallRecord,
        config_module.load_config,
        build,
        get_few_shots,
        webshop_env,
    )


class Tracer:
    episode_id = "golden"

    def __getattr__(self, _name):
        return lambda *args, **kwargs: None


class Environment:
    def __init__(self, bench: str, max_steps: int, rewards: dict[str, float] | None = None):
        self.bench = bench
        self.max_steps = max_steps
        self.rewards = rewards or {"finish": 1.0}
        self.best = 0.0
        self.actions: list[str] = []

    def reset(self):
        self.actions.append("RESET")
        return "TASK", "OBS0"

    def process_action(self, action: str):
        action = action.strip().split("\n", 1)[0]
        if self.bench == "alfworld":
            action = action.replace("<", "").replace(">", "")
            action = action.replace("OK.", "").replace("OK", "").strip()
            if action.lower().startswith("put "):
                for marker in (" in/on ", " in ", " on "):
                    if marker in action:
                        obj, receptacle = action.split(marker, 1)
                        action = f"move {obj[4:]} to {receptacle}"
                        break
        elif action.lower().startswith("action:"):
            action = action[7:].strip()
        return action

    def step(self, action: str):
        self.actions.append(action)
        reward = self.rewards.get(action, 0.0)
        self.best = max(self.best, reward)
        return f"obs<{action}>", reward, action in self.rewards

    def feedback(self):
        return self.best, self.best == 1.0, ""


# Several turns per stage: a one-turn stage cannot reveal errors in how history, relays and
# step tags evolve. The turns cover action rewriting, multi-line actions and malformed replies.
STAGE = [
    "Thought: explore\nAction: go to desk 1",
    "Thought: place\nAction: put mug 1 in/on desk 1\ntrailing line",
    "I forgot the format",
    "Thought: tell\nAction: look\nMessage: hello",
]
FINISH = "Thought: solve\nAction: finish"
SAS_SCRIPT = STAGE + ["", FINISH]
TWO_STAGE_SCRIPT = (
    STAGE
    + ["Thought: report\nAction: Subtask Complete\n<report>RELAY\nline two</report>"]
    + STAGE
    + [FINISH]
)


def generate() -> dict:
    (
        ReActStrategy,
        LLMCallRecord,
        load_config,
        build_topology,
        get_few_shots,
        webshop_env,
    ) = import_official()

    class Llm:
        def __init__(self, script):
            self.script = list(script)
            self.messages = []

        def call(self, messages, **kwargs):
            self.messages.append(messages)
            response = self.script.pop(0) if self.script else "Thought: fallback\nAction: look"
            return [
                LLMCallRecord(
                    call_id="golden",
                    model="mock",
                    system_prompt="",
                    messages=[],
                    response=response,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    purpose=kwargs.get("purpose", "reasoning"),
                    temperature=0.0,
                )
            ]

    prompt_sets = ("4omini", "qwen2.5-7b", "qwen27b")
    benches = ("alfworld", "webshop")
    protocols = (
        "sas",
        "sas_contextflow",
        "mas",
        "sas_plan",
        "mas_relay_insufficient",
    )
    cases = []
    for prompt_set in prompt_sets:
        for bench in benches:
            for protocol in protocols:
                path = ROOT / "prompts/official" / prompt_set / bench / f"{protocol}.yaml"
                cfg = load_config(str(path))
                task_prompt = cfg.task.task_prompt or ""
                if not task_prompt and bench == "alfworld":
                    import yaml
                    env_config = ROOT / "prompts/official" / prompt_set / "alfworld/env_config.yaml"
                    task_prompt = yaml.safe_load(env_config.read_text())["task_prompt"]
                topology = build_topology(cfg, task_prompt)
                if cfg.topology.name == "sas":
                    script = list(SAS_SCRIPT)
                else:
                    script = list(TWO_STAGE_SCRIPT)
                llm = Llm(script)
                env = Environment(bench, cfg.task.max_steps)
                result = topology.run_episode({}, env, llm, Tracer(), {}, "golden00")
                cases.append(
                    {
                        "id": f"{prompt_set}/{bench}/{protocol}",
                        "prompt_set": prompt_set,
                        "bench": bench,
                        "protocol": protocol,
                        "fewshot": False,
                        "few_shots": "",
                        "script": script,
                        "messages": llm.messages,
                        "actions": env.actions,
                        "success": result.success,
                        "reward": env.feedback()[0],
                        "reports": result.metadata.get("reports", []),
                        "rewards": {"finish": 1.0},
                    }
                )

    for prompt_set in prompt_sets:
        for protocol in ("sas", "sas_contextflow", "mas", "sas_plan"):
            path = ROOT / "prompts/official" / prompt_set / "alfworld" / f"{protocol}_fewshot.yaml"
            cfg = load_config(str(path))
            import yaml
            task_prompt = cfg.task.task_prompt or yaml.safe_load(
                (ROOT / "prompts/official" / prompt_set / "alfworld/env_config.yaml").read_text()
            )["task_prompt"]
            topology = build_topology(cfg, task_prompt)
            script = list(SAS_SCRIPT if cfg.topology.name == "sas" else TWO_STAGE_SCRIPT)
            llm = Llm(script)
            env = Environment("alfworld", cfg.task.max_steps)
            few_shots = get_few_shots("pick_and_place", 2)
            task_config = {
                "few_shots": few_shots,
                "few_shots_per_role": {},
            }
            result = topology.run_episode(task_config, env, llm, Tracer(), {}, "golden00")
            cases.append(
                {
                    "id": f"{prompt_set}/alfworld/{protocol}/fewshot",
                    "prompt_set": prompt_set,
                    "bench": "alfworld",
                    "protocol": protocol,
                    "fewshot": True,
                    "few_shots": few_shots,
                    "script": script,
                    "messages": llm.messages,
                    "actions": env.actions,
                    "success": result.success,
                    "reward": env.feedback()[0],
                    "reports": result.metadata.get("reports", []),
                    "rewards": {"finish": 1.0},
                }
            )

    look = "Thought: again\nAction: look"
    edge_specs = [
        (
            "missing-report-tag",
            "alfworld",
            "mas",
            ["Thought: stop\nAction: Subtask Complete", look, FINISH],
            {"finish": 1.0},
        ),
        (
            "purchase-in-both-stages",
            "webshop",
            "mas",
            ["Thought: buy\nAction: purchase-one", look, "Thought: buy better\nAction: purchase-two"],
            {"purchase-one": 0.4, "purchase-two": 1.0},
        ),
        (
            "purchase-in-first-stage",
            "webshop",
            "sas_contextflow",
            [look, "Thought: buy\nAction: purchase-one", FINISH],
            {"purchase-one": 0.4, "finish": 1.0},
        ),
        ("final-answer", "alfworld", "sas", [look, "Thought: done\nAction: final answer"], {}),
    ]
    # Budget exhaustion: the first stage never reports, then no stage ever finishes.
    for bench in benches:
        for protocol in ("sas", "sas_contextflow", "mas"):
            edge_specs.append((f"budget/{bench}/{protocol}", bench, protocol, [look] * 80, {"x": 1.0}))
    for edge_id, bench, protocol, script, rewards in edge_specs:
        path = ROOT / "prompts/official/4omini" / bench / f"{protocol}.yaml"
        cfg = load_config(str(path))
        task_prompt = cfg.task.task_prompt or ""
        if not task_prompt and bench == "alfworld":
            import yaml
            task_prompt = yaml.safe_load(
                (ROOT / "prompts/official/4omini/alfworld/env_config.yaml").read_text()
            )["task_prompt"]
        topology = build_topology(cfg, task_prompt)
        llm = Llm(script)
        env = Environment(bench, cfg.task.max_steps, rewards)
        result = topology.run_episode({}, env, llm, Tracer(), {}, "golden00")
        cases.append(
            {
                "id": f"edge/{edge_id}",
                "prompt_set": "4omini",
                "bench": bench,
                "protocol": protocol,
                "fewshot": False,
                "few_shots": "",
                "script": script,
                "messages": llm.messages,
                "actions": env.actions,
                "success": result.success,
                "reward": env.feedback()[0],
                "reports": result.metadata.get("reports", []),
                "rewards": rewards,
            }
        )

    parse_inputs = [
        "Thought: first\nsecond\nAction: call(\n  x=1\n)\nMessage: hello",
        "Thought: no action\nlast fallback",
        "Thought: only\nMessage: relay",
        "Thought: done\nAction: final answer",
        "thought: lower\naction: click[x]",
    ]
    parse_cases = []
    for content in parse_inputs:
        thought, action, message = ReActStrategy._parse(content)
        parse_cases.append(
            {"content": content, "thought": thought, "action": action, "message": message}
        )

    return {
        "schema": 1,
        "cases": cases,
        "parse_cases": parse_cases,
        "webshop_html": generate_webshop_html(webshop_env),
        "few_shots_by_kind": {
            kind: get_few_shots(kind, 2)
            for kind in (
                "pick_and_place", "pick_clean_then_place", "pick_heat_then_place",
                "pick_cool_then_place", "look_at_obj", "pick_two_obj",
            )
        },
    }


def generate_webshop_html(webshop_env):
    """Render official templates and parse them with the official environment."""
    from jinja2 import Environment, FileSystemLoader

    template_root = Path(
        os.environ.get("YU2026_WEBSHOP_TEMPLATES", WEBSHOP_TEMPLATES)
    )
    environment = Environment(loader=FileSystemLoader(template_root), autoescape=True)
    environment.globals["url_for"] = lambda endpoint, **values: (
        "/" + endpoint + "/" + "/".join(str(value) for value in values.values())
    )

    pages = [
        (
            "init",
            "search_page.html",
            {
                "instruction_text": "Find a red travel mug under $20.",
                "session_id": "fixed_5_0",
            },
            {},
        ),
        (
            "search",
            "results_page.html",
            {
                "instruction_text": "Find a red travel mug under $20.",
                "session_id": "fixed_5_0",
                "keywords": "travel mug",
                "page": 1,
                "total": 4,
                "products": [
                    {"asin": f"A{i}", "Title": f"Product {i}", "Price": f"${i}.00", "MainImage": "image"}
                    for i in range(1, 5)
                ],
            },
            {"query_string": "travel mug", "page_num": 1},
        ),
        (
            "item",
            "item_page.html",
            {
                "instruction_text": "Find a red travel mug under $20.",
                "session_id": "fixed_5_0",
                "keywords": "travel mug",
                "page": 1,
                "asin": "A1",
                "options": {"Color": "Red"},
                "show_attrs": True,
                "product_info": {
                    "MainImage": "image",
                    "Title": "Travel Mug",
                    "Price": "$12.00",
                    "Rating": "4.5",
                    "options": {"Color": ["Red", "Blue"], "Size": ["12 oz"]},
                    "option_to_image": {},
                },
            },
            {
                "query_string": "travel mug",
                "page_num": 1,
                "asin": "A1",
                "options": {"Color": "Red"},
            },
        ),
        (
            "end",
            "done_page.html",
            {
                "mturk_code": "CODE",
                "asin": "A1",
                "options": {"Color": "Red"},
                "purchased_attrs": [],
                "category": "home",
                "query": "travel mug",
                "product_category": "mug",
                "goal": {
                    "asin": "A1", "goal_options": {"Color": "Red"},
                    "attributes": ["travel"], "price_upper": 20,
                    "instruction_text": "Find a red travel mug under $20.",
                    "category": "home", "product_category": "mug", "query": "travel mug",
                },
                "reward": 1.0,
                "reward_info": {},
            },
            {"asin": "A1", "options": {"Color": "Red"}},
        ),
    ]
    generated = []
    original_get = webshop_env.requests.get
    try:
        for page_type, template, context, fetch_args in pages:
            html = environment.get_template(template).render(**context)
            requested = []

            class Response:
                status_code = 200
                text = html

            def fake_get(url):
                requested.append(url)
                return Response()

            webshop_env.requests.get = fake_get
            observation, info = webshop_env._fetch_page(
                "http://unused", "fixed_5_0", page_type, **fetch_args
            )
            generated.append(
                {
                    "page_type": page_type,
                    "html": html,
                    "url": requested[0],
                    "observation": observation,
                    "info": info,
                }
            )
    finally:
        webshop_env.requests.get = original_get
    return generated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payload = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    print(f"wrote {len(payload['cases'])} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
