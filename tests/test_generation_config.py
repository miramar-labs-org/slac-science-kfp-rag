"""Regression test for the generator's token budget.

run-010: gpt-oss:20b is a reasoning model, and its reasoning tokens count
against max_tokens. With max_new_tokens=512 it spent the whole budget
reasoning on one question and returned an empty answer
(finish_reason=length), so the gate ERRORed. The budget must leave room
for reasoning plus the answer, and the pipeline default must come from config.
"""

import yaml

from conftest import ROOT

MIN_REASONING_BUDGET = 2048


def test_generator_budget_leaves_room_for_reasoning():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert cfg["llm"]["max_new_tokens"] >= MIN_REASONING_BUDGET


def test_max_new_tokens_default_comes_from_config(env):
    from kfp import compiler

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    out = env.tmp / "p_gen.yaml"
    compiler.Compiler().compile(env.p.pipeline, str(out))
    spec = next(yaml.safe_load_all(out.read_text()))  # doc 2 is the k8s platform spec
    params = spec["root"]["inputDefinitions"]["parameters"]
    assert params["max_new_tokens"]["defaultValue"] == cfg["llm"]["max_new_tokens"]
