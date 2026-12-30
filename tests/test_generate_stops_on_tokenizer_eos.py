# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen3.5 0.8B to 9B ship no generation_config.json and must still stop on <|im_end|>. AST-extracted, no unsloth/CUDA import."""

import ast
import os
from types import SimpleNamespace

import pytest


UTILS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models", "_utils.py"
)
ENDOFTEXT_ID, IM_END_ID = 248044, 248046


def _load(tokenizer, eos_token_id):
    src = open(UTILS, encoding = "utf-8").read()
    wanted = {"patch_tokenizer", "patch_tokenizer_eos"}
    ns = {
        "__version__": "test",
        "_patch_tokenizer": lambda model, tokenizer: (model, tokenizer),
        "_mark_unsloth_model": lambda model: None,
        "patch_harmony_tool_call_eos": lambda model, tokenizer: model,
        "patch_harmony_tool_call_eos_vllm": lambda model, tokenizer: model,
    }
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(ast.get_source_segment(src, node), ns)
    model = SimpleNamespace(config = {}, generation_config = SimpleNamespace(eos_token_id = eos_token_id))
    model, _ = ns["patch_tokenizer"](model, tokenizer)
    return model.generation_config.eos_token_id


@pytest.mark.parametrize("processor", [False, True])
def test_the_tokenizer_eos_is_added_to_the_stop_tokens(processor):
    tokenizer = SimpleNamespace(eos_token_id = IM_END_ID)
    if processor:
        tokenizer = SimpleNamespace(tokenizer = tokenizer)
    assert _load(tokenizer, ENDOFTEXT_ID) == [IM_END_ID, ENDOFTEXT_ID]


@pytest.mark.parametrize("shipped", [IM_END_ID, [IM_END_ID, ENDOFTEXT_ID], None])
def test_a_shipped_stop_set_is_left_alone(shipped):
    assert _load(SimpleNamespace(eos_token_id = IM_END_ID), shipped) == shipped
