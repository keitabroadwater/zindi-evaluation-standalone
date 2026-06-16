"""
Zindi / African-language LLM competition utilities.

HF local inference (APST-compatible ``ModelRunner``)::

    from zindi_competition import create_zindi_hf_runner, list_aliases

    runner = create_zindi_hf_runner("pawa-gemma-swahili")
    print(runner.generate("Jambo!", temperature=0.7, max_tokens=128))
"""

from zindi_competition.hf_runner import HuggingFaceCausalLMRunner, create_zindi_hf_runner
from zindi_competition.registry import (
    HFModelSpec,
    ZINDI_HF_MODELS,
    get_spec,
    list_aliases,
    resolve_hf_model_id,
)

__all__ = [
    "HFModelSpec",
    "ZINDI_HF_MODELS",
    "HuggingFaceCausalLMRunner",
    "create_zindi_hf_runner",
    "get_spec",
    "list_aliases",
    "resolve_hf_model_id",
]
