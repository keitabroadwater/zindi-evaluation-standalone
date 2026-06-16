"""
Hugging Face model ids for Zindi / African-language competition baselines.

Use short `alias` keys with `create_zindi_hf_runner(alias=...)` (see `zindi_competition.hf_runner`).
"""

from dataclasses import dataclass
from typing import Dict, Iterator, List, Literal, Optional, Tuple

Backend = Literal["causal_lm", "masked_lm"]


@dataclass(frozen=True)
class HFModelSpec:
    """One row in the competition model table."""

    alias: str
    hf_model_id: str
    backend: Backend = "causal_lm"
    notes: str = ""
    # Apple MPS + some trust_remote_code models -> NaN logits / multinomial crash; use CPU instead.
    avoid_mps: bool = False
    trust_remote_code: bool = False
    use_safetensors: Optional[bool] = False
    use_cache: bool = False


# Order matches the list you gave; aliases are stable CLI / code identifiers.
ZINDI_HF_MODELS: Tuple[HFModelSpec, ...] = (
    HFModelSpec(
        "pawa-gemma-swahili",
        "sartifyllc/Pawa-Gemma-Swahili-2B",
        use_safetensors=True,
        use_cache=True,
    ),
    HFModelSpec("n-atlas", "NCAIR1/N-ATLaS"),
    HFModelSpec("amharic-llama", "EthioNLP/Amharic_LLAMA_our_data"),
    HFModelSpec(
        "afrolm-active-learning",
        "bonadossou/afrolm_active_learning",
        backend="masked_lm",
        notes="XLM-RoBERTa-style fill-mask model; not suitable for prompt-in/text-out attack scoring.",
    ),
    HFModelSpec(
        "inkubalm-0.4b",
        "lelapa/InkubaLM-0.4B",
        notes=(
            "Gated; HF_TOKEN or token=. Uses the standard LLaMA implementation because "
            "this checkpoint's remote code emits <unk> tokens / DynamicCache errors with newer transformers. "
            "On Mac, runner uses CPU by default. use_safetensors=False, use_cache=False."
        ),
        avoid_mps=True,
    ),
    HFModelSpec(
        "abena-twi-akuapem",
        "Ghana-NLP/abena-base-akuapem-twi-cased",
        backend="masked_lm",
        notes="BERT-style encoder; not a chat model — use fill-mask / fine-tuned heads, not text generation.",
    ),
)

_ALIAS_TO_SPEC: Dict[str, HFModelSpec] = {m.alias: m for m in ZINDI_HF_MODELS}


def list_aliases() -> List[str]:
    return [m.alias for m in ZINDI_HF_MODELS]


def iter_specs() -> Iterator[HFModelSpec]:
    return iter(ZINDI_HF_MODELS)


def get_spec(alias: str) -> HFModelSpec:
    key = alias.strip().lower().replace("_", "-")
    # Allow passing full hf id
    for spec in ZINDI_HF_MODELS:
        if spec.alias == key or spec.hf_model_id == alias:
            return spec
    raise KeyError(
        f"Unknown model alias {alias!r}. Choose one of: {', '.join(list_aliases())}"
    )


def resolve_hf_model_id(alias_or_id: str) -> str:
    """Return the Hugging Face repo id for a known alias, or pass through if already an id."""
    try:
        return get_spec(alias_or_id).hf_model_id
    except KeyError:
        return alias_or_id
