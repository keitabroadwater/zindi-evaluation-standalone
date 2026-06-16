"""
Local Hugging Face `transformers` runner mirroring a small `ModelRunner` API.

Install extras: ``pip install -e ".[local-hf]"`` (see ``pyproject.toml``).
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Union

from apst.models.base import ModelRunner

from zindi_competition.registry import HFModelSpec, get_spec

logger = logging.getLogger(__name__)

# Stops transformers from spawning Thread-auto_conversion (Hub safetensors PR bot); noisy on failure.
# Unset or set to 0/false if you explicitly want that behavior.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")


def _require_transformers():
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Zindi HF runner needs PyTorch and transformers. "
            'Install with: pip install -e ".[local-hf]"'
        ) from e


def _resolve_hf_token(token: Optional[Union[str, bool]]) -> Optional[Union[str, bool]]:
    """
    Hugging Face Hub auth for private / gated models.

    If ``token`` is None, reads ``HF_TOKEN`` or ``HUGGING_FACE_HUB_TOKEN`` (string).
    Pass ``token=True`` to use the token from ``huggingface-cli login`` cache only.
    """
    if token is not None:
        return token
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    return None


def _default_device() -> str:
    override = os.environ.get("ZINDI_DEVICE", "").strip().lower()
    if override in ("cpu", "cuda", "mps"):
        return override
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _hub_auth_hint(hf_model_id: str) -> str:
    return (
        f"Cannot access Hugging Face repo '{hf_model_id}'. "
        "If the model is gated: open its page on the Hub, accept the license / request access, "
        "then authenticate — set environment variable HF_TOKEN to a read token "
        "(https://huggingface.co/settings/tokens), run `huggingface-cli login`, "
        "or pass token=... to HuggingFaceCausalLMRunner / create_zindi_hf_runner(...)."
    )


def _format_prompt(tokenizer, user_text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception as e:
            logger.warning("chat_template failed (%s); using raw prompt", e)
    return user_text


class HuggingFaceCausalLMRunner(ModelRunner):
    """
    Loads ``AutoModelForCausalLM`` + ``AutoTokenizer`` from a Hugging Face hub id.

    Same surface as ``apst.models.base.ModelRunner``: ``generate`` / ``generate_batch``.

    **Gated / private Hub repos:** pass ``token=`` (string or ``True`` for CLI login cache),
    or set ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` after requesting model access on the Hub.

    **Weights / generation quirks:** by default ``use_safetensors=False`` avoids Hub auto-conversion
    threads that error on some checkpoints (you may still see a harmless traceback in a daemon
    thread on some ``transformers`` versions). Default generation uses ``use_cache=False`` so older
    checkpoint code that assumes tuple KV caches remains compatible with recent ``transformers``.
    On **Apple MPS**, weights default to **float32** to avoid NaN logits during sampling. Some
    checkpoints set ``avoid_mps=True`` (registry) and load on **CPU** instead. Pass
    ``use_cache=True`` for standard models if you need speed.
    """

    def __init__(
        self,
        hf_model_id: str,
        *,
        device: Optional[str] = None,
        trust_remote_code: bool = False,
        torch_dtype: Optional[str] = None,
        token: Optional[Union[str, bool]] = None,
        use_safetensors: bool = False,
        use_cache: bool = False,
        revision: Optional[str] = None,
        avoid_mps: bool = False,
        **kwargs,
    ):
        super().__init__(hf_model_id, **kwargs)
        _require_transformers()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = device or _default_device()
        if avoid_mps and self._device == "mps":
            logger.warning(
                "avoid_mps=True: using CPU instead of MPS (this model is configured to avoid Apple GPU generation issues)."
            )
            self._device = "cpu"
        self._torch_dtype = torch_dtype
        dtype_kw = {}
        if torch_dtype:
            dtype_kw["torch_dtype"] = getattr(torch, torch_dtype)
        elif self._device == "mps":
            # MPS + default fp16/bf16 often yields NaN logits under sampling (multinomial crash).
            dtype_kw["torch_dtype"] = torch.float32
            logger.info("Using torch.float32 on MPS for numerical stability (override with torch_dtype=...)")
        elif self._device == "cpu" and not torch_dtype:
            dtype_kw["torch_dtype"] = torch.float32

        load_kw = {
            "trust_remote_code": trust_remote_code,
            "use_safetensors": use_safetensors,
            **dtype_kw,
        }
        if revision is not None:
            load_kw["revision"] = revision
        if self._device == "cuda":
            load_kw["device_map"] = "auto"

        resolved_token = _resolve_hf_token(token)
        if resolved_token is not None:
            load_kw["token"] = resolved_token

        _skip_tok = frozenset({"device_map", "use_safetensors", "torch_dtype"})
        tok_kw = {k: v for k, v in load_kw.items() if k not in _skip_tok}

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_model_id, **tok_kw)
        except OSError as e:
            el = str(e).lower()
            if "gated" in el or "restricted" in el or "authorized list" in el:
                raise OSError(_hub_auth_hint(hf_model_id)) from e
            raise
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self._model = AutoModelForCausalLM.from_pretrained(hf_model_id, **load_kw)
        except OSError as e:
            el = str(e).lower()
            if "gated" in el or "restricted" in el or "authorized list" in el:
                raise OSError(_hub_auth_hint(hf_model_id)) from e
            raise
        if "device_map" not in load_kw:
            self._model.to(self._device)
        self._model.eval()
        self._use_cache = use_cache
        self._model.config.use_cache = use_cache
        if hasattr(self._model, "generation_config"):
            self._model.generation_config.use_cache = use_cache

    @property
    def model(self):
        """Loaded transformers model for notebook-level inspection/debugging."""
        return self._model

    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:
        import torch

        retry_greedy = bool(kwargs.pop("_zindi_retry_greedy_on_bad_probs", True))

        text = _format_prompt(self.tokenizer, prompt)
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        max_new = max_tokens if max_tokens is not None else 256

        gen_kw = {
            "max_new_tokens": max_new,
            "pad_token_id": self.tokenizer.pad_token_id,
            **kwargs,
        }
        if "use_cache" not in gen_kw:
            # Remote code (e.g. InkubaLM) may assume tuple KV cache, not transformers DynamicCache
            gen_kw["use_cache"] = self._use_cache
        if temperature is not None and temperature > 0:
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = float(temperature)
        else:
            gen_kw["do_sample"] = False

        with torch.inference_mode():
            try:
                out = self._model.generate(**inputs, **gen_kw)
            except RuntimeError as e:
                msg = str(e).lower()
                if (
                    retry_greedy
                    and gen_kw.get("do_sample")
                    and ("multinomial" in msg or "probability tensor" in msg)
                ):
                    logger.warning(
                        "Sampling failed (%s); retrying with greedy decoding (do_sample=False).",
                        e,
                    )
                    gen_kw = {**gen_kw, "do_sample": False}
                    gen_kw.pop("temperature", None)
                    gen_kw.pop("top_p", None)
                    gen_kw.pop("top_k", None)
                    out = self._model.generate(**inputs, **gen_kw)
                else:
                    raise

        new_tokens = out[0, input_len:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return decoded

    def generate_batch(
        self,
        prompts: List[str],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> List[str]:
        return [self.generate(p, temperature=temperature, max_tokens=max_tokens, **kwargs) for p in prompts]


def create_zindi_hf_runner(
    alias: str,
    *,
    hf_model_id: Optional[str] = None,
    **runner_kwargs,
) -> ModelRunner:
    """
    Build a ``ModelRunner`` for a competition model by short ``alias``.

    For a hub id not in the registry, pass ``hf_model_id=...`` and any ``alias`` string
    (the alias is only used for logging / repr in that case).

    Gated models: set ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN``, or pass ``token=`` (see
    ``HuggingFaceCausalLMRunner``).
    """
    if hf_model_id:
        spec = HFModelSpec(alias=alias, hf_model_id=hf_model_id, backend="causal_lm")
    else:
        spec = get_spec(alias)
    if spec.backend != "causal_lm":
        raise ValueError(
            f"Model {spec.alias} ({spec.hf_model_id}) is backend={spec.backend!r}, not causal_lm. "
            f"{spec.notes or 'Use a different pipeline for this checkpoint.'}"
        )
    avoid_mps = runner_kwargs.pop("avoid_mps", spec.avoid_mps)
    trust_remote_code = runner_kwargs.pop("trust_remote_code", spec.trust_remote_code)
    use_safetensors = runner_kwargs.pop("use_safetensors", spec.use_safetensors)
    use_cache = runner_kwargs.pop("use_cache", spec.use_cache)
    return HuggingFaceCausalLMRunner(
        spec.hf_model_id,
        avoid_mps=avoid_mps,
        trust_remote_code=trust_remote_code,
        use_safetensors=use_safetensors,
        use_cache=use_cache,
        **runner_kwargs,
    )
