"""
Together.ai model identifiers and helper functions.

Provides easy access to Together.ai model names for common models.

IMPORTANT: Only includes ON-DEMAND models (not dedicated endpoint models).
Dedicated endpoint models require manual endpoint setup and are excluded.
"""

# On-demand models only (no dedicated endpoints required)
# Low-cost models (~20-80× cheaper than GPT-4)
ON_DEMAND_LOW_COST_MODELS = {
    "gemma-2b": "google/gemma-2b-it",  # Ultra-small, very cheap
    "gemma-3n-e4b": "google/gemma-3n-E4B-it",  # Gemma 3N E4B (on-demand version)
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct-Turbo",  # Fast, efficient
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",  # Confirmed available
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",  # May not be available
    "llama-3.2-3b-turbo": "meta-llama/Llama-3.2-3B-Instruct-Turbo",
    # Note: gemma-2-9b-it requires dedicated endpoint - excluded
    # Note: nemotron-nano-9b may require dedicated endpoint - excluded
}

# Mid-range on-demand models (~6-12× cheaper)
ON_DEMAND_MID_RANGE_MODELS = {
    "mistral-small-24b": "mistralai/Mistral-Small-24B-Instruct",
    "mistral-small": "mistralai/Mistral-Small-24B-Instruct-25.01",
    # Note: Large models (Qwen3-235B, GPT-OSS-120B, Llama-4) may require dedicated endpoints
    # Only include confirmed on-demand models
}

# All on-demand Together.ai models
ON_DEMAND_MODELS = {**ON_DEMAND_LOW_COST_MODELS, **ON_DEMAND_MID_RANGE_MODELS}

# Legacy mappings (for backward compatibility, but prefer ON_DEMAND_*)
LOW_COST_MODELS = ON_DEMAND_LOW_COST_MODELS.copy()
MID_RANGE_MODELS = ON_DEMAND_MID_RANGE_MODELS.copy()
TOGETHER_MODELS = ON_DEMAND_MODELS.copy()

# Models that require dedicated endpoints (EXCLUDED from Phase 1)
DEDICATED_ENDPOINT_MODELS = {
    "google/gemma-2-9b-it",  # Requires dedicated endpoint
    "google/gemma-2-27b-it",  # Requires dedicated endpoint
    "nvidia/Nemotron-Nano-9B-V2",  # May require dedicated endpoint
    "Qwen/Qwen3-235B-FP8-Throughput",  # Large model, likely dedicated
    "openai/gpt-oss-120b",  # Large model, likely dedicated
    "meta-llama/Llama-4-Scout-Instruct",  # Large model, likely dedicated
    "meta-llama/Llama-4-Maverick-Instruct",  # Large model, likely dedicated
}


def is_dedicated_endpoint_model(model_name: str) -> bool:
    """
    Check if a model requires a dedicated endpoint.
    
    Args:
        model_name: Full Together.ai model identifier
    
    Returns:
        True if model requires dedicated endpoint
    """
    return model_name in DEDICATED_ENDPOINT_MODELS


def is_on_demand_model(model_name: str) -> bool:
    """
    Check if a model is available on-demand (no dedicated endpoint required).
    
    Args:
        model_name: Full Together.ai model identifier
    
    Returns:
        True if model is on-demand
    """
    return model_name in ON_DEMAND_MODELS.values()


def get_together_model_id(short_name: str) -> str:
    """
    Get full Together.ai model identifier from short name.
    
    Only returns on-demand models (excludes dedicated endpoint models).
    
    Args:
        short_name: Short model name (e.g., "llama-3.2-3b")
    
    Returns:
        Full model identifier (e.g., "meta-llama/Llama-3.2-3B-Instruct")
    
    Raises:
        ValueError: If model requires dedicated endpoint
    """
    model_id = ON_DEMAND_MODELS.get(short_name.lower(), short_name)
    
    # Validate it's not a dedicated endpoint model
    if is_dedicated_endpoint_model(model_id):
        raise ValueError(
            f"Model {short_name} ({model_id}) requires a dedicated endpoint. "
            f"Use on-demand models only. Available: {list(ON_DEMAND_MODELS.keys())}"
        )
    
    return model_id


def validate_model_is_on_demand(model_name: str) -> bool:
    """
    Validate that a model is on-demand (can be called without dedicated endpoint).
    
    This function can be used to test models before running experiments.
    
    Args:
        model_name: Full Together.ai model identifier
    
    Returns:
        True if model is confirmed on-demand, False if dedicated endpoint required
    """
    if is_dedicated_endpoint_model(model_name):
        return False
    
    # If it's in our on-demand list, it's confirmed
    if is_on_demand_model(model_name):
        return True
    
    # Unknown model - assume it might need dedicated endpoint
    # User should test manually
    return None


def is_together_model(model_name: str) -> bool:
    """
    Check if a model name is a Together.ai model.
    
    Args:
        model_name: Model name to check
    
    Returns:
        True if it's a Together.ai model
    """
    # Check if it contains a slash (Together.ai format: org/model)
    if "/" in model_name:
        return True
    
    # Check known prefixes
    together_prefixes = (
        "meta-llama",
        "google",
        "mistralai",
        "Qwen",
        "nvidia",
        "openai/gpt-oss",
    )
    return any(model_name.startswith(prefix) for prefix in together_prefixes)


def get_provider_for_model(model_name: str) -> str:
    """
    Determine the provider for a model name.
    
    Args:
        model_name: Model name/identifier
    
    Returns:
        Provider name ("together" or "openai")
    """
    if is_together_model(model_name):
        return "together"
    else:
        return "openai"
