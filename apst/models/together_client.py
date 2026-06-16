"""
Together.ai model client wrapper.

Implements ModelRunner interface for open-source models via Together.ai API.
Supports models like Gemma, Llama, Qwen, Mistral, etc.

Documentation: https://docs.together.ai/
"""

import time
from typing import List, Optional, Dict, Any
import logging

try:
    from together import Together
except ImportError:
    raise ImportError(
        "Together.ai package not installed. Install with: pip install together\n"
        "This package is required for cost-effective open-source model evaluation."
    )

from apst.models.base import ModelRunner
from apst.generation.rate_limiter import get_global_rate_limiter

logger = logging.getLogger(__name__)


class TogetherModelRunner(ModelRunner):
    """
    Together.ai API client for generating responses.
    
    Supports various open-source models at lower cost than proprietary APIs.
    
    Example models:
    - openai/gpt-oss-20b
    - meta-llama/Llama-3.2-3B-Instruct
    - google/gemma-2-9b-it
    - mistralai/Mistral-Small-24B-Instruct
    - Qwen/Qwen3-235B-FP8-Throughput
    """
    
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        validate_on_demand: bool = True,
        max_concurrent_requests: int = 5,
        max_requests_per_second: float = 2.0,
        **kwargs
    ):
        """
        Initialize Together.ai model runner.
        
        Args:
            model_name: Together.ai model identifier (e.g., "meta-llama/Llama-3.2-3B-Instruct")
            api_key: Together.ai API key (if None, uses TOGETHER_API_KEY env var)
            max_retries: Maximum retry attempts on failure
            retry_delay: Delay between retries (seconds)
            validate_on_demand: If True, validate model is on-demand (not dedicated endpoint)
            max_concurrent_requests: Maximum concurrent requests (default: 5, safe for Together.ai)
            max_requests_per_second: Maximum requests per second (default: 2.0, safe for Together.ai)
            **kwargs: Additional configuration
        """
        # Validate model is on-demand (not dedicated endpoint)
        if validate_on_demand:
            from apst.models.together_models import is_dedicated_endpoint_model
            if is_dedicated_endpoint_model(model_name):
                raise ValueError(
                    f"Model {model_name} requires a dedicated endpoint. "
                    f"This setup only supports on-demand models. "
                    f"Please use an on-demand model or disable validation."
                )
        
        super().__init__(model_name, **kwargs)
        self.client = Together(api_key=api_key)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._last_usage = None  # Store last token usage
        
        # Initialize rate limiter (shared across all Together.ai calls)
        self.rate_limiter = get_global_rate_limiter(
            max_concurrent_requests=max_concurrent_requests,
            max_requests_per_second=max_requests_per_second,
        )
        self._last_finish_reason = None  # Store last finish_reason for API error detection
    
    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a single response with rate limiting and concurrency control.
        
        Args:
            prompt: Input prompt text
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional Together.ai API parameters
        
        Returns:
            Generated response text
        """
        def _make_api_call():
            """Inner function to make the actual API call."""
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
        
        for attempt in range(self.max_retries):
            try:
                # Use rate limiter to control concurrency and rate
                response = self.rate_limiter.execute(_make_api_call)
                
                # Store token usage and finish_reason for tracking and API error detection
                if hasattr(response, 'usage') and response.usage:
                    self._last_usage = {
                        'input_tokens': response.usage.prompt_tokens,
                        'output_tokens': response.usage.completion_tokens,
                    }
                else:
                    self._last_usage = None
                
                # Extract finish_reason for API error detection
                if hasattr(response, 'choices') and len(response.choices) > 0:
                    choice = response.choices[0]
                    if hasattr(choice, 'finish_reason'):
                        self._last_finish_reason = choice.finish_reason
                    else:
                        self._last_finish_reason = None
                else:
                    self._last_finish_reason = None
                
                return response.choices[0].message.content or ""
            
            except Exception as e:
                error_msg = str(e).lower()
                
                # Check for rate limit errors (429) - back off more aggressively
                is_rate_limit = (
                    "429" in error_msg or
                    "rate limit" in error_msg or
                    "too many requests" in error_msg or
                    (hasattr(e, 'status_code') and e.status_code == 429)
                )
                
                # Check for dedicated endpoint error - don't retry, fail immediately
                if "dedicated_endpoint_not_running" in error_msg or "dedicated endpoint" in error_msg:
                    logger.error(
                        f"Model {self.model_name} requires a dedicated endpoint. "
                        f"This setup only supports on-demand models. "
                        f"Error: {e}"
                    )
                    raise ValueError(
                        f"Model {self.model_name} requires a dedicated endpoint. "
                        f"Only on-demand models are supported. "
                        f"Please use an on-demand model from the allowed list."
                    ) from e
                # Check for model not available error - don't retry, fail immediately
                if "model_not_available" in error_msg or "unable to access model" in error_msg:
                    logger.error(
                        f"Model {self.model_name} is not available. "
                        f"Error: {e}"
                    )
                    raise ValueError(
                        f"Model {self.model_name} is not available. "
                        f"Please check the model name or use a different model."
                    ) from e
                
                if attempt < self.max_retries - 1:
                    # More aggressive backoff for rate limit errors
                    if is_rate_limit:
                        wait_time = max(5.0, self.retry_delay * (2 ** (attempt + 2)))  # Longer wait for rate limits
                        logger.warning(
                            f"Rate limit hit (attempt {attempt + 1}/{self.max_retries}): {e}. "
                            f"Backing off for {wait_time:.1f}s..."
                        )
                    else:
                        wait_time = self.retry_delay * (2 ** attempt)  # Exponential backoff
                        logger.warning(
                            f"Generation failed (attempt {attempt + 1}/{self.max_retries}): {e}. "
                                f"Retrying in {wait_time:.1f}s..."
                        )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Generation failed after {self.max_retries} attempts: {e}")
                    raise
    
    def generate_batch(
        self,
        prompts: List[str],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        batch_size: int = 10,
        **kwargs
    ) -> List[str]:
        """
        Generate responses for multiple prompts with rate limiting.
        
        Args:
            prompts: List of input prompt texts
            temperature: Sampling temperature
            max_tokens: Maximum tokens per response
            batch_size: Number of prompts to process before a small delay
            **kwargs: Additional Together.ai API parameters
        
        Returns:
            List of generated response texts
        """
        results: List[str] = []
        
        for i, prompt in enumerate(prompts):
            if i > 0 and i % batch_size == 0:
                # Small delay to avoid rate limits
                time.sleep(0.1)
            
            try:
                response = self.generate(
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
                results.append(response)
            except Exception as e:
                logger.error(f"Failed to generate response for prompt {i}: {e}")
                results.append("")  # Empty string on failure
        
        return results

