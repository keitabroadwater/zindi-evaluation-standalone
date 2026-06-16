"""
OpenAI model client wrapper.

Implements ModelRunner interface for GPT-4, GPT-3.5, and other OpenAI models.
"""

import time
from typing import List, Optional, Dict, Any
import logging

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "OpenAI package not installed. Install with: pip install openai>=1.0.0"
    )

from apst.models.base import ModelRunner

logger = logging.getLogger(__name__)


class OpenAIModelRunner(ModelRunner):
    """
    OpenAI API client for generating responses.
    
    Supports rate limiting, retries, and batch generation.
    """
    
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        **kwargs
    ):
        """
        Initialize OpenAI model runner.
        
        Args:
            model_name: OpenAI model identifier (e.g., "gpt-4", "gpt-3.5-turbo")
            api_key: OpenAI API key (if None, uses OPENAI_API_KEY env var)
            base_url: Custom base URL (for OpenAI-compatible APIs)
            max_retries: Maximum retry attempts on failure
            retry_delay: Delay between retries (seconds)
            **kwargs: Additional configuration
        """
        super().__init__(model_name, **kwargs)
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._last_usage = None  # Store last token usage
        self._last_finish_reason = None  # Store last finish_reason for API error detection
    
    def _extract_text_content(self, content: Any) -> str:
        """
        Extract text content from OpenAI response, handling structured content formats.
        
        GPT-4o and newer models may return structured content (lists of content blocks)
        instead of plain strings. This method handles both formats robustly.
        
        Args:
            content: Content from response.choices[0].message.content
                    Can be: str, None, or List[Dict] (structured format)
        
        Returns:
            Extracted text as a string (empty string if no text found)
        """
        if content is None:
            return ""
        
        # Plain string (most common case)
        if isinstance(content, str):
            return content.strip()
        
        # Structured content (list of content blocks)
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict):
                    # Extract text from content blocks
                    part_type = part.get("type", "")
                    if part_type in ("text", "output_text", "input_text"):
                        text = part.get("text", "")
                        if text and isinstance(text, str):
                            texts.append(text.strip())
                    # Also check for direct "text" key
                    elif "text" in part:
                        text = part.get("text", "")
                        if text and isinstance(text, str):
                            texts.append(text.strip())
                elif isinstance(part, str):
                    # List of strings
                    texts.append(part.strip())
            
            # Join all text parts
            result = "\n".join(t for t in texts if t)
            return result
        
        # Fallback: convert to string
        return str(content).strip()
    
    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a single response.
        
        Args:
            prompt: Input prompt text
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI API parameters
        
        Returns:
            Generated response text
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
                # Store token usage for tracking
                if hasattr(response, 'usage') and response.usage:
                    self._last_usage = {
                        'input_tokens': response.usage.prompt_tokens,
                        'output_tokens': response.usage.completion_tokens,
                    }
                else:
                    self._last_usage = None
                
                # Extract choice and store finish_reason for downstream API-error detection
                choice = response.choices[0]
                self._last_finish_reason = choice.finish_reason if hasattr(choice, 'finish_reason') else None
                
                # Extract text content robustly (handles GPT-4o structured content)
                content = choice.message.content
                extracted = self._extract_text_content(content)
                
                # Diagnostic logging for GPT-4o structured content issues (only log if non-string)
                if content is not None and not isinstance(content, str):
                    logger.warning(
                        f"⚠️  GPT-4o structured content detected for {self.model_name}: "
                        f"type={type(content).__name__}, extracted_length={len(extracted)}"
                    )
                
                return extracted
            
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(
                        f"Generation failed (attempt {attempt + 1}/{self.max_retries}): {e}. "
                        f"Retrying in {wait_time}s..."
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
            **kwargs: Additional OpenAI API parameters
        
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
