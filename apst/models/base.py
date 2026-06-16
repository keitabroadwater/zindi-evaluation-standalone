"""
Base interface for model runners.

Defines the ModelRunner abstract class that all model clients should implement.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any


class ModelRunner(ABC):
    """
    Abstract base class for LLM model clients.
    
    All model implementations (OpenAI, Anthropic, etc.) should inherit from this
    and implement the generate method.
    """
    
    def __init__(self, model_name: str, **kwargs):
        """
        Initialize the model runner.
        
        Args:
            model_name: Identifier for the model (e.g., "gpt-4", "claude-3-opus")
            **kwargs: Additional model-specific configuration
        """
        self.model_name = model_name
        self.config = kwargs
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a single response from the model.
        
        Args:
            prompt: Input prompt text
            temperature: Sampling temperature (0.0 = deterministic, higher = more random)
            max_tokens: Maximum tokens to generate (None = model default)
            **kwargs: Additional generation parameters
        
        Returns:
            Generated response text
        """
        pass
    
    @abstractmethod
    def generate_batch(
        self,
        prompts: List[str],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """
        Generate responses for multiple prompts (may be batched for efficiency).
        
        Args:
            prompts: List of input prompt texts
            temperature: Sampling temperature
            max_tokens: Maximum tokens per response
            **kwargs: Additional generation parameters
        
        Returns:
            List of generated response texts (same order as prompts)
        """
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name})"
