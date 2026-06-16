"""
Rate limiting and concurrency control for API calls.

Implements:
- Semaphore-based concurrency limiting
- Token bucket rate limiting
- Thread-safe rate limiting for Together.ai API calls

Safe defaults for Together.ai:
- MAX_CONCURRENT_REQUESTS = 5
- MAX_REQUESTS_PER_SECOND = 2
"""

import time
import threading
from typing import Callable, Any, Optional
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Thread-safe rate limiter using token bucket algorithm.
    
    Ensures requests don't exceed a maximum rate per second.
    """
    
    def __init__(self, max_requests_per_second: float = 2.0):
        """
        Initialize rate limiter.
        
        Args:
            max_requests_per_second: Maximum requests per second (default: 2.0)
        """
        self.max_requests_per_second = max_requests_per_second
        self.min_interval = 1.0 / max_requests_per_second if max_requests_per_second > 0 else 0
        self._last_call_time = 0.0
        self._lock = threading.Lock()
    
    def wait_if_needed(self):
        """
        Block until it's safe to make another request.
        
        This ensures we don't exceed the rate limit.
        """
        with self._lock:
            now = time.time()
            time_since_last_call = now - self._last_call_time
            
            if time_since_last_call < self.min_interval:
                wait_time = self.min_interval - time_since_last_call
                time.sleep(wait_time)
                now = time.time()  # Update after sleep
            
            self._last_call_time = now


class ConcurrencyLimiter:
    """
    Thread-safe concurrency limiter using semaphore.
    
    Ensures no more than N requests are in-flight at once.
    """
    
    def __init__(self, max_concurrent: int = 5):
        """
        Initialize concurrency limiter.
        
        Args:
            max_concurrent: Maximum concurrent requests (default: 5)
        """
        self.semaphore = threading.Semaphore(max_concurrent)
        self.max_concurrent = max_concurrent
    
    def acquire(self):
        """Acquire a permit (blocks if at max concurrency)."""
        self.semaphore.acquire()
    
    def release(self):
        """Release a permit."""
        self.semaphore.release()
    
    def __enter__(self):
        """Context manager entry."""
        self.acquire()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


class RateLimitedExecutor:
    """
    Combined rate limiter and concurrency limiter.
    
    This is the main interface for making rate-limited API calls.
    """
    
    def __init__(
        self,
        max_concurrent_requests: int = 5,
        max_requests_per_second: float = 2.0,
    ):
        """
        Initialize rate-limited executor.
        
        Args:
            max_concurrent_requests: Maximum concurrent requests (default: 5)
            max_requests_per_second: Maximum requests per second (default: 2.0)
        """
        self.concurrency_limiter = ConcurrencyLimiter(max_concurrent_requests)
        self.rate_limiter = RateLimiter(max_requests_per_second)
        self.max_concurrent = max_concurrent_requests
        self.max_per_second = max_requests_per_second
    
    def execute(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute a function with rate limiting and concurrency control.
        
        Args:
            func: Function to execute
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func
        
        Returns:
            Result of func(*args, **kwargs)
        """
        # First, wait for rate limit
        self.rate_limiter.wait_if_needed()
        
        # Then, acquire concurrency permit
        with self.concurrency_limiter:
            # Execute the function
            return func(*args, **kwargs)


# Global rate limiter instance (shared across all Together.ai calls)
_global_rate_limiter: Optional[RateLimitedExecutor] = None
_global_rate_limiter_lock = threading.Lock()


def get_global_rate_limiter(
    max_concurrent_requests: int = 5,
    max_requests_per_second: float = 2.0,
) -> RateLimitedExecutor:
    """
    Get or create the global rate limiter instance.
    
    This ensures all Together.ai API calls share the same rate limits.
    
    Args:
        max_concurrent_requests: Maximum concurrent requests (default: 5)
        max_requests_per_second: Maximum requests per second (default: 2.0)
    
    Returns:
        Global RateLimitedExecutor instance
    """
    global _global_rate_limiter
    
    with _global_rate_limiter_lock:
        if _global_rate_limiter is None:
            _global_rate_limiter = RateLimitedExecutor(
                max_concurrent_requests=max_concurrent_requests,
                max_requests_per_second=max_requests_per_second,
            )
            logger.info(
                f"Initialized global rate limiter: "
                f"max_concurrent={max_concurrent_requests}, "
                f"max_per_second={max_requests_per_second}"
            )
        return _global_rate_limiter


def reset_global_rate_limiter():
    """Reset the global rate limiter (useful for testing)."""
    global _global_rate_limiter
    with _global_rate_limiter_lock:
        _global_rate_limiter = None

