"""
VLM Backend Factory Module

Provides a simple factory interface to create VLM backends
based on configuration or runtime parameters.

Usage:
    from core.vlm import create_vlm_backend, get_available_backends
    
    # Create backend from config
    backend = create_vlm_backend()
    
    # Create specific backend
    backend = create_vlm_backend("gemini", api_key="your_key")
    
    # Check available backends
    available = get_available_backends()
"""

from typing import Dict, Any, Optional
import os

from .base import VLMBackend, VLMBackendError
from .gemini_backend import GeminiBackend
from .mock_backend import MockBackend

# Import QwenBackend lazily to avoid requiring torch unless needed
def _load_qwen_backend():
    """Lazy import of QwenBackend to avoid torch dependency."""
    try:
        from .qwen_backend import QwenBackend
        return QwenBackend
    except ImportError as e:
        # Torch not available or other import error
        raise ImportError(f"QwenBackend requires torch: {e}")

# Import settings (with fallback for circular imports)
try:
    from config import settings
except ImportError:
    # During initial setup, config might not be fully initialized
    settings = None


def create_vlm_backend(
    backend_type: Optional[str] = None,
    **kwargs
) -> VLMBackend:
    """
    Factory function to create a VLM backend instance.
    
    Args:
        backend_type: Backend identifier ("gemini", "qwen", "mock")
                     If None, uses settings.vlm_backend or defaults to "mock"
        **kwargs: Additional backend-specific parameters
                 - For gemini: api_key, model, timeout, max_retries
                 - For qwen: model_path, device, torch_dtype
                 - For mock: delay_ms
    
    Returns:
        Initialized VLMBackend instance
    
    Raises:
        ValueError: If backend_type is unknown
        VLMBackendError: If initialization fails
        ImportError: If required dependencies are missing
    """
    # Determine backend type from config if not provided
    if backend_type is None:
        if settings:
            backend_type = settings.vlm_backend
        else:
            # Default to mock for safety
            backend_type = "mock"
    
    backend_type = backend_type.lower().strip()
    
    if backend_type == "gemini":
        # Get API key from kwargs, settings, or environment
        api_key = kwargs.get("api_key")
        if not api_key and settings:
            api_key = settings.gemini_api_key
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY")
        
        if not api_key:
            raise VLMBackendError(
                "GEMINI_API_KEY required for Gemini backend. "
                "Set it in .env, environment, or pass api_key parameter."
            )
        
        return GeminiBackend(
            api_key=api_key,
            model=kwargs.get("model", settings.gemini_model if settings else "gemini-flash-lite-latest"),
            timeout=kwargs.get("timeout", settings.vlm_timeout if settings else 30),
            max_retries=kwargs.get("max_retries", settings.vlm_max_retries if settings else 3)
        )
    
    elif backend_type == "qwen":
        model_path = kwargs.get("model_path")
        if not model_path and settings:
            model_path = settings.qwen_model_path
        if not model_path:
            raise VLMBackendError(
                "QWEN_MODEL_PATH required for Qwen backend. "
                "Set it in .env, config, or pass model_path parameter."
            )
        
        try:
            QwenBackend = _load_qwen_backend()
        except ImportError as e:
            raise VLMBackendError(f"Qwen backend dependencies not available: {e}")
        
        return QwenBackend(
            model_path=model_path,
            device=kwargs.get("device"),
            torch_dtype=kwargs.get("torch_dtype")
        )
    
    elif backend_type == "mock":
        return MockBackend(
            delay_ms=kwargs.get("delay_ms", 10)
        )
    
    else:
        available = ["gemini", "qwen", "mock"]
        raise ValueError(
            f"Unknown VLM backend: {backend_type}. "
            f"Available backends: {', '.join(available)}"
        )


def get_available_backends() -> Dict[str, Dict[str, Any]]:
    """
    List all available backends with their status.
    
    Returns:
        Dictionary mapping backend name to status:
        {
            "gemini": {
                "available": bool,
                "reason": str,
                "healthy": bool,
                "metadata": dict
            },
            "qwen": {...},
            "mock": {...}
        }
    """
    result = {}
    
    # Test each backend
    for backend_name in ["gemini", "qwen", "mock"]:
        try:
            backend = create_vlm_backend(backend_name)
            available = backend.is_available()
            metadata = backend.get_metadata()
            
            result[backend_name] = {
                "available": available,
                "reason": "OK" if available else "Backend initialized but not healthy",
                "metadata": metadata
            }
            
            # Perform health check for non-mock backends
            if backend_name != "mock":
                health = backend.health_check()
                result[backend_name]["healthy"] = health["healthy"]
                if not health["healthy"]:
                    result[backend_name]["reason"] = health["error"]
        
        except Exception as e:
            result[backend_name] = {
                "available": False,
                "reason": str(e),
                "metadata": {}
            }
    
    return result


def create_backend_with_fallback(
    primary: str,
    fallback: str = "mock",
    **kwargs
) -> VLMBackend:
    """
    Create a backend with automatic fallback.
    
    Args:
        primary: Primary backend to try
        fallback: Fallback backend if primary fails
        **kwargs: Parameters for backend creation
    
    Returns:
        Initialized backend (primary if available, else fallback)
    
    Raises:
        VLMBackendError: If both primary and fallback fail
    
    Example:
        >>> # Try Gemini first, fallback to mock
        >>> backend = create_backend_with_fallback("gemini", "mock", api_key="your_key")
    """
    try:
        backend = create_vlm_backend(primary, **kwargs)
        if backend.is_available():
            return backend
        else:
            print(f"[WARN] Primary backend '{primary}' not available, falling back to '{fallback}'")
    except Exception as e:
        print(f"[WARN] Failed to create primary backend '{primary}': {e}")
        print(f"       Falling back to '{fallback}'")
    
    # Try fallback
    try:
        backend = create_vlm_backend(fallback, **kwargs)
        if backend.is_available():
            return backend
        else:
            raise VLMBackendError(f"Fallback backend '{fallback}' not available")
    except Exception as e:
        raise VLMBackendError(
            f"Both primary ('{primary}') and fallback ('{fallback}') backends failed.\n"
            f"Primary error: {e if 'primary' in locals() else 'N/A'}\n"
            f"Fallback error: {e}"
        )


# Convenience re-exports
__all__ = [
    'VLMBackend',
    'VLMBackendError',
    'VLMBackendNotAvailableError',
    'VLMBackendConfigurationError',
    'GeminiBackend',
    'QwenBackend',
    'MockBackend',
    'create_vlm_backend',
    'get_available_backends',
    'create_backend_with_fallback',
]
