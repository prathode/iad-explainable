"""
Explainability module using pluggable VLM backends.

This module provides a unified interface for generating explanations
using different VLM backends (Gemini, Qwen, Mock) via the factory pattern.
"""

import numpy as np
from typing import List, Optional

from config import settings
from core.vlm import create_vlm_backend, VLMBackend, VLMBackendError


# Global VLM backend instance (lazy initialization)
_vlm_backend: Optional[VLMBackend] = None


def init_vlm_client(backend_type: Optional[str] = None, **kwargs) -> VLMBackend:
    """
    Initialize VLM backend based on configuration.
    
    Args:
        backend_type: Override backend type (default from settings.vlm_backend)
        **kwargs: Additional backend parameters (api_key, model_path, etc.)
        
    Returns:
        Initialized VLM backend
        
    Raises:
        VLMBackendError: If initialization fails
    """
    global _vlm_backend
    
    if _vlm_backend is None:
        try:
            _vlm_backend = create_vlm_backend(
                backend_type or settings.vlm_backend,
                **kwargs
            )
        except Exception as e:
            raise VLMBackendError(f"Failed to initialize VLM backend: {e}")
    
    return _vlm_backend


def get_explanation(
    original_image: np.ndarray,
    bboxes: List[List[int]],
    score: float,
    category: str,
    vlm_client: Optional[VLMBackend] = None
) -> str:
    """
    Generate an explanation for the detected anomaly.
    
    Args:
        original_image: Original input image in RGB format
        bboxes: List of bounding boxes [x1, y1, x2, y2] in 256x256 scale
        score: Anomaly score
        category: MVTec AD category
        vlm_client: Optional pre-initialized VLM backend
                    If None, uses global initialized client
        
    Returns:
        Explanation text from the VLM backend
    """
    if vlm_client is None:
        vlm_client = _vlm_backend
    
    if vlm_client is None:
        return "VLM client not initialized. Call init_vlm_client() first."
    
    try:
        return vlm_client.generate_explanation(
            image=original_image,
            bboxes=bboxes,
            score=score,
            category=category
        )
    except VLMBackendError as e:
        return f"Failed to generate explanation: {str(e)}"
    except Exception as e:
        return f"Unexpected error: {str(e)}"


def get_available_backends_info() -> dict:
    """Get information about all available backends."""
    from core.vlm import get_available_backends
    return get_available_backends()


def reset_vlm_client():
    """Reset the global VLM client (useful for testing)."""
    global _vlm_backend
    _vlm_backend = None
