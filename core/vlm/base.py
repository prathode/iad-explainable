"""
Abstract base class defining the VLM backend contract.

All VLM backends must implement this interface to ensure pluggability
and consistent behavior across different vision-language models.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import numpy as np


class VLMBackend(ABC):
    """
    Abstract base class for all VLM backends.
    
    This defines the standard interface that all VLM implementations must follow.
    """
    
    @abstractmethod
    def generate_explanation(
        self,
        image: np.ndarray,
        bboxes: List[List[int]],
        score: float,
        category: str,
        prompt_template: Optional[str] = None
    ) -> str:
        """
        Generate a human-readable explanation for an anomaly.
        
        Args:
            image: Original image in RGB format (H, W, 3)
            bboxes: List of bounding boxes [[x1, y1, x2, y2], ...] in 256x256 scale
            score: Anomaly score (0-1)
            category: MVTec AD category name
            prompt_template: Optional custom prompt to override default
            
        Returns:
            Explanation text (markdown supported)
            
        Raises:
            VLMBackendError: If generation fails
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the backend is available and ready to use.
        
        Returns:
            True if backend can accept requests, False otherwise
        """
        pass
    
    @abstractmethod
    def get_backend_name(self) -> str:
        """
        Return the unique identifier for this backend.
        
        Returns:
            Backend name (e.g., "gemini", "qwen", "mock")
        """
        pass
    
    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """
        Return backend metadata for diagnostics and monitoring.
        
        Returns:
            Dictionary with keys like:
            - model_name: str
            - version: str
            - provider: str
            - estimated_latency_ms: float
            - cost_per_request: float
            - requires_api_key: bool
            - offline_capable: bool
        """
        pass
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check and return status.
        Can be overridden by subclasses for custom checks.
        Default implementation performs a simple test generation.
        
        Returns:
            Dictionary with health status:
            {
                "healthy": bool,
                "latency_ms": float or None,
                "error": str or None
            }
        """
        try:
            import time
            
            # Create a minimal test case
            dummy_image = np.zeros((256, 256, 3), dtype=np.uint8)
            dummy_bboxes: List[List[int]] = []
            dummy_score = 0.5
            
            start = time.time()
            _ = self.generate_explanation(
                dummy_image, dummy_bboxes, dummy_score, "test"
            )
            latency = (time.time() - start) * 1000
            
            return {
                "healthy": True,
                "latency_ms": latency,
                "error": None
            }
        except Exception as e:
            return {
                "healthy": False,
                "latency_ms": None,
                "error": str(e)
            }


class VLMBackendError(Exception):
    """Base exception for VLM backend errors."""
    pass


class VLMBackendNotAvailableError(VLMBackendError):
    """Raised when a backend is not available or unhealthy."""
    pass


class VLMBackendConfigurationError(VLMBackendError):
    """Raised when backend configuration is invalid."""
    pass
