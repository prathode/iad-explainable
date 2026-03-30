"""
Mock VLM backend for testing and development.

Returns deterministic responses without API calls or model inference.
Perfect for unit tests, CI/CD, development without API keys, and demos.
"""

import numpy as np
from typing import List, Optional, Dict, Any
from datetime import datetime

from .base import VLMBackend, VLMBackendError


class MockBackend(VLMBackend):
    """
    Mock backend that returns predictable, deterministic responses.
    
    Use cases:
    - Unit testing without API costs
    - Development without API keys
    - Performance testing (no network latency)
    - Demo/example scenarios
    - Integration testing with fallback logic
    
    The responses are based on input parameters to provide some variation.
    """
    
    def __init__(self, delay_ms: float = 10):
        """
        Initialize mock backend.
        
        Args:
            delay_ms: Simulated processing time in milliseconds (for realistic timing)
        """
        self.delay_ms = delay_ms
        self.call_count = 0
        self.start_time = datetime.now()
    
    def generate_explanation(
        self,
        image: np.ndarray,
        bboxes: List[List[int]],
        score: float,
        category: str,
        prompt_template: Optional[str] = None
    ) -> str:
        """
        Generate mock explanation.
        
        Returns:
            Deterministic response based on inputs
        """
        import time
        time.sleep(self.delay_ms / 1000.0)
        
        self.call_count += 1
        
        if not bboxes:
            return "No anomaly detected."
        
        # Determine severity based on score
        if score < 0.6:
            severity = "Low"
            defect_type = "Minor Surface Imperfection"
        elif score < 0.8:
            severity = "Medium"
            defect_type = "Surface Scratch"
        else:
            severity = "High"
            defect_type = "Deep Scratch or Crack"
        
        # Generate location based on first bbox
        x1, y1, x2, y2 = bboxes[0]
        h, w = image.shape[:2]
        center_x = (x1 + x2) / 2 / 256.0
        center_y = (y1 + y2) / 2 / 256.0
        
        if center_x < 0.33:
            location = "left side"
        elif center_x < 0.66:
            location = "center"
        else:
            location = "right side"
        
        if center_y < 0.33:
            location += " (top)"
        elif center_y < 0.66:
            location += " (middle)"
        else:
            location += " (bottom)"
        
        confidence = min(score * 100 + 15, 99.9)
        
        return f"""[MOCK RESPONSE #{self.call_count}]
Defect: {defect_type}
Location: {location} of the {category}
Severity: {severity}
Confidence: {confidence:.1f}%

Note: This is a mock explanation for testing purposes.
Replace VLM_BACKEND=gemini or qwen for real explanations.
"""
    
    def is_available(self) -> bool:
        """Always available."""
        return True
    
    def get_backend_name(self) -> str:
        return "mock"
    
    def get_metadata(self) -> Dict[str, Any]:
        return {
            "provider": "Mock (testing)",
            "type": "mock",
            "estimated_latency_ms": self.delay_ms,
            "cost_per_request": 0.0,
            "requires_api_key": False,
            "offline_capable": True,
            "call_count": self.call_count,
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
        }
    
    def reset_call_count(self):
        """Reset the call counter (useful for tests)."""
        self.call_count = 0
        self.start_time = datetime.now()
