"""
Gemini API backend implementation.

Uses Google's Gemini Vision API for generating anomaly explanations.
Supports multiple Gemini model variants with configurable parameters.
"""

import numpy as np
from PIL import Image
import cv2
from typing import List, Optional, Dict, Any
from google import genai
from google.genai import types
import os

from .base import VLMBackend, VLMBackendError


class GeminiBackend(VLMBackend):
    """
    Gemini API backend with configurable model selection.
    
    Supports:
    - gemini-flash-lite-latest (fast, cost-effective)
    - gemini-flash-2.0-latest (balanced)
    - gemini-2.5-pro-latest (highest quality)
    
    Configuration:
    - api_key: Gemini API key (from .env or parameter)
    - model: Model name to use
    - timeout: Request timeout in seconds
    - max_retries: Maximum retry attempts on failure
    """
    
    # Default prompts for different categories (can be customized)
    DEFAULT_PROMPTS = {
        "bottle": "Analyze this bottle for defects...",
        # More category-specific prompts can be added
    }
    
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-flash-lite-latest",
        timeout: int = 30,
        max_retries: int = 3
    ):
        """
        Initialize Gemini backend.
        
        Args:
            api_key: Gemini API key
            model: Model name from Gemini model list
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
            
        Raises:
            ValueError: If API key is missing
            VLMBackendError: If client initialization fails
        """
        if not api_key:
            raise ValueError("Gemini API key is required")
        
        self.api_key = api_key
        self.model_name = model
        self.timeout = timeout
        self.max_retries = max_retries
        
        try:
            self.client = genai.Client(api_key=api_key)
            # Configure safety settings to be permissive for industrial use
            self.safety_settings = [
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_NONE"
                )
            ]
        except Exception as e:
            raise VLMBackendError(f"Failed to initialize Gemini client: {e}")
    
    def _draw_bboxes_on_image(
        self,
        image: np.ndarray,
        bboxes: List[List[int]]
    ) -> np.ndarray:
        """
        Draw red bounding boxes on the image.
        
        Args:
            image: RGB image
            bboxes: List of [x1, y1, x2, y2] in 256x256 scale
            
        Returns:
            Annotated image with bounding boxes
        """
        h, w = image.shape[:2]
        scale_x, scale_y = w / 256.0, h / 256.0
        
        annotated = image.copy()
        
        for (x1, y1, x2, y2) in bboxes:
            x1_s, y1_s = int(x1 * scale_x), int(y1 * scale_y)
            x2_s, y2_s = int(x2 * scale_x), int(y2 * scale_y)
            
            # Dynamic thickness based on image size
            thickness = max(2, int(max(h, w) * 0.005))
            cv2.rectangle(
                annotated,
                (x1_s, y1_s),
                (x2_s, y2_s),
                (255, 0, 0),  # Red in RGB
                thickness
            )
        
        return annotated
    
    def _build_prompt(
        self,
        category: str,
        score: float,
        num_bboxes: int,
        custom_template: Optional[str] = None
    ) -> str:
        """
        Construct the prompt for Gemini.
        
        Args:
            category: MVTec category
            score: Anomaly score
            num_bboxes: Number of detected regions
            custom_template: Override default prompt
            
        Returns:
            Formatted prompt string
        """
        if custom_template:
            return custom_template
        
        # Determine severity based on score
        if score < 0.6:
            severity = "Low"
        elif score < 0.8:
            severity = "Medium"
        else:
            severity = "High"
        
        return f"""
You are an expert industrial quality control inspector.
We are inspecting a: {category}

An anomaly detection model has flagged a potential defect, highlighted by the RED BOUNDING BOX in the provided image.

Your task is to classify the defect inside the red box and assess its severity.
Common defects for {category} include: scratches, cuts, cracks, holes, structural damage, or severe discoloration.

Analyze the highlighted region carefully in the context of the whole object.

Only Provide your final assessment strictly in this format:
Defect: <Short name, e.g., Deep Scratch, Surface Cut, Crack, Contamination, Colouration>
Location: <Where is it on the object?>
Severity: <Low/Medium/High>
Confidence: <How confident are you? 0-100%>
"""
    
    def generate_explanation(
        self,
        image: np.ndarray,
        bboxes: List[List[int]],
        score: float,
        category: str,
        prompt_template: Optional[str] = None
    ) -> str:
        """
        Generate explanation using Gemini API.
        
        Args:
            image: RGB image
            bboxes: Detected bounding boxes
            score: Anomaly score
            category: Product category
            prompt_template: Optional custom prompt
            
        Returns:
            Explanation text from Gemini
            
        Raises:
            VLMBackendError: If API call fails
        """
        if not bboxes:
            return "No anomaly detected."
        
        try:
            # Annotate image with bounding boxes
            annotated_img = self._draw_bboxes_on_image(image, bboxes)
            pil_image = Image.fromarray(annotated_img)
            
            # Build prompt
            prompt = self._build_prompt(category, score, len(bboxes), prompt_template)
            
            # Make API request with retry logic
            try:
                from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
            except ImportError:
                # If tenacity is not installed, use simple retry
                def retry(*args, **kwargs):
                    def decorator(func):
                        return func
                    return decorator
                
                @retry
                def _call_api():
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=[prompt, pil_image],
                        config=types.GenerateContentConfig(
                            temperature=0.1,  # Low temperature for consistent output
                            max_output_tokens=500,
                            safety_settings=self.safety_settings
                        )
                    )
                    return response.text
            else:
                @retry(
                    stop=stop_after_attempt(self.max_retries),
                    wait=wait_exponential(multiplier=1, min=4, max=10),
                    retry=retry_if_exception_type((Exception,))
                )
                def _call_api():
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=[prompt, pil_image],
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            max_output_tokens=500,
                            safety_settings=self.safety_settings
                        )
                    )
                    return response.text
            
            return _call_api()
            
        except Exception as e:
            raise VLMBackendError(f"Gemini API call failed: {e}")
    
    def is_available(self) -> bool:
        """
        Check if Gemini API is accessible.
        
        Returns:
            True if API key is set and client initialized
        """
        try:
            # Simple test: list models (lightweight call)
            _ = self.client.models.list()
            return True
        except Exception:
            return False
    
    def get_backend_name(self) -> str:
        return "gemini"
    
    def get_metadata(self) -> Dict[str, Any]:
        return {
            "provider": "Google",
            "model": self.model_name,
            "type": "cloud_api",
            "estimated_latency_ms": 1000,  # Typical API latency
            "cost_per_request": 0.0001,  # Approximate cost (varies by model)
            "requires_api_key": True,
            "offline_capable": False,
        }
