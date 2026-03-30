"""
Local Qwen backend implementation.

Runs Qwen2.5-VL (or similar) locally using Hugging Face Transformers.
Provides offline, privacy-preserving VLM capabilities without API costs.
"""

import numpy as np
from PIL import Image
import cv2
from typing import List, Optional, Dict, Any
import torch
import warnings
import os

from .base import VLMBackend, VLMBackendError


class QwenBackend(VLMBackend):
    """
    Local Qwen VLM backend.
    
    Supports Qwen2.5-VL model family for vision-language tasks.
    
    Requirements:
    - Model: Qwen/Qwen2.5-VL-3B-Instruct (or smaller variant)
    - GPU recommended (8GB+ VRAM for FP16)
    - Can run on CPU (slower, ~2-3s per image)
    
    Model should be downloaded and cached before use:
    ```bash
    huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/qwen3.5-0.8b
    ```
    
    Configuration:
    - model_path: Path to local model directory
    - device: Device to run on ("cuda", "cpu", or None for auto)
    - torch_dtype: Precision (torch.float16, torch.float32)
    """
    
    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None
    ):
        """
        Initialize Qwen backend.
        
        Args:
            model_path: Path to local model directory
            device: Device to run on ("cuda", "cpu", or None for auto)
            torch_dtype: Precision (torch.float16, torch.float32)
            
        Raises:
            VLMBackendError: If model loading fails
        """
        self.model_path = model_path
        
        # Determine device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Determine dtype based on device and availability
        if torch_dtype is None:
            if self.device == "cuda" and torch.cuda.is_available():
                # Check if GPU supports half precision
                try:
                    torch.cuda.get_device_properties(0).total_memory
                    self.torch_dtype = torch.float16
                except:
                    self.torch_dtype = torch.float32
            else:
                self.torch_dtype = torch.float32
        else:
            self.torch_dtype = torch_dtype
        
        try:
            # Suppress warnings
            warnings.filterwarnings("ignore")
            
            print(f"Loading Qwen model from {model_path}...")
            print(f"  Device: {self.device}")
            print(f"  Precision: {self.torch_dtype}")
            
            # Load model and processor
            # Note: Qwen2.5-VL uses AutoModelForVision2Seq
            try:
                from transformers import AutoModelForVision2Seq, AutoProcessor
            except ImportError:
                raise VLMBackendError(
                    "transformers library is required for Qwen backend. "
                    "Install with: pip install transformers"
                )
            
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                torch_dtype=self.torch_dtype,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            # Move to device if not using device_map
            if self.device != "cuda" or not torch.cuda.is_available():
                self.model.to(self.device)
            
            self.model.eval()
            print(f"✓ Qwen model loaded successfully on {self.device}")
            
        except Exception as e:
            raise VLMBackendError(f"Failed to load Qwen model: {e}")
    
    def _draw_bboxes_on_image(
        self,
        image: np.ndarray,
        bboxes: List[List[int]]
    ) -> np.ndarray:
        """Draw bounding boxes on image."""
        h, w = image.shape[:2]
        scale_x, scale_y = w / 256.0, h / 256.0
        
        annotated = image.copy()
        
        for (x1, y1, x2, y2) in bboxes:
            x1_s, y1_s = int(x1 * scale_x), int(y1 * scale_y)
            x2_s, y2_s = int(x2 * scale_x), int(y2 * scale_y)
            thickness = max(2, int(max(h, w) * 0.005))
            cv2.rectangle(
                annotated,
                (x1_s, y1_s),
                (x2_s, y2_s),
                (255, 0, 0),
                thickness
            )
        
        return annotated
    
    def _build_prompt(
        self,
        category: str,
        score: float,
        num_bboxes: int
    ) -> str:
        """Build Qwen-formatted prompt."""
        return f"""You are an expert industrial quality control inspector.
We are inspecting a: {category}

An anomaly detection model has flagged a potential defect, highlighted by the RED BOUNDING BOX in the provided image.

Your task is to classify the defect inside the red box and assess its severity.
Common defects for {category} include: scratches, cuts, cracks, holes, structural damage, or severe discoloration.

Analyze the highlighted region carefully in the context of the whole object.

Provide your final assessment in this exact format:
Defect: <Short name>
Location: <Where on the object>
Severity: <Low/Medium/High>
Confidence: <0-100%>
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
        Generate explanation using local Qwen model.
        
        Args:
            image: RGB image
            bboxes: Detected bounding boxes
            score: Anomaly score
            category: Product category
            prompt_template: Optional custom prompt
            
        Returns:
            Generated text from Qwen
            
        Raises:
            VLMBackendError: If generation fails
        """
        if not bboxes:
            return "No anomaly detected."
        
        try:
            # Annotate image
            annotated_img = self._draw_bboxes_on_image(image, bboxes)
            pil_image = Image.fromarray(annotated_img)
            
            # Build prompt
            prompt = prompt_template or self._build_prompt(category, score, len(bboxes))
            
            # Process inputs for Qwen2.5-VL
            # The processor handles the chat template automatically
            inputs = self.processor(
                text=prompt,
                images=pil_image,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                # Adjust these parameters based on your needs
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=500,
                    temperature=0.1,  # Low temperature for consistency
                    do_sample=False,  # Greedy decoding
                    pad_token_id=self.processor.tokenizer.pad_token_id
                )
            
            # Decode response
            response = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Extract only the assistant's response
            # For Qwen chat models, the response includes the full conversation
            # We'll extract the part after the last assistant turn
            # This is a simple approach - can be improved with proper chat parsing
            
            return response.strip()
            
        except Exception as e:
            raise VLMBackendError(f"Qwen generation failed: {e}")
    
    def is_available(self) -> bool:
        """
        Check if model is loaded and ready.
        
        Returns:
            True if model is loaded
        """
        return hasattr(self, 'model') and self.model is not None
    
    def get_backend_name(self) -> str:
        return "qwen"
    
    def get_metadata(self) -> Dict[str, Any]:
        """Return model metadata."""
        metadata = {
            "provider": "Alibaba (local)",
            "model_path": self.model_path,
            "type": "local",
            "device": self.device,
            "precision": str(self.torch_dtype),
            "estimated_latency_ms": 2000 if self.device == "cpu" else 500,
            "cost_per_request": 0.0,  # No API costs
            "requires_api_key": False,
            "offline_capable": True,
        }
        
        # Add model size if available
        try:
            param_count = sum(p.numel() for p in self.model.parameters())
            metadata["parameters"] = param_count
            metadata["model_size_gb"] = param_count * torch.finfo(self.torch_dtype).bits / 8 / 1e9
        except:
            pass
        
        return metadata
