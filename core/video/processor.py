"""
Process individual frames through the anomaly detection pipeline.
Integrates with existing inference and postprocessing modules.
"""

import numpy as np
import cv2
from typing import Tuple, List, Optional
from dataclasses import dataclass

from config import settings


@dataclass
class ProcessingResult:
    """Results from processing a single frame."""
    frame_number: int
    timestamp: float
    heatmap: np.ndarray
    mask: np.ndarray
    bboxes: List[List[int]]
    score: float
    is_anomaly: bool
    processing_time_ms: float
    error: Optional[str] = None


class FrameProcessor:
    """
    Process individual frames through the anomaly detection pipeline.
    
    Reuses existing modules:
    - run_inference() for model inference
    - postprocess() for mask generation
    """
    
    def __init__(self, model, model_name: str, category: str):
        """
        Initialize frame processor.
        
        Args:
            model: Loaded anomaly detection model
            model_name: Name of the model ("patchcore" or "efficientad")
            category: MVTec AD category
        """
        self.model = model
        self.model_name = model_name
        self.category = category
        self.image_size = settings.image_size
    
    def process(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float
    ) -> ProcessingResult:
        """
        Process a single frame.
        
        Args:
            frame: Input frame in RGB format (H, W, 3)
            frame_number: Frame index in video
            timestamp: Frame timestamp in seconds
            
        Returns:
            ProcessingResult with all outputs
        """
        import time
        from core.inference import run_inference
        from core.postprocess import postprocess
        
        try:
            start_time = time.time()
            
            # Run inference
            heatmap, pred_mask_raw, score = run_inference(
                self.model, frame, self.model_name, self.category
            )
            
            # Determine if anomaly using settings
            threshold = settings.get_threshold(self.model_name, self.category)
            is_anomaly = score > threshold
            
            # Postprocess
            img_resized = cv2.resize(frame, (self.image_size, self.image_size))
            final_mask, bboxes, heatmap_vis = postprocess(
                heatmap, img_resized, self.model_name, is_anomaly
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return ProcessingResult(
                frame_number=frame_number,
                timestamp=timestamp,
                heatmap=heatmap_vis,
                mask=final_mask,
                bboxes=bboxes,
                score=float(score),
                is_anomaly=is_anomaly,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            return ProcessingResult(
                frame_number=frame_number,
                timestamp=timestamp,
                heatmap=np.zeros((self.image_size, self.image_size)),
                mask=np.zeros((self.image_size, self.image_size), dtype=np.uint8),
                bboxes=[],
                score=0.0,
                is_anomaly=False,
                processing_time_ms=0.0,
                error=str(e)
            )
