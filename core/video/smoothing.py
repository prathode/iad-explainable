"""
Temporal smoothing for anomaly scores across video frames.
Reduces false positives by considering temporal consistency.
"""

import numpy as np
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class SmoothedResult:
    """Smoothed result for a frame."""
    frame_number: int
    original_score: float
    smoothed_score: float
    is_anomaly: bool
    smoothed_is_anomaly: bool
    confidence: float  # 0-1, higher = more confident in anomaly detection
    processing_time_ms: float = 0.0  # Processing time for this frame


class TemporalSmoother:
    """
    Apply temporal smoothing to anomaly detection results.
    
    Algorithms:
    - Moving average: Simple average over window
    - Exponential moving average (EMA): Weighted average with decay
    - Median filter: Robust to outliers
    - Savitzky-Golay: Smoothing while preserving features
    
    Reduces flickering false positives while maintaining sensitivity
    to actual anomalies.
    """
    
    def __init__(
        self,
        window_size: int = 5,
        method: str = "ema",
        alpha: float = 0.3,
        threshold: float = 0.5
    ):
        """
        Initialize temporal smoother.
        
        Args:
            window_size: Size of moving window (for moving avg/median)
            method: Smoothing method ("ema", "moving_avg", "median")
            alpha: Smoothing factor for EMA (0-1, lower = smoother)
            threshold: Threshold for smoothed anomaly detection
        """
        self.window_size = window_size
        self.method = method
        self.alpha = alpha
        self.threshold = threshold
        
        # History buffer
        self.scores: List[float] = []
        self.smoothed_scores: List[float] = []
    
    def smooth(self, score: float, processing_time_ms: float = 0.0) -> SmoothedResult:
        """
        Apply smoothing to a new score.
        
        Args:
            score: Current frame's anomaly score
            processing_time_ms: Processing time for this frame (optional)
            
        Returns:
            SmoothedResult with original and smoothed values
        """
        frame_number = len(self.scores)
        
        # Add to history
        self.scores.append(score)
        
        # Compute smoothed score based on method
        if self.method == "ema":
            if not self.smoothed_scores:
                smoothed = score
            else:
                smoothed = self.alpha * score + (1 - self.alpha) * self.smoothed_scores[-1]
            self.smoothed_scores.append(smoothed)
            
        elif self.method == "moving_avg":
            window = self.scores[-self.window_size:]
            smoothed = float(np.mean(window))
            self.smoothed_scores.append(smoothed)
            
        elif self.method == "median":
            window = self.scores[-self.window_size:]
            smoothed = float(np.median(window))
            self.smoothed_scores.append(smoothed)
            
        else:
            raise ValueError(f"Unknown smoothing method: {self.method}")
        
        # Determine anomaly status
        is_anomaly_original = score > self.threshold
        is_anomaly_smoothed = smoothed > self.threshold
        
        # Compute confidence based on consistency
        if len(self.scores) >= 3:
            recent = self.smoothed_scores[-3:]
            confidence = float(np.std(recent) < 0.1)  # Low variance = high confidence
        else:
            confidence = 0.5
        
        return SmoothedResult(
            frame_number=frame_number,
            original_score=score,
            smoothed_score=smoothed,
            is_anomaly=is_anomaly_original,
            smoothed_is_anomaly=is_anomaly_smoothed,
            confidence=confidence,
            processing_time_ms=processing_time_ms
        )
    
    def reset(self):
        """Clear history buffer."""
        self.scores.clear()
        self.smoothed_scores.clear()
    
    def get_history(self) -> dict:
        """Get full smoothing history for analysis."""
        return {
            "original": self.scores.copy(),
            "smoothed": self.smoothed_scores.copy(),
            "method": self.method,
            "window_size": self.window_size,
            "alpha": self.alpha
        }


class MultiThresholdSmoother:
    """
    Advanced smoother with adaptive thresholds based on temporal context.
    
    Uses hysteresis to prevent rapid on/off switching:
    - Rising edge requires higher threshold to trigger
    - Falling edge uses lower threshold to clear
    """
    
    def __init__(
        self,
        window_size: int = 5,
        alpha: float = 0.3,
        high_threshold: float = 0.6,
        low_threshold: float = 0.4,
        min_anomaly_frames: int = 2
    ):
        """
        Initialize multi-threshold smoother.
        
        Args:
            window_size: Smoothing window
            alpha: EMA factor
            high_threshold: Threshold to enter anomaly state
            low_threshold: Threshold to exit anomaly state
            min_anomaly_frames: Minimum consecutive anomaly frames
        """
        self.window_size = window_size
        self.alpha = alpha
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.min_anomaly_frames = min_anomaly_frames
        
        self.smoother = TemporalSmoother(window_size, "ema", alpha)
        self.consecutive_anomaly = 0
        self.in_anomaly_state = False
    
    def smooth(self, score: float, processing_time_ms: float = 0.0) -> SmoothedResult:
        """
        Apply multi-threshold smoothing.
        
        Args:
            score: Current anomaly score
            processing_time_ms: Processing time for this frame (optional)
            
        Returns:
            SmoothedResult with hysteresis logic
        """
        result = self.smoother.smooth(score, processing_time_ms)
        
        # Apply hysteresis logic
        if not self.in_anomaly_state:
            # Need sustained high score to enter anomaly
            if result.smoothed_score > self.high_threshold:
                self.consecutive_anomaly += 1
                if self.consecutive_anomaly >= self.min_anomaly_frames:
                    self.in_anomaly_state = True
            else:
                self.consecutive_anomaly = 0
        else:
            # Use lower threshold to exit anomaly
            if result.smoothed_score < self.low_threshold:
                self.in_anomaly_state = False
                self.consecutive_anomaly = 0
        
        result.smoothed_is_anomaly = self.in_anomaly_state
        return result
    
    def reset(self):
        """Clear state."""
        self.smoother.reset()
        self.consecutive_anomaly = 0
        self.in_anomaly_state = False
