"""
Main video processing orchestrator for anomaly detection in videos and streams.

This module provides the primary interface for video analysis, integrating all
components of the video processing pipeline:

Pipeline Components:
    1. FrameExtractor - Extract frames from video files, webcam, or streams
    2. FrameProcessor - Process each frame through anomaly detection model
    3. TemporalSmoother - Apply smoothing to reduce false positives
    4. AnomalyTracker - Track anomalies across frames using IOU matching
    5. VideoAnalyzer - Compute statistics and detect anomaly events
    6. VideoVisualizer - Generate visualizations (timelines, keyframes, dashboards)

Supported Sources:
    - Video files: MP4, AVI, MOV, MKV, and other formats supported by OpenCV
    - Webcam: Camera device index (0, 1, ...)
    - RTSP streams: Network camera streams

Example:
    >>> from core.video import VideoProcessor, VideoProcessingConfig
    >>> config = VideoProcessingConfig(
    ...     model_name="patchcore",
    ...     category="bottle",
    ...     smoothing_method="ema",
    ...     smoothing_window=5
    ... )
    >>> processor = VideoProcessor(config)
    >>> result = processor.process_video("input_video.mp4")
    >>> print(f"Anomaly rate: {result.anomaly_rate:.2%}")
    >>> print(f"Events detected: {len(result.events)}")
"""

import os
import cv2
import numpy as np
from typing import Union, List, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass

from config import settings

from .extractor import FrameExtractor, VideoSource
from .processor import FrameProcessor, ProcessingResult
from .smoothing import TemporalSmoother, MultiThresholdSmoother, SmoothedResult
from .tracker import AnomalyTracker, TrackedAnomaly
from .analyzer import VideoAnalyzer, VideoAnalysisResult
from .visualizer import VideoVisualizer


@dataclass
class VideoProcessingConfig:
    """Configuration for video processing."""
    model_name: str
    category: str
    target_fps: Optional[float] = None
    max_frames: Optional[int] = None
    start_frame: int = 0
    
    # Smoothing
    smoothing_method: str = "ema"
    smoothing_window: int = 5
    smoothing_alpha: float = 0.3
    
    # Tracking
    tracking_iou_threshold: float = 0.3
    tracking_max_disappeared: int = 10
    tracking_min_length: int = 3
    
    # Output
    save_visualizations: bool = True
    output_dir: Optional[str] = None
    save_keyframes: bool = False
    max_keyframes: int = 9


class VideoProcessor:
    """
    Main orchestrator for video anomaly detection.
    
    Pipeline:
    1. Extract frames from video source
    2. Process each frame through anomaly detection
    3. Apply temporal smoothing
    4. Track anomalies across frames
    5. Analyze results and compute statistics
    6. Generate visualizations
    
    Supports:
    - Video files (MP4, AVI, MOV, MKV)
    - Webcam capture
    - RTSP streams
    - Batch processing
    """
    
    def __init__(self, config: VideoProcessingConfig):
        """
        Initialize video processor.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        
        # Load model
        self.model = load_model(config.model_name, config.category)
        
        # Initialize components
        self.extractor = FrameExtractor(target_fps=config.target_fps)
        self.processor = FrameProcessor(self.model, config.model_name, config.category)
        self.smoother = MultiThresholdSmoother(
            window_size=config.smoothing_window,
            method=config.smoothing_method,
            alpha=config.smoothing_alpha,
            high_threshold=settings.get_threshold(config.model_name, config.category) * 1.1,
            low_threshold=settings.get_threshold(config.model_name, config.category) * 0.9
        )
        self.tracker = AnomalyTracker(
            iou_threshold=config.tracking_iou_threshold,
            max_disappeared=config.tracking_max_disappeared,
            min_track_length=config.tracking_min_length
        )
        self.analyzer = VideoAnalyzer(fps=config.target_fps or 30.0)
        self.visualizer = VideoVisualizer()
        
        # Storage for results
        self.frame_results: List[SmoothedResult] = []
        self.frames: List[np.ndarray] = []
        self.source_metadata: Optional[VideoSource] = None
    
    def process_video(
        self,
        source: Union[str, int],
        show_progress: bool = True
    ) -> VideoAnalysisResult:
        """
        Process entire video.
        
        Args:
            source: Video file path, camera index, or stream URL
            show_progress: Show tqdm progress bar
            
        Returns:
            VideoAnalysisResult with complete analysis
        """
        import time
        from tqdm import tqdm
        
        # Open video source
        self.source_metadata = self.extractor.open(source)
        
        # Get total frames
        if self.source_metadata.frame_count:
            total = min(
                self.source_metadata.frame_count - self.config.start_frame,
                self.config.max_frames or float('inf')
            )
        else:
            total = None
        
        # Extract and process frames
        frame_iter = self.extractor.extract_frames(
            start_frame=self.config.start_frame,
            max_frames=self.config.max_frames
        )
        
        if show_progress and total:
            frame_iter = tqdm(frame_iter, total=total, desc="Processing video")
        
        start_time = time.time()
        
        for frame in frame_iter:
            frame_number = self.extractor._cap.get(cv2.CAP_PROP_POS_FRAMES) - 1
            timestamp = frame_number / (self.source_metadata.fps or 30.0)
            
            # Process frame
            result = self.processor.process(frame, frame_number, timestamp)
            
            # Skip if error
            if result.error:
                continue
            
            # Store frame for visualization
            if self.config.save_keyframes or self.config.save_visualizations:
                self.frames.append(frame.copy())
            
            # Apply temporal smoothing
            smoothed = self.smoother.smooth(result.score)
            
            # Update tracker with bounding boxes
            if result.bboxes:
                tracks = self.tracker.update(
                    frame_number,
                    result.bboxes,
                    [result.score] * len(result.bboxes)
                )
            
            self.frame_results.append(smoothed)
        
        total_time = time.time() - start_time
        
        # Get final tracks
        final_tracks = self.tracker.get_final_tracks()
        
        # Analyze results
        total_frames = self.source_metadata.frame_count or len(self.frame_results)
        analysis = self.analyzer.analyze(
            self.frame_results,
            final_tracks,
            total_frames
        )
        
        # Generate visualizations if requested
        if self.config.save_visualizations and self.config.output_dir:
            self._save_visualizations(analysis)
        
        # Cleanup
        self.extractor.close()
        
        return analysis
    
    def _save_visualizations(self, analysis: VideoAnalysisResult):
        """Save all visualizations to output directory."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save all plots
        self.visualizer.save_all_visualizations(
            analysis,
            self.frames[:self.config.max_keyframes] if self.frames else [],
            str(output_dir)
        )
        
        # Save keyframes as images
        if self.config.save_keyframes and self.frames:
            keyframes_dir = output_dir / "keyframes"
            keyframes_dir.mkdir(exist_ok=True)
            
            # Get top anomaly frames
            top_frames = self.analyzer.find_peak_anomaly_frames(
                self.frame_results,
                top_k=min(self.config.max_keyframes, len(self.frames))
            )
            
            for idx, (frame_num, score) in enumerate(top_frames):
                if frame_num < len(self.frames):
                    frame_path = keyframes_dir / f"frame_{frame_num:06d}_score_{score:.3f}.jpg"
                    frame_rgb = cv2.cvtColor(self.frames[frame_num], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(frame_path), frame_rgb)
    
    def reset(self):
        """Reset processor state for new video."""
        self.frame_results.clear()
        self.frames.clear()
        self.smoother.reset()
        self.tracker.reset()
        self.extractor.close()
    
    def get_config(self) -> VideoProcessingConfig:
        """Get current configuration."""
        return self.config
    
    def update_config(self, **kwargs):
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        # Reinitialize components if needed
        if 'smoothing_window' in kwargs or 'smoothing_method' in kwargs or 'smoothing_alpha' in kwargs:
            self.smoother = MultiThresholdSmoother(
                window_size=self.config.smoothing_window,
                method=self.config.smoothing_method,
                alpha=self.config.smoothing_alpha,
                high_threshold=settings.get_threshold(self.config.model_name, self.config.category) * 1.1,
                low_threshold=settings.get_threshold(self.config.model_name, self.config.category) * 0.9
            )
        
        if 'tracking_iou_threshold' in kwargs or 'tracking_max_disappeared' in kwargs or 'tracking_min_length' in kwargs:
            self.tracker = AnomalyTracker(
                iou_threshold=self.config.tracking_iou_threshold,
                max_disappeared=self.config.tracking_max_disappeared,
                min_track_length=self.config.tracking_min_length
            )


def process_video_file(
    video_path: str,
    model_name: str,
    category: str,
    output_dir: Optional[str] = None,
    **kwargs
) -> VideoAnalysisResult:
    """
    Convenience function to process a video file.
    
    Args:
        video_path: Path to video file
        model_name: Model to use
        category: MVTec AD category
        output_dir: Optional output directory for visualizations
        **kwargs: Additional VideoProcessingConfig parameters
        
    Returns:
        VideoAnalysisResult
    """
    config = VideoProcessingConfig(
        model_name=model_name,
        category=category,
        output_dir=output_dir,
        **kwargs
    )
    
    processor = VideoProcessor(config)
    try:
        result = processor.process_video(video_path)
        return result
    finally:
        processor.reset()


def process_webcam(
    camera_index: int = 0,
    model_name: str = "patchcore",
    category: str = "bottle",
    duration_seconds: Optional[float] = None,
    **kwargs
) -> VideoAnalysisResult:
    """
    Process webcam stream in real-time.
    
    Args:
        camera_index: Camera device index
        model_name: Model to use
        category: MVTec AD category
        duration_seconds: How long to capture (None = until interrupted)
        **kwargs: Additional VideoProcessingConfig parameters
        
    Returns:
        VideoAnalysisResult
    """
    config = VideoProcessingConfig(
        model_name=model_name,
        category=category,
        max_frames=int(duration_seconds * 30) if duration_seconds else None,
        **kwargs
    )
    
    processor = VideoProcessor(config)
    try:
        result = processor.process_video(camera_index)
        return result
    finally:
        processor.reset()
