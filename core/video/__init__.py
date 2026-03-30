"""
Video processing module for anomaly detection in videos and streams.

This module provides:
- Frame extraction from files, webcam, and streams
- Frame-by-frame processing through anomaly detection pipeline
- Temporal smoothing to reduce false positives
- Anomaly tracking across frames
- Result analysis and statistics
- Comprehensive visualization

Example usage:
    from core.video import VideoProcessor, VideoProcessingConfig
    
    config = VideoProcessingConfig(
        model_name="patchcore",
        category="bottle",
        output_dir="output/video_results"
    )
    
    processor = VideoProcessor(config)
    result = processor.process_video("input_video.mp4")
    
    print(f"Detected {result.num_anomaly_events} anomaly events")
"""

from .extractor import FrameExtractor, VideoSource
from .processor import FrameProcessor, ProcessingResult
from .smoothing import TemporalSmoother, MultiThresholdSmoother, SmoothedResult
from .tracker import AnomalyTracker, TrackedAnomaly
from .analyzer import VideoAnalyzer, VideoAnalysisResult
from .visualizer import VideoVisualizer
from .video import (
    VideoProcessor,
    VideoProcessingConfig,
    process_video_file,
    process_webcam
)

__all__ = [
    # Extractor
    "FrameExtractor",
    "VideoSource",
    
    # Processor
    "FrameProcessor",
    "ProcessingResult",
    
    # Smoothing
    "TemporalSmoother",
    "MultiThresholdSmoother",
    "SmoothedResult",
    
    # Tracker
    "AnomalyTracker",
    "TrackedAnomaly",
    
    # Analyzer
    "VideoAnalyzer",
    "VideoAnalysisResult",
    
    # Visualizer
    "VideoVisualizer",
    
    # Main orchestrator
    "VideoProcessor",
    "VideoProcessingConfig",
    "process_video_file",
    "process_webcam"
]
