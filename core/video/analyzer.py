"""
Analyze video processing results and compute statistics.
Provides summary metrics and anomaly event detection.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import timedelta

from .tracker import TrackedAnomaly
from .smoothing import SmoothedResult


@dataclass
class VideoAnalysisResult:
    """Complete analysis results for a processed video."""
    total_frames: int
    processed_frames: int
    anomaly_frames: int  # Raw anomaly frames
    smoothed_anomaly_frames: int  # After temporal smoothing
    anomaly_rate: float  # Percentage of frames with anomalies
    tracks: List[TrackedAnomaly]
    frame_results: List[SmoothedResult]
    avg_processing_time_ms: float
    fps: float
    duration_seconds: float
    
    # Summary statistics
    @property
    def num_anomaly_events(self) -> int:
        """Number of distinct anomaly events (tracked)."""
        return len(self.tracks)
    
    @property
    def longest_anomaly_duration(self) -> int:
        """Duration of longest tracked anomaly in frames."""
        return max((track.duration for track in self.tracks), default=0)
    
    @property
    def avg_anomaly_duration(self) -> float:
        """Average duration of anomaly events in frames."""
        durations = [track.duration for track in self.tracks]
        return float(np.mean(durations)) if durations else 0.0
    
    def get_summary_dict(self) -> Dict:
        """Get summary as dictionary for reporting."""
        return {
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "anomaly_frames": self.anomaly_frames,
            "smoothed_anomaly_frames": self.smoothed_anomaly_frames,
            "anomaly_rate": self.anomaly_rate,
            "num_anomaly_events": self.num_anomaly_events,
            "avg_anomaly_duration": self.avg_anomaly_duration,
            "longest_anomaly_duration": self.longest_anomaly_duration,
            "avg_processing_time_ms": self.avg_processing_time_ms,
            "fps": self.fps,
            "duration_seconds": self.duration_seconds
        }
    
    def format_summary(self) -> str:
        """Format summary as human-readable string."""
        summary = self.get_summary_dict()
        lines = [
            "=" * 60,
            "VIDEO ANALYSIS SUMMARY",
            "=" * 60,
            f"Total Frames: {summary['total_frames']}",
            f"Processed Frames: {summary['processed_frames']}",
            f"Duration: {timedelta(seconds=int(summary['duration_seconds']))}",
            f"FPS: {summary['fps']:.2f}",
            f"Avg Processing Time: {summary['avg_processing_time_ms']:.2f} ms",
            "-" * 60,
            f"Raw Anomaly Frames: {summary['anomaly_frames']} ({summary['anomaly_rate']*100:.1f}%)",
            f"Smoothed Anomaly Frames: {summary['smoothed_anomaly_frames']}",
            f"Distinct Anomaly Events: {summary['num_anomaly_events']}",
            f"Avg Anomaly Duration: {summary['avg_anomaly_duration']:.1f} frames",
            f"Longest Anomaly: {summary['longest_anomaly_duration']} frames",
            "=" * 60
        ]
        return "\n".join(lines)


class VideoAnalyzer:
    """
    Analyze video processing results and compute statistics.
    
    Computes:
    - Frame-level statistics (anomaly rate, processing time)
    - Event-level statistics (tracks, durations)
    - Temporal patterns
    - Performance metrics
    """
    
    def __init__(self, fps: float = 30.0):
        """
        Initialize analyzer.
        
        Args:
            fps: Video frames per second (for time calculations)
        """
        self.fps = fps
    
    def analyze(
        self,
        frame_results: List[SmoothedResult],
        tracks: List[TrackedAnomaly],
        total_frames: int
    ) -> VideoAnalysisResult:
        """
        Analyze processing results.
        
        Args:
            frame_results: List of per-frame results
            tracks: List of tracked anomalies
            total_frames: Total frames in video
            
        Returns:
            VideoAnalysisResult with all statistics
        """
        processed_frames = len(frame_results)
        
        if processed_frames == 0:
            return VideoAnalysisResult(
                total_frames=total_frames,
                processed_frames=0,
                anomaly_frames=0,
                smoothed_anomaly_frames=0,
                anomaly_rate=0.0,
                tracks=[],
                frame_results=[],
                avg_processing_time_ms=0.0,
                fps=self.fps,
                duration_seconds=0.0
            )
        
        # Count anomalies
        anomaly_frames = sum(1 for r in frame_results if r.is_anomaly)
        smoothed_anomaly_frames = sum(1 for r in frame_results if r.smoothed_is_anomaly)
        
        # Compute rates
        anomaly_rate = anomaly_frames / processed_frames if processed_frames > 0 else 0.0
        
        # Average processing time
        avg_time = float(np.mean([r.processing_time_ms for r in frame_results]))
        
        # Duration
        duration = total_frames / self.fps if self.fps > 0 else 0.0
        
        return VideoAnalysisResult(
            total_frames=total_frames,
            processed_frames=processed_frames,
            anomaly_frames=anomaly_frames,
            smoothed_anomaly_frames=smoothed_anomaly_frames,
            anomaly_rate=anomaly_rate,
            tracks=tracks,
            frame_results=frame_results,
            avg_processing_time_ms=avg_time,
            fps=self.fps,
            duration_seconds=duration
        )
    
    def find_peak_anomaly_frames(
        self,
        frame_results: List[SmoothedResult],
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Find frames with highest anomaly scores.
        
        Args:
            frame_results: List of per-frame results
            top_k: Number of top frames to return
            
        Returns:
            List of (frame_number, score) tuples sorted by score descending
        """
        if not frame_results:
            return []
        
        sorted_results = sorted(
            frame_results,
            key=lambda r: r.smoothed_score,
            reverse=True
        )
        
        return [(r.frame_number, r.smoothed_score) for r in sorted_results[:top_k]]
    
    def detect_anomaly_events(
        self,
        frame_results: List[SmoothedResult],
        min_gap_frames: int = 10
    ) -> List[Dict]:
        """
        Detect distinct anomaly events from frame-level results.
        Alternative to tracking - groups consecutive anomaly frames.
        
        Args:
            frame_results: List of per-frame results
            min_gap_frames: Minimum gap to separate events
            
        Returns:
            List of event dictionaries with start/end frames and stats
        """
        events = []
        in_event = False
        event_start = 0
        event_scores = []
        
        for result in frame_results:
            if result.smoothed_is_anomaly:
                if not in_event:
                    # Start new event
                    in_event = True
                    event_start = result.frame_number
                    event_scores = [result.smoothed_score]
                else:
                    # Continue event
                    event_scores.append(result.smoothed_score)
            else:
                if in_event:
                    # End event
                    events.append({
                        "start_frame": event_start,
                        "end_frame": result.frame_number - 1,
                        "duration": result.frame_number - event_start,
                        "avg_score": float(np.mean(event_scores)),
                        "max_score": float(np.max(event_scores))
                    })
                    in_event = False
        
        # Handle event at end of video
        if in_event and event_scores:
            last_frame = frame_results[-1].frame_number
            events.append({
                "start_frame": event_start,
                "end_frame": last_frame,
                "duration": last_frame - event_start + 1,
                "avg_score": float(np.mean(event_scores)),
                "max_score": float(np.max(event_scores))
            })
        
        # Merge events that are too close
        merged_events = []
        for event in events:
            if merged_events and (event["start_frame"] - merged_events[-1]["end_frame"] - 1) < min_gap_frames:
                # Merge with previous
                prev = merged_events[-1]
                prev["end_frame"] = event["end_frame"]
                prev["duration"] = prev["end_frame"] - prev["start_frame"] + 1
                all_scores = event_scores  # Simplified - would need to track all scores
            else:
                merged_events.append(event)
        
        return merged_events
