"""
Visualization utilities for video processing results.
Creates timelines, keyframe galleries, and summary plots.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import List, Tuple, Optional
from pathlib import Path

from .smoothing import SmoothedResult
from .tracker import TrackedAnomaly
from .analyzer import VideoAnalysisResult


class VideoVisualizer:
    """
    Create visualizations for video anomaly detection results.
    
    Generates:
    - Score timeline plot (original vs smoothed)
    - Anomaly event timeline
    - Keyframe gallery with bounding boxes
    - Summary statistics plot
    """
    
    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 6),
        dpi: int = 100,
        style: str = "seaborn-v0_8-darkgrid"
    ):
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size
            dpi: Figure DPI
            style: Matplotlib style
        """
        self.figsize = figsize
        self.dpi = dpi
        self.style = style
        
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
    
    def plot_score_timeline(
        self,
        frame_results: List[SmoothedResult],
        threshold: float = 0.5,
        title: str = "Anomaly Score Timeline"
    ) -> plt.Figure:
        """
        Plot anomaly scores over time.
        
        Args:
            frame_results: List of frame results
            threshold: Anomaly threshold line
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        if not frame_results:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
            ax.text(0.5, 0.5, "No data to display", ha='center', va='center')
            return fig
        
        frames = [r.frame_number for r in frame_results]
        original = [r.original_score for r in frame_results]
        smoothed = [r.smoothed_score for r in frame_results]
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        ax.plot(frames, original, alpha=0.5, label="Original", linewidth=1, color='blue')
        ax.plot(frames, smoothed, label="Smoothed", linewidth=2, color='red')
        ax.axhline(y=threshold, color='green', linestyle='--', label=f"Threshold ({threshold})")
        
        # Shade anomaly regions
        anomaly_regions = []
        in_region = False
        for r in frame_results:
            if r.smoothed_is_anomaly:
                if not in_region:
                    in_region = True
                    region_start = r.frame_number
            else:
                if in_region:
                    anomaly_regions.append((region_start, r.frame_number - 1))
                    in_region = False
        if in_region:
            anomaly_regions.append((region_start, frame_results[-1].frame_number))
        
        for start, end in anomaly_regions:
            ax.axvspan(start, end, alpha=0.2, color='red')
        
        ax.set_xlabel("Frame Number")
        ax.set_ylabel("Anomaly Score")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_anomaly_events_timeline(
        self,
        tracks: List[TrackedAnomaly],
        total_frames: int,
        title: str = "Anomaly Events Timeline"
    ) -> plt.Figure:
        """
        Create timeline of anomaly events.
        
        Args:
            tracks: List of tracked anomalies
            total_frames: Total video frames
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, max(4, len(tracks) * 0.5)), dpi=self.dpi)
        
        if not tracks:
            ax.text(0.5, 0.5, "No anomaly events detected", ha='center', va='center')
            ax.set_title(title)
            return fig
        
        # Plot each track as a horizontal line
        for i, track in enumerate(tracks):
            y_pos = i
            ax.hlines(y=y_pos, xmin=track.first_frame, xmax=track.last_frame,
                     linewidth=10, color='red', alpha=0.7)
            ax.plot(track.frames, [y_pos] * len(track.frames), 'o',
                   markersize=4, color='darkred')
            
            # Label with track ID and duration
            label = f"Track {track.track_id} (duration: {track.duration}f)"
            ax.text(track.last_frame + total_frames * 0.01, y_pos, label,
                   va='center', fontsize=9)
        
        ax.set_xlabel("Frame Number")
        ax.set_ylabel("Track ID")
        ax.set_title(title)
        ax.set_yticks(range(len(tracks)))
        ax.set_yticklabels([f"T{t.track_id}" for t in tracks])
        ax.grid(True, axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def create_keyframe_gallery(
        self,
        frames: List[np.ndarray],
        frame_results: List[SmoothedResult],
        tracks: List[TrackedAnomaly],
        max_frames: int = 9,
        title: str = "Key Anomaly Frames"
    ) -> plt.Figure:
        """
        Create gallery of key frames with anomaly visualizations.
        
        Args:
            frames: List of original frames (RGB)
            frame_results: Corresponding frame results
            tracks: Tracked anomalies
            max_frames: Maximum frames to display
            title: Gallery title
            
        Returns:
            Matplotlib figure
        """
        # Select frames with highest anomaly scores
        if not frame_results:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, "No frames to display", ha='center', va='center')
            return fig
        
        sorted_indices = sorted(
            range(len(frame_results)),
            key=lambda i: frame_results[i].smoothed_score,
            reverse=True
        )[:max_frames]
        
        n_cols = min(3, max_frames)
        n_rows = (len(sorted_indices) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), dpi=self.dpi)
        if n_rows * n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        
        axes_flat = axes.flatten()
        
        for idx, (ax, frame_idx) in enumerate(zip(axes_flat, sorted_indices)):
            result = frame_results[frame_idx]
            frame = frames[frame_idx] if frame_idx < len(frames) else np.zeros((256, 256, 3), dtype=np.uint8)
            
            ax.imshow(frame)
            ax.axis('off')
            
            # Draw bounding boxes if present
            # Note: bboxes are in resized coordinates, need to scale to frame size
            if result.bboxes and frame.shape[0] > 0:
                h_scale = frame.shape[0] / self.figsize[0] if hasattr(self, 'image_size') else 1.0
                w_scale = frame.shape[1] / self.figsize[1] if hasattr(self, 'image_size') else 1.0
                for bbox in result.bboxes:
                    rect = Rectangle(
                        (bbox[0], bbox[1]),
                        bbox[2] - bbox[0],
                        bbox[3] - bbox[1],
                        linewidth=2,
                        edgecolor='red',
                        facecolor='none'
                    )
                    ax.add_patch(rect)
            
            title_text = f"Frame {result.frame_number}\nScore: {result.smoothed_score:.3f}"
            if result.smoothed_is_anomaly:
                title_text += " ⚠"
            ax.set_title(title_text, fontsize=10)
        
        # Hide unused subplots
        for idx in range(len(sorted_indices), len(axes_flat)):
            axes_flat[idx].axis('off')
        
        plt.suptitle(title, fontsize=14, y=1.02)
        plt.tight_layout()
        return fig
    
    def plot_summary_dashboard(
        self,
        analysis: VideoAnalysisResult,
        title: str = "Video Analysis Dashboard"
    ) -> plt.Figure:
        """
        Create comprehensive dashboard with multiple plots.
        
        Args:
            analysis: Video analysis results
            title: Dashboard title
            
        Returns:
            Matplotlib figure with subplots
        """
        fig = plt.figure(figsize=(16, 10), dpi=self.dpi)
        
        # 1. Score timeline (top left)
        ax1 = plt.subplot(2, 3, 1)
        if analysis.frame_results:
            frames = [r.frame_number for r in analysis.frame_results]
            scores = [r.smoothed_score for r in analysis.frame_results]
            ax1.plot(frames, scores, color='red', linewidth=1.5)
            ax1.fill_between(frames, 0, scores, alpha=0.3, color='red')
        ax1.set_title("Score Timeline")
        ax1.set_xlabel("Frame")
        ax1.set_ylabel("Score")
        ax1.grid(True, alpha=0.3)
        
        # 2. Anomaly distribution (top center)
        ax2 = plt.subplot(2, 3, 2)
        if analysis.frame_results:
            anomaly_scores = [r.smoothed_score for r in analysis.frame_results if r.smoothed_is_anomaly]
            normal_scores = [r.smoothed_score for r in analysis.frame_results if not r.smoothed_is_anomaly]
            ax2.hist([normal_scores, anomaly_scores], bins=30, alpha=0.7,
                    label=['Normal', 'Anomaly'], color=['green', 'red'])
        ax2.set_title("Score Distribution")
        ax2.set_xlabel("Score")
        ax2.set_ylabel("Count")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Processing time (top right)
        ax3 = plt.subplot(2, 3, 3)
        if analysis.frame_results:
            times = [r.processing_time_ms for r in analysis.frame_results]
            ax3.plot(times, color='blue', linewidth=1.5)
            ax3.axhline(y=analysis.avg_processing_time_ms, color='red',
                       linestyle='--', label=f"Avg: {analysis.avg_processing_time_ms:.1f}ms")
        ax3.set_title("Processing Time")
        ax3.set_xlabel("Frame")
        ax3.set_ylabel("Time (ms)")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Track durations (bottom left)
        ax4 = plt.subplot(2, 3, 4)
        if analysis.tracks:
            durations = [t.duration for t in analysis.tracks]
            ax4.bar(range(len(durations)), durations, color='purple', alpha=0.7)
            ax4.set_xticks(range(len(durations)))
            ax4.set_xticklabels([f"T{t.track_id}" for t in analysis.tracks], rotation=45)
        ax4.set_title("Anomaly Event Durations")
        ax4.set_xlabel("Track ID")
        ax4.set_ylabel("Duration (frames)")
        ax4.grid(True, axis='y', alpha=0.3)
        
        # 5. Summary text (bottom center)
        ax5 = plt.subplot(2, 3, (2, 5))
        ax5.axis('off')
        summary_text = analysis.format_summary()
        ax5.text(0, 1, summary_text, fontsize=10, family='monospace',
                verticalalignment='top', linespacing=1.5)
        
        # 6. Track timeline (bottom right)
        ax6 = plt.subplot(2, 3, 6)
        if analysis.tracks:
            for i, track in enumerate(analysis.tracks):
                ax6.hlines(y=i, xmin=track.first_frame, xmax=track.last_frame,
                          linewidth=8, color='red', alpha=0.7)
        ax6.set_title("Event Timeline")
        ax6.set_xlabel("Frame")
        ax6.set_ylabel("Track")
        ax6.set_yticks(range(len(analysis.tracks)))
        ax6.set_yticklabels([f"T{t.track_id}" for t in analysis.tracks])
        ax6.grid(True, axis='x', alpha=0.3)
        
        plt.suptitle(title, fontsize=16, y=1.02)
        plt.tight_layout()
        return fig
    
    def save_figure(self, fig: plt.Figure, output_path: str, close: bool = True):
        """
        Save figure to file.
        
        Args:
            fig: Matplotlib figure
            output_path: Output file path
            close: Whether to close figure after saving
        """
        fig.savefig(output_path, bbox_inches='tight', dpi=self.dpi)
        if close:
            plt.close(fig)
    
    def save_all_visualizations(
        self,
        analysis: VideoAnalysisResult,
        frames: List[np.ndarray],
        output_dir: str
    ):
        """
        Generate and save all visualizations to directory.
        
        Args:
            analysis: Analysis results
            frames: Original frames
            output_dir: Output directory path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Score timeline
        fig1 = self.plot_score_timeline(analysis.frame_results)
        self.save_figure(fig1, str(output_path / "score_timeline.png"))
        
        # Event timeline
        fig2 = self.plot_anomaly_events_timeline(analysis.tracks, analysis.total_frames)
        self.save_figure(fig2, str(output_path / "events_timeline.png"))
        
        # Keyframe gallery
        fig3 = self.create_keyframe_gallery(frames, analysis.frame_results, analysis.tracks)
        self.save_figure(fig3, str(output_path / "keyframes.png"))
        
        # Dashboard
        fig4 = self.plot_summary_dashboard(analysis)
        self.save_figure(fig4, str(output_path / "dashboard.png"))
