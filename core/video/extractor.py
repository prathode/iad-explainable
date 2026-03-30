"""
Frame extraction from video files, webcam, or streams.
Supports multiple input sources with consistent interface.
"""

import cv2
import numpy as np
from typing import Optional, Generator, Union, Tuple
from pathlib import Path
from dataclasses import dataclass


@dataclass
class VideoSource:
    """Represents a video source with metadata."""
    source_type: str  # "file", "webcam", "rtsp"
    path: Union[str, int]  # file path or camera index
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    duration: Optional[float] = None


class FrameExtractor:
    """
    Extract frames from various video sources.
    
    Supports:
    - Video files (MP4, AVI, MOV, MKV)
    - Webcam (DirectShow, V4L2)
    - RTSP streams
    - Image sequences (for testing)
    
    Provides consistent interface regardless of source type.
    """
    
    def __init__(self, target_fps: Optional[float] = None, buffer_size: int = 10):
        """
        Initialize frame extractor.
        
        Args:
            target_fps: Target extraction FPS (None = source FPS)
            buffer_size: Frame buffer size for performance
        """
        self.target_fps = target_fps
        self.buffer_size = buffer_size
        self._cap = None
        self._source = None
    
    def open(self, source: Union[str, int]) -> VideoSource:
        """
        Open a video source.
        
        Args:
            source: File path, camera index (0, 1, ...), or RTSP URL
            
        Returns:
            VideoSource with metadata
            
        Raises:
            RuntimeError: If source cannot be opened
        """
        self._source = source
        self._cap = cv2.VideoCapture(source)
        
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")
        
        # Get source metadata
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = self._cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Determine source type
        if isinstance(source, int):
            source_type = "webcam"
            frame_count = None  # Webcams are infinite streams
        elif isinstance(source, str) and source.startswith(("rtsp://", "http://", "https://")):
            source_type = "stream"
            frame_count = None
        else:
            source_type = "file"
            duration = frame_count / source_fps if source_fps and source_fps > 0 else None
        
        return VideoSource(
            source_type=source_type,
            path=source,
            fps=source_fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration=duration if source_type == "file" else None
        )
    
    def extract_frames(
        self,
        start_frame: int = 0,
        max_frames: Optional[int] = None
    ) -> Generator[np.ndarray, None, None]:
        """
        Extract frames as a generator.
        
        Args:
            start_frame: Starting frame number
            max_frames: Maximum frames to extract (None = all)
            
        Yields:
            Frames as RGB numpy arrays (H, W, 3)
        """
        if self._cap is None:
            raise RuntimeError("No video source opened. Call open() first.")
        
        # Seek to start frame
        if start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frame_num = start_frame
        extracted = 0
        
        # Calculate frame skip if target_fps is set
        source_fps = self._cap.get(cv2.CAP_PROP_FPS)
        if self.target_fps and source_fps and self.target_fps < source_fps:
            frame_interval = int(round(source_fps / self.target_fps))
        else:
            frame_interval = 1
        
        while True:
            # Check max frames limit
            if max_frames and extracted >= max_frames:
                break
            
            # Read frame
            ret, frame = self._cap.read()
            if not ret:
                break
            
            # Apply frame skipping
            if frame_interval > 1 and frame_num % frame_interval != 0:
                frame_num += 1
                continue
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            yield frame_rgb
            extracted += 1
            frame_num += 1
    
    def close(self):
        """Release video capture resources."""
        if self._cap:
            self._cap.release()
            self._cap = None
            self._source = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def __del__(self):
        self.close()
