"""
Track anomalies across video frames using bounding box association.
Implements IOU-based matching with simple tracking logic.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field


@dataclass
class TrackedAnomaly:
    """Represents a tracked anomaly across multiple frames."""
    track_id: int
    bbox: List[int]  # [x1, y1, x2, y2]
    first_frame: int
    last_frame: int
    frames: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    total_confidence: float = 0.0
    
    @property
    def duration(self) -> int:
        """Number of frames this anomaly was tracked."""
        return len(self.frames)
    
    @property
    def avg_score(self) -> float:
        """Average anomaly score across tracked frames."""
        return float(np.mean(self.scores)) if self.scores else 0.0
    
    @property
    def max_score(self) -> float:
        """Maximum anomaly score."""
        return float(np.max(self.scores)) if self.scores else 0.0


class AnomalyTracker:
    """
    Track anomalies across video frames using IOU-based matching.
    
    Features:
    - IOU (Intersection over Union) for bounding box matching
    - Track creation, update, and deletion
    - Simple trajectory tracking
    - NMS for overlapping detections
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_disappeared: int = 10,
        min_track_length: int = 3
    ):
        """
        Initialize anomaly tracker.
        
        Args:
            iou_threshold: Minimum IOU for matching (0-1)
            max_disappeared: Max frames before track deletion
            min_track_length: Minimum frames to consider a valid track
        """
        self.iou_threshold = iou_threshold
        self.max_disappeared = max_disappeared
        self.min_track_length = min_track_length
        
        self.next_track_id = 0
        self.tracks: Dict[int, TrackedAnomaly] = {}
        self.disappeared: Dict[int, int] = {}
    
    def _compute_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """
        Compute Intersection over Union between two bounding boxes.
        
        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]
            
        Returns:
            IOU score (0-1)
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _nms(self, bboxes: List[List[int]], scores: List[float], iou_thresh: float = 0.3) -> List[int]:
        """
        Non-Maximum Suppression to remove overlapping detections.
        
        Args:
            bboxes: List of bounding boxes
            scores: Confidence scores
            iou_thresh: IOU threshold for suppression
            
        Returns:
            Indices of kept boxes
        """
        if not bboxes:
            return []
        
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            # Compute IOU with remaining boxes
            ious = np.array([self._compute_iou(bboxes[i], bboxes[j]) for j in indices[1:]])
            indices = indices[1:][ious < iou_thresh]
        
        return keep
    
    def update(
        self,
        frame_number: int,
        bboxes: List[List[int]],
        scores: List[float]
    ) -> List[TrackedAnomaly]:
        """
        Update tracker with new detections.
        
        Args:
            frame_number: Current frame number
            bboxes: Detected bounding boxes
            scores: Anomaly scores for each bbox
            
        Returns:
            List of currently tracked anomalies
        """
        # Apply NMS to input detections
        if bboxes:
            keep_indices = self._nms(bboxes, scores)
            bboxes = [bboxes[i] for i in keep_indices]
            scores = [scores[i] for i in keep_indices]
        
        # No detections case
        if not bboxes:
            # Increment disappeared counter for all tracks
            to_delete = []
            for track_id in list(self.tracks.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    to_delete.append(track_id)
            
            for track_id in to_delete:
                self._delete_track(track_id)
            
            return list(self.tracks.values())
        
        # Match detections to existing tracks
        unmatched_detections = list(range(len(bboxes)))
        matched_tracks = set()
        
        if self.tracks:
            # Compute IOU matrix
            iou_matrix = np.zeros((len(self.tracks), len(bboxes)))
            track_ids = list(self.tracks.keys())
            
            for i, track_id in enumerate(track_ids):
                track_bbox = self.tracks[track_id].bbox
                for j, det_bbox in enumerate(bboxes):
                    iou_matrix[i, j] = self._compute_iou(track_bbox, det_bbox)
            
            # Greedy matching
            while True:
                if iou_matrix.size == 0 or np.max(iou_matrix) < self.iou_threshold:
                    break
                
                i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                track_id = track_ids[i]
                
                # Update track
                self.tracks[track_id].bbox = bboxes[j]
                self.tracks[track_id].frames.append(frame_number)
                self.tracks[track_id].scores.append(scores[j])
                self.disappeared[track_id] = 0
                
                matched_tracks.add(track_id)
                unmatched_detections.remove(j)
                
                # Mark row and column as used
                iou_matrix[i, :] = -1
                iou_matrix[:, j] = -1
        
        # Create new tracks for unmatched detections
        for j in unmatched_detections:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            self.tracks[track_id] = TrackedAnomaly(
                track_id=track_id,
                bbox=bboxes[j],
                first_frame=frame_number,
                last_frame=frame_number,
                frames=[frame_number],
                scores=[scores[j]]
            )
            self.disappeared[track_id] = 0
        
        # Mark unmatched existing tracks as disappeared
        for track_id in list(self.tracks.keys()):
            if track_id not in matched_tracks:
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._delete_track(track_id)
                else:
                    self.tracks[track_id].last_frame = frame_number
        
        return list(self.tracks.values())
    
    def _delete_track(self, track_id: int):
        """Remove a track from tracking."""
        if track_id in self.tracks:
            del self.tracks[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]
    
    def get_final_tracks(self) -> List[TrackedAnomaly]:
        """
        Get all tracks that meet minimum length requirement.
        
        Returns:
            List of validated tracked anomalies
        """
        return [
            track for track in self.tracks.values()
            if track.duration >= self.min_track_length
        ]
    
    def reset(self):
        """Clear all tracks."""
        self.tracks.clear()
        self.disappeared.clear()
        self.next_track_id = 0
