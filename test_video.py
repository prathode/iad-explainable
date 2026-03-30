#!/usr/bin/env python
"""
Test script for video processing module.
Validates all video processing functionality.
"""

import os
import sys
import tempfile
import numpy as np
import cv2
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.video import (
    FrameExtractor,
    VideoProcessor,
    VideoProcessingConfig,
    TemporalSmoother,
    MultiThresholdSmoother,
    AnomalyTracker,
    VideoAnalyzer,
    SmoothedResult
)


def test_frame_extractor():
    """Test FrameExtractor with synthetic video."""
    print("\n" + "="*60)
    print("Testing FrameExtractor")
    print("="*60)
    
    # Create synthetic video
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        temp_video = f.name
    
    try:
        # Generate test video (10 seconds, 10 fps)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_video, fourcc, 10.0, (256, 256))
        
        for i in range(100):
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            # Add moving circle
            x = int(128 + 100 * np.sin(i * 0.1))
            y = 128
            cv2.circle(frame, (x, y), 20, (0, 255, 0), -1)
            out.write(frame)
        
        out.release()
        print(f"✓ Created test video: {temp_video}")
        
        # Test extractor
        extractor = FrameExtractor(target_fps=5.0)
        source = extractor.open(temp_video)
        
        print(f"  Source type: {source.source_type}")
        print(f"  FPS: {source.fps}")
        print(f"  Frame count: {source.frame_count}")
        print(f"  Resolution: {source.width}x{source.height}")
        
        frames = list(extractor.extract_frames(max_frames=10))
        print(f"  Extracted {len(frames)} frames")
        
        assert len(frames) == 10, f"Expected 10 frames, got {len(frames)}"
        assert frames[0].shape == (256, 256, 3), f"Wrong shape: {frames[0].shape}"
        
        extractor.close()
        print("✓ FrameExtractor test passed")
        
    finally:
        if os.path.exists(temp_video):
            os.unlink(temp_video)


def test_temporal_smoother():
    """Test temporal smoothing algorithms."""
    print("\n" + "="*60)
    print("Testing TemporalSmoother")
    print("="*60)
    
    # Generate synthetic scores with noise
    np.random.seed(42)
    base_scores = [0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.3, 0.25, 0.2, 0.1]
    noisy_scores = [s + np.random.normal(0, 0.05) for s in base_scores]
    
    # Test EMA
    smoother = TemporalSmoother(method="ema", alpha=0.3)
    results = []
    for score in noisy_scores:
        result = smoother.smooth(score)
        results.append(result)
    
    assert len(results) == 10
    assert results[3].smoothed_score > 0.5  # Anomaly should be detected
    print("✓ EMA smoothing works")
    
    # Test moving average
    smoother2 = TemporalSmoother(method="moving_avg", window_size=3)
    smoother2.reset()
    results2 = [smoother2.smooth(s) for s in noisy_scores]
    assert len(results2) == 10
    print("✓ Moving average smoothing works")
    
    # Test median
    smoother3 = TemporalSmoother(method="median", window_size=3)
    smoother3.reset()
    results3 = [smoother3.smooth(s) for s in noisy_scores]
    assert len(results3) == 10
    print("✓ Median smoothing works")
    
    print("✓ TemporalSmoother test passed")


def test_anomaly_tracker():
    """Test anomaly tracking with bounding boxes."""
    print("\n" + "="*60)
    print("Testing AnomalyTracker")
    print("="*60)
    
    tracker = AnomalyTracker(iou_threshold=0.3, min_track_length=2)
    
    # Frame 1: Two detections
    bboxes1 = [[50, 50, 100, 100], [150, 150, 200, 200]]
    scores1 = [0.8, 0.7]
    tracks1 = tracker.update(0, bboxes1, scores1)
    assert len(tracks1) == 2
    print(f"  Frame 0: {len(tracks1)} tracks")
    
    # Frame 2: Same boxes (slightly moved)
    bboxes2 = [[55, 55, 105, 105], [155, 155, 205, 205]]
    scores2 = [0.85, 0.75]
    tracks2 = tracker.update(1, bboxes2, scores2)
    assert len(tracks2) == 2
    print(f"  Frame 1: {len(tracks2)} tracks")
    
    # Frame 3: One box disappears
    bboxes3 = [[60, 60, 110, 110]]
    scores3 = [0.9]
    tracks3 = tracker.update(2, bboxes3, scores3)
    assert len(tracks3) == 2  # Both still tracked (one disappeared)
    print(f"  Frame 2: {len(tracks3)} tracks")
    
    # Get final tracks
    final_tracks = tracker.get_final_tracks()
    assert len(final_tracks) >= 1
    print(f"  Final tracks: {len(final_tracks)}")
    
    print("✓ AnomalyTracker test passed")


def test_video_analyzer():
    """Test video analysis."""
    print("\n" + "="*60)
    print("Testing VideoAnalyzer")
    print("="*60)
    
    analyzer = VideoAnalyzer(fps=10.0)
    
    # Create synthetic results
    results = []
    for i in range(20):
        is_anomaly = i >= 5 and i <= 12
        results.append(SmoothedResult(
            frame_number=i,
            timestamp=i/10.0,
            original_score=0.8 if is_anomaly else 0.2,
            smoothed_score=0.8 if is_anomaly else 0.2,
            is_anomaly=is_anomaly,
            smoothed_is_anomaly=is_anomaly,
            confidence=0.9
        ))
    
    analysis = analyzer.analyze(results, [], 20)
    
    assert analysis.total_frames == 20
    assert analysis.processed_frames == 20
    assert analysis.anomaly_frames == 8
    assert analysis.anomaly_rate == 0.4
    print(f"  Anomaly rate: {analysis.anomaly_rate}")
    print(f"  Duration: {analysis.duration_seconds}s")
    
    # Test event detection
    events = analyzer.detect_anomaly_events(results)
    assert len(events) == 1
    assert events[0]["duration"] == 8
    print(f"  Events: {len(events)}")
    
    print("✓ VideoAnalyzer test passed")


def test_video_processor_synthetic():
    """Test VideoProcessor with synthetic frames."""
    print("\n" + "="*60)
    print("Testing VideoProcessor (synthetic)")
    print("="*60)
    
    # This test requires a model, so we'll skip actual processing
    # and just test the configuration
    
    config = VideoProcessingConfig(
        model_name="patchcore",
        category="bottle",
        smoothing_method="ema",
        smoothing_window=5,
        tracking_iou_threshold=0.3
    )
    
    print(f"  Config: {config.model_name}/{config.category}")
    print(f"  Smoothing: {config.smoothing_method}")
    
    # Test config validation
    assert config.model_name in ["patchcore", "efficientad"]
    assert config.category in settings.mvtec_categories
    print("✓ VideoProcessingConfig valid")
    
    print("✓ VideoProcessor configuration test passed")


def run_all_tests():
    """Run all video module tests."""
    print("\n" + "="*60)
    print("VIDEO MODULE TEST SUITE")
    print("="*60)
    
    try:
        test_frame_extractor()
        test_temporal_smoother()
        test_anomaly_tracker()
        test_video_analyzer()
        test_video_processor_synthetic()
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED ✓")
        print("="*60)
        return True
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
