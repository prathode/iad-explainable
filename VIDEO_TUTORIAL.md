# Video Processing Tutorial

## Introduction

This tutorial walks you through using the video anomaly detection system to analyze industrial product videos. You'll learn how to:

- Process video files, webcam feeds, and RTSP streams
- Configure temporal smoothing to reduce false positives
- Track anomalies across frames
- Generate comprehensive visualizations and reports

## Prerequisites

- Python 3.10+ with all dependencies installed
- Pre-trained anomaly detection model (PatchCore or EfficientAD)
- Video file or webcam for testing

## Quick Start: Processing a Video File

### Step 1: Prepare Your Environment

```bash
# Activate virtual environment
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Set environment variables (optional)
export VLM_BACKEND=mock  # Use mock for testing without API
export THRESHOLD_MULTIPLIER=0.85
```

### Step 2: Run the Application

```bash
python app.py
```

The UI will launch at `http://127.0.0.1:7860`.

### Step 3: Upload and Process

1. Navigate to the **"Video Processing"** tab
2. Upload a video file (MP4, AVI, MOV, MKV)
3. Configure settings:
   - **Target FPS**: Extract frames at this rate (default: 10)
   - **Smoothing Method**: Choose algorithm for temporal smoothing
     - `ema`: Exponential Moving Average (recommended)
     - `moving_average`: Simple sliding window
     - `median`: Robust median filter
     - `none`: No smoothing
   - **Smoothing Window**: Number of frames for smoothing (default: 5)
   - **Min Anomaly Frames**: Minimum consecutive anomaly frames to count as event (default: 3)
4. Click **"Process Video"**
5. Wait for processing to complete (progress bar shown)

### Step 4: Review Results

The results section displays:

- **Summary Statistics**:
  - Total frames processed
  - Anomaly rate (percentage of frames with anomalies)
  - Number of anomaly events detected
  - Average duration of anomaly events

- **Score Timeline**: Graph of anomaly scores over time (red line = smoothed, gray = raw)

- **Event Timeline**: Timeline showing when anomalies occurred (red bars)

- **Keyframe Gallery**: Representative frames from each detected anomaly event

## Understanding the Output

### Anomaly Events

An **anomaly event** is a continuous period where the anomaly score exceeds the threshold. The system uses temporal smoothing and a minimum frame requirement to avoid counting brief spikes as events.

Example:
```
Frame 0-9: Normal (score < threshold)
Frame 10-25: Anomaly (score > threshold) → Event 1 (16 frames)
Frame 26-50: Normal
Frame 51-80: Anomaly → Event 2 (30 frames)
```

### Smoothing Methods

**EMA (Exponential Moving Average)**
- Formula: `smoothed[i] = alpha * raw[i] + (1-alpha) * smoothed[i-1]`
- Alpha = `2 / (window + 1)`
- Gives more weight to recent frames while maintaining history
- Best for: Real-time applications, responsive smoothing

**Moving Average**
- Simple average of last N frames
- All frames weighted equally
- Best for: Batch processing, stable smoothing

**Median Filter**
- Takes median of last N frames
- Robust to outliers
- Best for: Noisy videos with occasional spikes

**None**
- No smoothing, use raw scores
- Useful for: Debugging, understanding raw model output

### Tracking

The **AnomalyTracker** associates anomalies across frames using IOU (Intersection over Union) matching. This allows:

- Assigning unique IDs to each anomaly region
- Tracking duration and evolution of anomalies
- Reducing duplicate detections

## Advanced Usage

### Using Webcam

Instead of uploading a file, you can use a webcam:

```python
from core.video import VideoProcessor

processor = VideoProcessor(
    smoothing_method="ema",
    smoothing_window=5,
    min_anomaly_frames=3
)

# Use webcam (source=0)
result, visuals = processor.process_video(
    source=0,  # Webcam
    target_fps=10,
    max_frames=100  # Stop after 100 frames
)
```

In the UI, select "Webcam" from the source dropdown (if implemented) or use the Python API directly.

### RTSP Streams

For IP cameras or streaming sources:

```python
result, visuals = processor.process_video(
    source="rtsp://username:password@camera-ip:554/stream",
    target_fps=5,
    progress_callback=lambda i, total: print(f"Processed {i}/{total} frames")
)
```

### Custom Configuration

Create a custom configuration object:

```python
from config.settings import Settings
from core.video import VideoProcessor

# Override settings
custom_settings = Settings(
    vlm_backend="mock",
    threshold_multiplier=0.90,
    video_smoothing_method="median",
    video_smoothing_window=7,
    video_min_anomaly_frames=5
)

processor = VideoProcessor(
    smoothing_method=custom_settings.video_smoothing_method,
    smoothing_window=custom_settings.video_smoothing_window,
    min_anomaly_frames=custom_settings.video_min_anomaly_frames,
    tracking_iou_threshold=0.5
)
```

### Batch Processing Multiple Videos

```python
import os
from pathlib import Path
from core.video import VideoProcessor

processor = VideoProcessor(smoothing_method="ema")

video_dir = Path("videos")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

for video_file in video_dir.glob("*.mp4"):
    print(f"Processing {video_file.name}...")

    result, visuals = processor.process_video(
        source=str(video_file),
        target_fps=10
    )

    # Save results
    video_name = video_file.stem
    video_output_dir = output_dir / video_name
    video_output_dir.mkdir(exist_ok=True)

    # Save visualizations
    if visuals["dashboard"]:
        visuals["dashboard"].save(video_output_dir / "dashboard.png")

    # Save analysis report
    report = result.to_dict()
    report["video_file"] = video_file.name
    import json
    with open(video_output_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"  Anomaly rate: {result.anomaly_rate:.2%}")
    print(f"  Events: {len(result.events)}")
```

### Programmatic Access to Results

The `VideoAnalysisResult` object provides:

```python
result, visuals = processor.process_video("video.mp4")

# Access statistics
print(f"Total frames: {result.total_frames}")
print(f"Anomaly rate: {result.anomaly_rate:.2%}")
print(f"Processing time: {result.processing_time:.2f}s")

# Access events
for i, event in enumerate(result.events, 1):
    print(f"Event {i}:")
    print(f"  Start frame: {event.start_frame}")
    print(f"  End frame: {event.end_frame}")
    print(f"  Duration: {event.duration:.2f}s")
    print(f"  Max score: {event.max_score:.4f}")
    print(f"  Avg score: {event.avg_score:.4f}")

# Access tracks
for track_id, track in result.tracks.items():
    print(f"Track {track_id}: {len(track.frames)} frames")
    print(f"  First bbox: {track.frames[0].bbox}")
    print(f"  Last bbox: {track.frames[-1].bbox}")
```

## Performance Tips

### 1. Reduce Frame Rate

Processing every frame is often unnecessary. Use `target_fps` to downsample:

```python
# Process at 5 FPS instead of 30 FPS (6x speedup)
result, _ = processor.process_video("video.mp4", target_fps=5)
```

### 2. Use Smoothing

Smoothing reduces false positives and can allow higher thresholds:

```python
# With EMA smoothing, you can be more confident in sustained anomalies
processor = VideoProcessor(
    smoothing_method="ema",
    smoothing_window=10,
    min_anomaly_frames=5
)
```

### 3. Limit Video Length

For long videos, process in chunks or limit frames:

```python
# Process only first 500 frames
result, _ = processor.process_video("long_video.mp4", max_frames=500)
```

### 4. Use Quantized Models

Quantized models are faster with minimal accuracy loss:

```bash
# Quantize your model first
python scripts/quantize.py --model-path models/Patchcore/bottle/... --method dynamic_int8

# Then use the quantized model in config
export MODEL_PATH=models/quantized/model.ckpt
```

### 5. Batch Frames

If you have a GPU, batching frames improves throughput:

```python
# The processor automatically batches frames when possible
# You can adjust batch size in the inference module
```

## Troubleshooting

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size or use CPU:
```python
# In config.py or environment
export BATCH_SIZE=4
export DEVICE=cpu
```

### Issue: "No anomaly events detected"

**Possible causes**:
- Threshold too high → lower `THRESHOLD_MULTIPLIER`
- Smoothing too aggressive → reduce `smoothing_window`
- `min_anomaly_frames` too high → reduce to 1 or 2
- Video contains no actual anomalies

**Debug**: Try with `smoothing_method="none"` and `min_anomaly_frames=1` to see raw scores.

### Issue: "Too many false positives"

**Solution**:
- Increase `THRESHOLD_MULTIPLIER` (e.g., 0.90 instead of 0.85)
- Use smoothing (EMA with window 5-10)
- Increase `min_anomaly_frames` to require sustained anomalies

### Issue: "Video processing is slow"

**Solutions**:
1. Reduce `target_fps` (e.g., 5 instead of 30)
2. Use quantized model
3. Limit video length or process in chunks
4. Ensure GPU is being used (`DEVICE=cuda`)

### Issue: "Webcam not working"

**Check**:
- Webcam not in use by another application
- Correct camera index (0 = default, 1, 2, ... for multiple cameras)
- On Windows, may need different backend: `cv2.VideoCapture(0, cv2.CAP_DSHOW)`

## Example: Complete Analysis Script

```python
#!/usr/bin/env python
"""
Complete video analysis with custom configuration and reporting.
"""

import os
import json
from datetime import datetime
from pathlib import Path
from core.video import VideoProcessor
from config.settings import Settings

def analyze_video(video_path, output_dir, settings):
    """Analyze a video and generate report."""

    # Create output directory
    video_name = Path(video_path).stem
    video_output = Path(output_dir) / video_name
    video_output.mkdir(parents=True, exist_ok=True)

    # Initialize processor
    processor = VideoProcessor(
        smoothing_method=settings.video_smoothing_method,
        smoothing_window=settings.video_smoothing_window,
        min_anomaly_frames=settings.video_min_anomaly_frames,
        tracking_iou_threshold=settings.video_tracking_iou_threshold
    )

    print(f"Analyzing: {video_path}")

    # Process video
    result, visuals = processor.process_video(
        source=video_path,
        target_fps=settings.video_target_fps,
        progress_callback=lambda i, total: print(f"  Frame {i}/{total}", end="\r")
    )

    # Save visualizations
    if visuals.get("dashboard"):
        visuals["dashboard"].save(video_output / "dashboard.png")
    if visuals.get("score_timeline"):
        visuals["score_timeline"].save(video_output / "score_timeline.png")
    if visuals.get("event_timeline"):
        visuals["event_timeline"].save(video_output / "event_timeline.png")

    # Generate report
    report = {
        "video_file": str(video_path),
        "timestamp": datetime.now().isoformat(),
        "settings": settings.model_dump(),
        "statistics": {
            "total_frames": result.total_frames,
            "processed_frames": result.processed_frames,
            "anomaly_rate": result.anomaly_rate,
            "processing_time_seconds": result.processing_time,
            "fps": result.processed_frames / result.processing_time if result.processing_time > 0 else 0
        },
        "events": [
            {
                "start_frame": e.start_frame,
                "end_frame": e.end_frame,
                "duration_seconds": e.duration,
                "max_score": e.max_score,
                "avg_score": e.avg_score
            }
            for e in result.events
        ],
        "tracks": {
            str(track_id): {
                "frames": len(track.frames),
                "duration_seconds": track.duration,
                "max_score": track.max_score
            }
            for track_id, track in result.tracks.items()
        }
    }

    # Save JSON report
    with open(video_output / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print(f"\n✓ Analysis complete: {video_output}")
    print(f"  Anomaly rate: {result.anomaly_rate:.2%}")
    print(f"  Events: {len(result.events)}")
    print(f"  Processing time: {result.processing_time:.2f}s")
    print(f"  Effective FPS: {result.processed_frames/result.processing_time:.1f}")

    return result, visuals


if __name__ == "__main__":
    # Load settings
    settings = Settings(
        vlm_backend="mock",
        video_smoothing_method="ema",
        video_smoothing_window=5,
        video_min_anomaly_frames=3,
        video_target_fps=10
    )

    # Analyze video
    analyze_video(
        video_path="sample_video.mp4",
        output_dir="analysis_results",
        settings=settings
    )
```

## Next Steps

- Integrate VLM explanations for video events (see `QUANTIZATION_GUIDE.md` for model optimization)
- Deploy to production (see `DEPLOYMENT.md`)
- Add custom models or VLM backends (see `ARCHITECTURE.md`)

## Additional Resources

- **Architecture**: See `ARCHITECTURE.md` for system design
- **Configuration**: See `config/settings.py` for all options
- **API Reference**: See docstrings in `core/video/` modules
- **Testing**: Run `python test_video.py` to verify video processing
