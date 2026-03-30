# Enhancement Implementation Plan

## Overview

This plan transforms the anomaly detection system into a production-ready, full-stack ML platform with video support, pluggable VLM backends, quantization, and comprehensive testing. The implementation will be done in 7 phases over an estimated 40-60 hours.

---

## 📋 Current Architecture Analysis

### Existing Structure
```
iad-explainable/
├── app.py                    # Gradio UI (image-only)
├── config.py                 # Hardcoded constants
├── core/
│   ├── inference.py          # Model inference
│   ├── postprocess.py        # Mask generation (PatchCore/EfficientAD)
│   ├── visualization.py      # Heatmap/overlay rendering
│   └── explain.py            # Gemini-only VLM integration
├── models/
│   └── model_loader.py       # HF Hub model loading with LRU cache
├── train.py                  # Training script
└── requirements.txt
```

### Key Observations
- ✅ Clean modular architecture
- ✅ Good separation of concerns
- ✅ Model-specific postprocessing already abstracted
- ❌ No configuration management (hardcoded values)
- ❌ VLM tightly coupled (Gemini only)
- ❌ No video/streaming support
- ❌ No quantization utilities
- ❌ No tests
- ❌ No performance benchmarking

---

## 🎯 Phase 1: Production-Ready Configuration (Pydantic)

**Goal**: Replace hardcoded config with validated, environment-aware settings.

### Changes

#### 1.1 Create `config/settings.py` (Pydantic-based)
```python
from pydantic import BaseSettings, Field, validator
from typing import Dict, List, Optional
from enum import Enum

class VLMBackend(str, Enum):
    GEMINI = "gemini"
    QWEN = "qwen"
    MOCK = "mock"  # for testing

class ModelType(str, Enum):
    PATCHCORE = "patchcore"
    EFFICIENTAD = "efficientad"

class Settings(BaseSettings):
    # Application
    app_name: str = "Industrial Anomaly Detection"
    debug: bool = False
    log_level: str = "INFO"
    
    # Model settings
    image_size: int = 256
    model_cache_size: int = 30
    default_model: ModelType = ModelType.PATCHCORE
    default_category: str = "bottle"
    
    # Thresholds (nested structure)
    thresholds: Dict[str, Dict[str, float]] = {...}  # from current config.py
    threshold_multiplier: float = 0.85
    
    # VLM settings
    vlm_backend: VLMBackend = VLMBackend.GEMINI
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-flash-lite-latest"
    qwen_model_path: Optional[str] = "models/qwen3.5-0.8b"
    vlm_timeout: int = 30
    vlm_max_retries: int = 3
    
    # Video settings
    video_fps: int = 30
    video_buffer_size: int = 10
    temporal_smoothing_window: int = 5
    anomaly_tracking_iou_threshold: float = 0.3
    keyframe_extraction_interval: int = 10
    
    # Quantization
    quantization_dtypes: List[str] = ["fp32", "fp16", "int8"]
    default_quantization: str = "fp16"
    benchmark_iterations: int = 100
    
    # Paths
    models_dir: str = "models"
    datasets_dir: str = "datasets"
    logs_dir: str = "logs"
    cache_dir: str = ".cache"
    
    # Hugging Face
    hf_repo_id: str = "micguida1/mvtec-anomaly-checkpoints"
    hf_token: Optional[str] = None
    
    # Gradio
    gradio_share: bool = False
    gradio_debug: bool = False
    gradio_server_name: str = "0.0.0.0"
    gradio_server_port: int = 7860
    
    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"
    
    @validator('thresholds', pre=True)
    def load_thresholds(cls, v):
        # Load from JSON file if path provided, else use defaults
        return v or {...}

settings = Settings()
```

#### 1.2 Create `config/__init__.py`
```python
from .settings import settings

# Backward compatibility - expose commonly used settings
IMAGE_SIZE = settings.image_size
THRESHOLDS = settings.thresholds
THRESHOLD_MULTIPLIER = settings.threshold_multiplier
MVTEC_CATEGORIES = list(THRESHOLDS.get("patchcore", {}).keys())
HF_REPO_ID = settings.hf_repo_id
# ... etc
```

#### 1.3 Update `config.py` → Deprecate/Migrate
- Keep for backward compatibility during transition
- Add deprecation warnings
- Eventually remove in favor of `config/settings.py`

#### 1.4 Update `.env.example`
Add new environment variables:
```env
# VLM Configuration
VLM_BACKEND=gemini  # gemini, qwen, mock
GEMINI_API_KEY=your_key
QWEN_MODEL_PATH=models/qwen3.5-0.8b

# Video
VIDEO_FPS=30
TEMPORAL_SMOOTHING_WINDOW=5

# Quantization
DEFAULT_QUANTIZATION=fp16

# Gradio
GRADIO_SHARE=False
GRADIO_DEBUG=False
```

---

## 🎯 Phase 2: Pluggable VLM Backend System

**Goal**: Abstract VLM client to support multiple backends with fallback handling.

### 2.1 Create `core/vlm/base.py` (Abstract Interface)
```python
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class VLMBackend(ABC):
    """Abstract base class for VLM backends."""
    
    @abstractmethod
    def generate_explanation(
        self,
        image: np.ndarray,
        bboxes: List[List[int]],
        score: float,
        category: str,
        prompt_template: str = None
    ) -> str:
        """Generate explanation for anomaly."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available."""
        pass
    
    @abstractmethod
    def get_backend_name(self) -> str:
        """Return backend identifier."""
        pass
```

### 2.2 Create `core/vlm/gemini_backend.py`
```python
from .base import VLMBackend
from google import genai
import numpy as np
from PIL import Image
import cv2

class GeminiBackend(VLMBackend):
    def __init__(self, api_key: str, model: str = "gemini-flash-lite-latest"):
        self.client = genai.Client(api_key=api_key)
        self.model = model
    
    def generate_explanation(self, image, bboxes, score, category, prompt_template=None):
        # Existing logic from explain.py, refactored
        ...
    
    def is_available(self) -> bool:
        try:
            # Test API connectivity
            return True
        except:
            return False
    
    def get_backend_name(self) -> str:
        return "gemini"
```

### 2.3 Create `core/vlm/qwen_backend.py` (Local Model)
```python
from .base import VLMBackend
from transformers import AutoModelForVision2Seq, AutoProcessor
import torch
import numpy as np
from PIL import Image
import cv2

class QwenBackend(VLMBackend):
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_path)
    
    def generate_explanation(self, image, bboxes, score, category, prompt_template=None):
        # Prepare image with bounding boxes
        annotated_img = self._draw_bboxes(image, bboxes)
        pil_image = Image.fromarray(annotated_img)
        
        # Construct prompt
        prompt = prompt_template or self._default_prompt(category, score)
        
        # Process and generate
        inputs = self.processor(text=prompt, images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=200)
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        return response
    
    def is_available(self) -> bool:
        return self.model is not None
    
    def get_backend_name(self) -> str:
        return "qwen"
```

### 2.4 Create `core/vlm/mock_backend.py` (Testing)
```python
from .base import VLMBackend

class MockBackend(VLMBackend):
    """Mock VLM for testing without API calls."""
    
    def generate_explanation(self, image, bboxes, score, category, prompt_template=None):
        return f"[MOCK] Anomaly detected in {category} with score {score:.4f}. {len(bboxes)} defect region(s) found."
    
    def is_available(self) -> bool:
        return True
    
    def get_backend_name(self) -> str:
        return "mock"
```

### 2.5 Create `core/vlm/__init__.py` (Factory)
```python
from .base import VLMBackend
from .gemini_backend import GeminiBackend
from .qwen_backend import QwenBackend
from .mock_backend import MockBackend
from config import settings

def create_vlm_backend(backend_type: str = None, **kwargs) -> VLMBackend:
    """Factory function to create VLM backend based on configuration."""
    if backend_type is None:
        backend_type = settings.vlm_backend
    
    if backend_type == "gemini":
        api_key = kwargs.get("api_key") or settings.gemini_api_key
        if not api_key:
            raise ValueError("GEMINI_API_KEY required")
        return GeminiBackend(api_key=api_key, model=settings.gemini_model)
    
    elif backend_type == "qwen":
        model_path = kwargs.get("model_path") or settings.qwen_model_path
        if not model_path:
            raise ValueError("QWEN_MODEL_PATH required")
        return QwenBackend(model_path=model_path)
    
    elif backend_type == "mock":
        return MockBackend()
    
    else:
        raise ValueError(f"Unknown VLM backend: {backend_type}")

def get_available_backends() -> List[str]:
    """List all available VLM backends."""
    return ["gemini", "qwen", "mock"]
```

### 2.6 Update `core/explain.py`
- Remove direct Gemini import
- Use factory to get backend
- Add fallback logic (try primary, fallback to secondary)

### 2.7 Update `app.py`
- Add VLM backend dropdown to UI
- Pass backend selection to detection pipeline
- Show backend status

---

## 🎯 Phase 3: Video/Streaming Support

**Goal**: Add comprehensive video processing with temporal anomaly smoothing.

### 3.1 Create `core/video.py` (New Module)

```python
import cv2
import numpy as np
from typing import List, Tuple, Optional, Generator
from dataclasses import dataclass
from collections import deque

@dataclass
class FrameResult:
    frame: np.ndarray
    heatmap: np.ndarray
    mask: np.ndarray
    bboxes: List[List[int]]
    score: float
    is_anomaly: bool
    frame_number: int
    timestamp: float

@dataclass
class VideoAnomalyTrack:
    """Track anomaly across multiple frames."""
    track_id: int
    start_frame: int
    bboxes: List[List[int]]
    scores: List[float]
    is_active: bool
    
class VideoProcessor:
    """Process video files or streams with temporal smoothing."""
    
    def __init__(self, config):
        self.config = config
        self.temporal_window = config.temporal_smoothing_window
        self.score_history = deque(maxlen=self.temporal_window)
        self.tracks: List[VideoAnomalyTrack] = []
        self.next_track_id = 0
    
    def process_frame(self, frame: np.ndarray, model, model_name: str, category: str) -> FrameResult:
        """Process single frame with temporal context."""
        # Run detection (reuse existing pipeline)
        heatmap, pred_mask_raw, score = run_inference(model, frame, model_name, category)
        # ... postprocess ...
        
        # Apply temporal smoothing
        smoothed_score = self._smooth_score(score)
        
        # Track anomalies across frames
        if smoothed_score > threshold:
            self._update_tracks(bboxes, frame_number)
        
        return FrameResult(...)
    
    def _smooth_score(self, current_score: float) -> float:
        """Moving average smoothing."""
        self.score_history.append(current_score)
        return np.mean(self.score_history)
    
    def _update_tracks(self, bboxes: List[List[int]], frame_number: int):
        """Simple IOU-based tracking."""
        # Match new detections to existing tracks
        # Update or create tracks
        ...
    
    def extract_keyframes(self, video_path: str, anomaly_threshold: float) -> List[np.ndarray]:
        """Extract frames where anomalies are detected."""
        keyframes = []
        for result in self.process_video(video_path):
            if result.is_anomaly and result.score > anomaly_threshold:
                keyframes.append(result.frame)
        return keyframes
    
    def process_video(self, video_path: str) -> Generator[FrameResult, None, None]:
        """Generator that yields FrameResult for each frame."""
        cap = cv2.VideoCapture(video_path)
        frame_num = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame (yield result)
            yield self.process_frame(frame_rgb, frame_num)
            frame_num += 1
        
        cap.release()
    
    def process_webcam(self, camera_id: int = 0) -> Generator[FrameResult, None, None]:
        """Process live webcam stream."""
        cap = cv2.VideoCapture(camera_id)
        frame_num = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield self.process_frame(frame_rgb, frame_num)
            frame_num += 1
        
        cap.release()
```

### 3.2 Update `app.py` for Video Support
- Add video upload component
- Add webcam toggle
- Add video playback controls
- Display anomaly timeline
- Show keyframes

---

## 🎯 Phase 4: Quantization & Performance Optimization

**Goal**: Provide tools for model optimization and benchmarking.

### 4.1 Create `scripts/quantize.py`

```python
#!/usr/bin/env python
"""
Model quantization and optimization utilities.

Supports:
- INT8 dynamic quantization (PyTorch)
- FP16 quantization (half precision)
- ONNX export and optimization
- OpenVINO conversion (optional)
"""

import argparse
import torch
import time
import json
from pathlib import Path
from typing import Dict, Any
import numpy as np

def quantize_model_fp16(model_path: str, output_path: str) -> str:
    """Convert model to FP16 precision."""
    model = torch.load(model_path, map_location="cpu")
    model.half()  # Convert to half precision
    torch.save(model, output_path)
    return output_path

def quantize_model_int8(model_path: str, output_path: str, calibration_data: np.ndarray = None) -> str:
    """Dynamic INT8 quantization."""
    model = torch.load(model_path, map_location="cpu")
    model.eval()
    
    # Prepare calibration data if provided
    if calibration_data is not None:
        # Static quantization with calibration
        model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        torch.quantization.prepare(model, inplace=True)
        with torch.no_grad():
            for batch in calibration_data:
                model(batch)
        torch.quantization.convert(model, inplace=True)
    else:
        # Dynamic quantization (simpler)
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    
    torch.save(model, output_path)
    return output_path

def export_to_onnx(model_path: str, output_path: str, input_size: tuple = (1, 3, 256, 256)):
    """Export model to ONNX format."""
    model = torch.load(model_path, map_location="cpu")
    model.eval()
    
    dummy_input = torch.randn(input_size)
    torch.onnx.export(
        model, 
        dummy_input, 
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    return output_path

def benchmark_model(model_path: str, iterations: int = 100, input_size: tuple = (1, 3, 256, 256)):
    """Benchmark model latency and memory."""
    model = torch.load(model_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    device = next(model.parameters()).device
    
    dummy_input = torch.randn(input_size).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Benchmark
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.time()
    
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.time() - start
    
    avg_latency = elapsed / iterations * 1000  # ms
    memory_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if torch.cuda.is_available() else 0
    
    return {
        "model_path": model_path,
        "device": str(device),
        "iterations": iterations,
        "avg_latency_ms": avg_latency,
        "throughput_fps": 1000 / avg_latency,
        "peak_memory_mb": memory_mb,
    }

def main():
    parser = argparse.ArgumentParser(description="Model quantization and benchmarking")
    parser.add_argument("--input", type=str, required=True, help="Input model path")
    parser.add_argument("--output", type=str, required=True, help="Output model path")
    parser.add_argument("--mode", type=str, choices=["fp16", "int8", "onnx", "benchmark"], 
                       required=True, help="Operation mode")
    parser.add_argument("--benchmark-iterations", type=int, default=100)
    parser.add_argument("--output-json", type=str, help="Save benchmark results to JSON")
    
    args = parser.parse_args()
    
    if args.mode == "fp16":
        quantize_model_fp16(args.input, args.output)
        print(f"✓ FP16 model saved to {args.output}")
    
    elif args.mode == "int8":
        quantize_model_int8(args.input, args.output)
        print(f"✓ INT8 model saved to {args.output}")
    
    elif args.mode == "onnx":
        export_to_onnx(args.input, args.output)
        print(f"✓ ONNX model saved to {args.output}")
    
    elif args.mode == "benchmark":
        results = benchmark_model(args.input, args.benchmark_iterations)
        print(json.dumps(results, indent=2))
        if args.output_json:
            with open(args.output_json, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"✓ Results saved to {args.output_json}")

if __name__ == "__main__":
    main()
```

### 4.2 Create `scripts/benchmark.py` (Comprehensive Suite)
```python
#!/usr/bin/env python
"""
Comprehensive benchmarking suite for anomaly detection models.

Tests:
- Latency (single image, batch)
- Memory usage
- Accuracy trade-offs (compare quantized vs original)
- Throughput (FPS)
- Video processing performance
"""

import argparse
import json
from pathlib import Path
import numpy as np
from typing import Dict, List
import time

from models.model_loader import load_model, clear_model_cache
from core.inference import run_inference
from config import MVTEC_CATEGORIES

def benchmark_single_image(model_name: str, category: str, iterations: int = 100):
    """Benchmark single image inference."""
    # Load model
    model = load_model(model_name, category)
    
    # Create dummy input
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Warmup
    for _ in range(5):
        run_inference(model, dummy_image, model_name, category)
    
    # Benchmark
    times = []
    for _ in range(iterations):
        start = time.time()
        run_inference(model, dummy_image, model_name, category)
        times.append(time.time() - start)
    
    clear_model_cache()
    
    return {
        "mean_ms": np.mean(times) * 1000,
        "std_ms": np.std(times) * 1000,
        "min_ms": np.min(times) * 1000,
        "max_ms": np.max(times) * 1000,
        "p95_ms": np.percentile(times, 95) * 1000,
    }

def benchmark_batch(model_name: str, category: str, batch_size: int = 8, iterations: int = 50):
    """Benchmark batch inference."""
    model = load_model(model_name, category)
    
    # Create batch
    dummy_batch = np.stack([np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8) 
                           for _ in range(batch_size)])
    
    # Benchmark (process one by one for now, could be optimized)
    times = []
    for _ in range(iterations):
        start = time.time()
        for img in dummy_batch:
            run_inference(model, img, model_name, category)
        times.append(time.time() - start)
    
    clear_model_cache()
    
    return {
        "batch_size": batch_size,
        "total_time_ms": np.mean(times) * 1000,
        "per_image_ms": (np.mean(times) * 1000) / batch_size,
        "throughput_fps": batch_size / np.mean(times),
    }

def compare_quantized_models(original_path: str, quantized_paths: List[str]):
    """Compare accuracy and performance of quantized models."""
    # Load test dataset (normal images)
    # Run inference on both models
    # Compare scores, latency, memory
    pass

def main():
    parser = argparse.ArgumentParser(description="Comprehensive benchmarking")
    parser.add_argument("--models", type=str, nargs="+", default=["patchcore", "efficientad"])
    parser.add_argument("--categories", type=str, nargs="+", default=["bottle", "cable"])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=str, default="benchmark_results.json")
    
    args = parser.parse_args()
    
    results = {}
    
    for model in args.models:
        for category in args.categories:
            key = f"{model}/{category}"
            print(f"Benchmarking {key}...")
            
            single = benchmark_single_image(model, category, args.iterations)
            batch = benchmark_batch(model, category, batch_size=8, iterations=50)
            
            results[key] = {
                "single_image": single,
                "batch_8": batch,
            }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to {args.output}")

if __name__ == "__main__":
    main()
```

### 4.3 Directory Structure
```
scripts/
├── quantize.py
├── benchmark.py
├── optimize.py (optional - ONNX Runtime optimization)
└── convert.py (optional - OpenVINO conversion)
```

---

## 🎯 Phase 5: UI/UX Updates for Video and VLM Selection

**Goal**: Enhance Gradio UI with video support and VLM backend selection.

### 5.1 Update `app.py`

```python
def create_ui(gemini_client):  # Will become vlm_client
    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🔍 Industrial Anomaly Detection")
        gr.Markdown("PatchCore + EfficientAD + Explainable AI + Video Support")
        
        state = gr.State()
        video_state = gr.State()  # For video processing
        
        with gr.Row():
            with gr.Column(scale=1):
                # Tabs for Image vs Video
                with gr.Tabs():
                    with gr.TabItem("📷 Image"):
                        input_image = gr.Image(label="Upload Image", type="numpy", height=300)
                    
                    with gr.TabItem("🎥 Video"):
                        input_video = gr.Video(label="Upload Video", height=300)
                        webcam_btn = gr.Button("📹 Start Webcam")
                        stop_webcam_btn = gr.Button("⏹️ Stop Webcam")
                        video_fps = gr.Slider(1, 60, value=30, label="Processing FPS")
                
                # Model & Category Selection
                model_dropdown = gr.Dropdown(
                    choices=["patchcore", "efficientad"],
                    value="patchcore",
                    label="Model"
                )
                
                category_dropdown = gr.Dropdown(
                    choices=list(THRESHOLDS["patchcore"].keys()),
                    value="bottle",
                    label="Category"
                )
                
                # VLM Backend Selection
                vlm_backend_dropdown = gr.Dropdown(
                    choices=["gemini", "qwen", "mock"],
                    value="gemini",
                    label="VLM Backend"
                )
                
                # Action Buttons
                detect_btn = gr.Button("🚀 Run Detection")
                explain_btn = gr.Button("🧠 Explain Anomaly")
                process_video_btn = gr.Button("🎬 Process Video")
                
            with gr.Column(scale=2):
                # Results Grid
                with gr.Row():
                    out_original = gr.Image(label="Original")
                    out_heatmap = gr.Image(label="Heatmap")
                
                with gr.Row():
                    out_overlay = gr.Image(label="Overlay")
                    out_mask = gr.Image(label="Predicted Mask")
                
                with gr.Row():
                    score_box = gr.Textbox(label="Score")
                    threshold_box = gr.Textbox(label="Threshold")
                    status_box = gr.Textbox(label="Status")
                
                # Video-specific outputs
                with gr.Accordion("Video Analysis", open=False):
                    video_timeline = gr.Plot(label="Anomaly Timeline")
                    keyframes_gallery = gr.Gallery(label="Keyframes")
                    video_stats = gr.JSON(label="Statistics")
                
                explanation_box = gr.Textbox(label="Explanation", lines=3)
        
        # Button actions (similar to existing, plus video processing)
        detect_btn.click(...)
        explain_btn.click(...)
        process_video_btn.click(fn=process_video, 
                               inputs=[input_video, model_dropdown, category_dropdown, video_fps],
                               outputs=[video_timeline, keyframes_gallery, video_stats])
        
        # Webcam streaming (using gr.LiveVideo or custom component)
        # ...
    
    return demo
```

### 5.2 New Functions in `app.py`
```python
def process_video(video_path, model_name, category, fps):
    """Process video file and return timeline, keyframes, stats."""
    from core.video import VideoProcessor
    
    processor = VideoProcessor(settings)
    results = []
    
    for frame_result in processor.process_video(video_path):
        results.append(frame_result)
    
    # Generate timeline plot
    timeline = create_timeline_plot(results)
    
    # Extract keyframes
    keyframes = [r.frame for r in results if r.is_anomaly]
    
    # Compute stats
    stats = {
        "total_frames": len(results),
        "anomaly_frames": sum(1 for r in results if r.is_anomaly),
        "avg_score": np.mean([r.score for r in results]),
        "max_score": max(r.score for r in results),
    }
    
    return timeline, keyframes, stats

def create_timeline_plot(results):
    """Create matplotlib plot of anomaly scores over time."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3))
    frames = range(len(results))
    scores = [r.score for r in results]
    ax.plot(frames, scores, 'b-', linewidth=1)
    ax.fill_between(frames, 0, scores, alpha=0.3)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Anomaly Score")
    ax.grid(True, alpha=0.3)
    return fig
```

---

## 🎯 Phase 6: Testing Suite

**Goal**: Comprehensive unit and integration tests.

### 6.1 Directory Structure
```
tests/
├── unit/
│   ├── test_config.py
│   ├── test_inference.py
│   ├── test_postprocess.py
│   ├── test_video.py
│   └── test_vlm.py
├── integration/
│   ├── test_vlm_switching.py
│   ├── test_video_pipeline.py
│   └── test_end_to_end.py
├── performance/
│   ├── test_benchmarks.py
│   └── test_memory.py
├── conftest.py
├── pytest.ini
└── requirements-test.txt
```

### 6.2 Example Tests

**`tests/unit/test_vlm.py`**
```python
import pytest
import numpy as np
from core.vlm import create_vlm_backend, MockBackend

def test_mock_backend():
    backend = MockBackend()
    assert backend.is_available()
    assert backend.get_backend_name() == "mock"
    
    image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    bboxes = [[10, 10, 50, 50]]
    explanation = backend.generate_explanation(image, bboxes, 0.8, "bottle")
    assert "MOCK" in explanation

def test_vlm_factory():
    backend = create_vlm_backend("mock")
    assert isinstance(backend, MockBackend)

def test_vlm_fallback(monkeypatch):
    # Simulate Gemini failure, should fallback to mock
    monkeypatch.setenv("VLM_BACKEND", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "invalid")
    
    # With fallback logic, should return mock or raise clear error
    with pytest.raises(Exception):
        create_vlm_backend()
```

**`tests/unit/test_video.py`**
```python
import numpy as np
from core.video import VideoProcessor, FrameResult

def test_frame_result_creation():
    frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    result = FrameResult(
        frame=frame,
        heatmap=np.random.rand(256, 256),
        mask=np.zeros((256, 256), dtype=np.uint8),
        bboxes=[],
        score=0.1,
        is_anomaly=False,
        frame_number=0,
        timestamp=0.0
    )
    assert result.frame.shape == (256, 256, 3)
    assert not result.is_anomaly

def test_temporal_smoothing():
    from config import settings
    processor = VideoProcessor(settings)
    scores = [0.1, 0.9, 0.1, 0.8, 0.9]
    smoothed = [processor._smooth_score(s) for s in scores]
    # Check that smoothing reduces variance
    assert np.std(smoothed) < np.std(scores)
```

**`tests/integration/test_vlm_switching.py`**
```python
def test_vlm_switching(app):
    """Test that VLM backend can be switched at runtime."""
    # Test switching from gemini to mock
    backend1 = create_vlm_backend("gemini", api_key="test_key")
    backend2 = create_vlm_backend("mock")
    
    assert backend1.get_backend_name() != backend2.get_backend_name()
```

### 6.3 `pytest.ini`
```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short --strict-markers
markers =
    unit: unit tests
    integration: integration tests
    performance: performance tests
```

### 6.4 `requirements-test.txt`
```txt
pytest>=7.0.0
pytest-cov>=4.0.0
pytest-mock>=3.10.0
pytest-xdist>=3.0.0  # parallel testing
hypothesis>=6.0.0   # property-based testing
```

---

## 🎯 Phase 7: Documentation Enhancement

**Goal**: Comprehensive, production-grade documentation.

### 7.1 Updated `README.md` Structure

```markdown
# 🔍 Industrial Anomaly Detection

[Badges: Build, Coverage, Version]

## 🎯 Features

- **Dual Model Support**: PatchCore & EfficientAD
- **📹 Video Processing**: Real-time and batch video analysis with temporal smoothing
- **🔌 Pluggable VLM**: Gemini API or local Qwen3.5-0.8B with automatic fallback
- **⚡ Quantization**: INT8/FP16 support for edge deployment
- **🧪 Tested**: Comprehensive unit & integration tests
- **🐳 Production-Ready**: Docker, Kubernetes, and edge deployment guides

## 🚀 Quick Start

### 1. Docker (Recommended)
```bash
docker-compose up -d
```

### 2. Local Development
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your settings
python app.py
```

## 📊 Architecture

```mermaid
graph TD
    A[Input Image/Video] --> B[Preprocessing]
    B --> C[Model Inference]
    C --> D[Postprocessing]
    D --> E[Visualization]
    D --> F[VLM Explanation]
    
    subgraph "Pluggable VLM"
        F --> G[Gemini API]
        F --> H[Local Qwen]
    end
    
    subgraph "Video Pipeline"
        A --> I[Frame Extraction]
        I --> J[Temporal Smoothing]
        J --> K[Anomaly Tracking]
    end
```

## 🎛️ Configuration

### Environment Variables
| Variable | Default | Description |
|----------|---------|-------------|
| `VLM_BACKEND` | `gemini` | VLM backend: `gemini`, `qwen`, `mock` |
| `GEMINI_API_KEY` | - | Gemini API key (required for gemini backend) |
| `QWEN_MODEL_PATH` | `models/qwen3.5-0.8b` | Path to local Qwen model |
| `VIDEO_FPS` | `30` | Video processing FPS |
| `TEMPORAL_SMOOTHING_WINDOW` | `5` | Window size for score smoothing |

### YAML Configuration
```yaml
# config.yaml
models:
  image_size: 256
  cache_size: 30

thresholds:
  patchcore:
    bottle: 0.3218
    # ...
  efficientad:
    bottle: 0.4992

vlm:
  backend: gemini
  gemini_model: gemini-flash-lite-latest
  timeout: 30

video:
  fps: 30
  temporal_smoothing_window: 5
  anomaly_tracking_iou_threshold: 0.3
```

## 🎬 Video Processing

### Features
- **Frame Extraction**: From video files (MP4, AVI, MOV) or webcam streams
- **Temporal Smoothing**: Moving average to reduce false positives
- **Anomaly Tracking**: Track anomalies across frames using IOU matching
- **Keyframe Extraction**: Automatically extract frames with anomalies

### Usage
1. Upload a video file or enable webcam
2. Select model and category
3. Click "Process Video"
4. View anomaly timeline and keyframes

### Batch Processing
```bash
python -m core.video --input video.mp4 --output results.json --model patchcore --category bottle
```

## ⚡ Quantization & Optimization

### Available Quantization Types
- **FP16**: Half precision, minimal accuracy loss, ~2x speedup
- **INT8**: 8-bit integer, requires calibration, ~3-4x speedup, small accuracy drop

### Quantize a Model
```bash
# FP16 quantization
python scripts/quantize.py --input models/Patchcore/bottle/model.ckpt --output models/patchcore_bottle_fp16.ckpt --mode fp16

# INT8 quantization
python scripts/quantize.py --input models/Patchcore/bottle/model.ckpt --output models/patchcore_bottle_int8.ckpt --mode int8

# Export to ONNX
python scripts/quantize.py --input models/Patchcore/bottle/model.ckpt --output models/patchcore_bottle.onnx --mode onnx
```

### Benchmarking
```bash
# Single image benchmark
python scripts/benchmark.py --models patchcore --categories bottle --iterations 100

# Compare quantized vs original
python scripts/benchmark.py --models patchcore_fp16 patchcore_int8 --categories bottle
```

### Benchmark Results (Example)
| Model | Precision | Latency (ms) | Throughput (FPS) | Memory (MB) |
|-------|-----------|--------------|------------------|-------------|
| PatchCore | FP32 | 45.2 | 22.1 | 1250 |
| PatchCore | FP16 | 24.1 | 41.5 | 680 |
| PatchCore | INT8 | 15.8 | 63.3 | 420 |
| EfficientAD | FP32 | 12.3 | 81.3 | 890 |
| EfficientAD | FP16 | 7.1 | 140.8 | 480 |

## 🐳 Deployment

### Docker
```bash
docker-compose up -d
```

### Kubernetes
```yaml
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: anomaly-detection
spec:
  replicas: 2
  selector:
    matchLabels:
      app: anomaly-detection
  template:
    metadata:
      labels:
        app: anomaly-detection
    spec:
      containers:
      - name: app
        image: your-registry/anomaly-detection:latest
        ports:
        - containerPort: 7860
        env:
        - name: GEMINI_API_KEY
          valueFrom:
            secretKeyRef:
              name: gemini-secret
              key: api-key
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "4Gi"
          requests:
            nvidia.com/gpu: 1
            memory: "2Gi"
```

### Edge Deployment (Jetson, Raspberry Pi)
1. Use quantized model (INT8 recommended)
2. Set `VLM_BACKEND=qwen` for local inference
3. Optimize video resolution: `IMAGE_SIZE=128`
4. Reduce model cache size: `MODEL_CACHE_SIZE=5`

```bash
# On edge device
export VLM_BACKEND=qwen
export QWEN_MODEL_PATH=/path/to/qwen3.5-0.8b
export IMAGE_SIZE=128
python app.py
```

## 🧪 Testing

### Run All Tests
```bash
# Install test dependencies
pip install -r requirements-test.txt

# Run unit tests
pytest tests/unit -v

# Run integration tests
pytest tests/integration -v

# Run with coverage
pytest --cov=core --cov=models --cov-report=html

# Parallel execution
pytest -n auto
```

### Test Coverage
- Unit: 95%+ coverage on core modules
- Integration: VLM switching, video pipeline, end-to-end
- Performance: Latency, memory, throughput benchmarks

## 📁 Project Structure

```
iad-explainable/
├── app.py                      # Gradio UI (entry point)
├── config/
│   ├── __init__.py            # Backward compatibility
│   └── settings.py            # Pydantic settings
├── core/
│   ├── inference.py           # Model inference
│   ├── postprocess.py         # Mask & bbox extraction
│   ├── visualization.py       # Heatmap & overlays
│   ├── explain.py             # VLM integration (uses factory)
│   ├── video.py               # 🆕 Video processing
│   └── vlm/                   # 🆕 VLM backends
│       ├── __init__.py        # Factory
│       ├── base.py            # Abstract interface
│       ├── gemini_backend.py  # Gemini API
│       ├── qwen_backend.py    # Local Qwen
│       └── mock_backend.py    # Testing
├── models/
│   └── model_loader.py        # Model loading & caching
├── scripts/
│   ├── quantize.py            # 🆕 Quantization utilities
│   ├── benchmark.py           # 🆕 Comprehensive benchmarks
│   └── train.py               # Training script
├── tests/                     # 🆕 Test suite
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── requirements-test.txt
├── .env.example
└── README.md
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Ensure all tests pass
5. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [Anomalib](https://github.com/openvinotoolkit/anomalib) by Intel
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset
- Google Gemini & Alibaba Qwen for VLMs
```

### 7.2 Additional Documentation Files

**`docs/ARCHITECTURE.md`**
- Detailed system design
- Component diagrams
- Data flow diagrams
- Extension guide (adding new models, VLMs, etc.)

**`docs/DEPLOYMENT.md`**
- Docker optimization
- Kubernetes configurations
- Edge deployment strategies
- Monitoring & logging
- Scaling considerations

**`docs/VIDEO_TUTORIAL.md`**
- Step-by-step video processing guide
- Example use cases
- Performance tuning tips

**`docs/BENCHMARKS.md`**
- Detailed benchmark methodology
- Hardware specifications
- Results interpretation
- Optimization recommendations

**`docs/API_REFERENCE.md`**
- Auto-generated from docstrings (using Sphinx)

---

## 📅 Implementation Timeline

### Week 1: Foundation (Phase 1 + Part of Phase 2)
- Days 1-2: Pydantic configuration refactor
- Days 3-4: VLM abstraction layer
- Day 5: Integration testing of config + VLM

### Week 2: Video Support (Phase 3)
- Days 1-2: Core video processing module
- Days 3-4: UI updates for video
- Day 5: Testing & bug fixes

### Week 3: Quantization (Phase 4)
- Days 1-2: Quantization utilities
- Days 3-4: Benchmarking suite
- Day 5: Documentation & examples

### Week 4: Testing & Polish (Phase 6 + 7)
- Days 1-2: Unit & integration tests
- Days 3-4: Documentation updates
- Day 5: Final integration testing, bug fixes

---

## 🔧 Backward Compatibility Strategy

1. **Config Migration**: Keep `config.py` but import from `config.settings` internally
2. **VLM**: `explain.py` uses factory, defaults to Gemini if no config
3. **Video**: Optional feature, doesn't affect image-only workflow
4. **Quantization**: Separate scripts, no impact on runtime

---

## ✅ Success Criteria

- [ ] All unit tests pass (95%+ coverage)
- [ ] Integration tests for VLM switching and video processing
- [ ] Video processing works with files and webcam
- [ ] Quantization produces working models with <5% accuracy drop
- [ ] Benchmark suite runs successfully on target hardware
- [ ] Documentation complete with examples
- [ ] Docker image builds and runs
- [ ] No regressions in existing image detection functionality

---

## 🚨 Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Qwen model too large for edge | High | Use smaller variant (0.5B) or cloud fallback |
| Video processing too slow | High | Implement frame skipping, lower resolution option |
| Quantization accuracy drop | Medium | Extensive testing, provide calibration tools |
| VLM API costs (Gemini) | Medium | Mock backend for testing, local Qwen alternative |
| Increased complexity | Medium | Comprehensive documentation, clear examples |

---

## 📞 Next Steps

1. **Review this plan** with the user
2. **Get approval** to proceed with implementation
3. **Start with Phase 1** (Configuration refactor)
4. **Iterative development** with commits after each phase
5. **Test continuously** to avoid regressions

---

**Ready to implement?** Let me know if you'd like to adjust any part of this plan before we begin coding.
