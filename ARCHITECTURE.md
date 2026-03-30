# System Architecture

## Overview

The Industrial Anomaly Detection system is a production-ready, modular platform for detecting visual anomalies in industrial products. It combines state-of-the-art deep learning models (PatchCore & EfficientAD) with explainable AI (VLM backends) and supports both image and video inputs.

## Key Design Principles

- **Modularity**: Clean separation of concerns with pluggable components
- **Extensibility**: Easy to add new models, VLM backends, or video processing algorithms
- **Production-Ready**: Type-safe configuration, comprehensive testing, error handling
- **Performance**: Quantization support, temporal smoothing, efficient inference
- **Explainability**: Multiple VLM backends for human-readable defect explanations

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         User Interface Layer                        │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    Gradio Web UI (app.py)                    │  │
│  │  • Image Detection Tab  • Video Processing Tab  • Config Tab │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Application Layer                             │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              Configuration Management (config/)              │  │
│  │  • Pydantic Settings  • Environment Variables  • YAML Config │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                VLM Backend Factory (core/vlm/)              │  │
│  │  • Abstract Interface  • Gemini  • Qwen  • Mock (testing)   │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Core Processing Layer                         │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────┐ │
│  │   Inference  │  │ Postprocess  │  │    Visualization        │ │
│  │  (inference) │  │ (postprocess)│  │   (visualization)       │ │
│  └──────────────┘  └──────────────┘  └─────────────────────────┘ │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              Video Processing Pipeline (core/video/)        │  │
│  │  • Frame Extraction  • Temporal Smoothing  • Tracking       │ │
│  │  • Analysis  • Visualization                                │ │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Model Layer                                   │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              Model Loader (models/model_loader.py)          │  │
│  │  • Hugging Face Hub Integration  • Caching  • Lazy Loading  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              Pre-trained Models (anomalib)                  │  │
│  │  • PatchCore  • EfficientAD                                 │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Deployment Layer                              │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────┐ │
│  │   Docker     │  │  Quantize    │  │   Benchmarking         │ │
│  │ (Dockerfile) │  │(scripts/quantize.py)│(scripts/benchmark.py)│ │
│  └──────────────┘  └──────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Configuration Management (`config/`)

**Purpose**: Centralized, type-safe configuration with validation.

**Key Files**:
- `settings.py`: Pydantic v2 `BaseSettings` class with field validation
- `__init__.py`: Backward compatibility layer re-exporting old constants

**Features**:
- Environment variable support with `APP_` prefix
- YAML configuration file support
- Validation for numeric ranges, string patterns
- Deprecation warnings for old API usage
- Singleton pattern for global access

**Example**:
```python
from config import settings

# Access typed settings
vlm_backend = settings.vlm_backend  # "gemini", "qwen", or "mock"
threshold_mult = settings.threshold_multiplier  # 0.85 (validated: 0.1-2.0)
```

### 2. VLM Backend System (`core/vlm/`)

**Purpose**: Pluggable architecture for multiple Vision-Language Models.

**Design Pattern**: Abstract Factory with lazy imports.

**Components**:
- `base.py`: Abstract `VLMBackend` class defining interface
- `gemini_backend.py`: Google Gemini API implementation with retry logic
- `qwen_backend.py`: Local Qwen2.5-VL via Transformers
- `mock_backend.py`: Deterministic mock for testing
- `__init__.py`: Factory functions `create_vlm_backend()` and `create_backend_with_fallback()`

**Interface**:
```python
class VLMBackend(ABC):
    @abstractmethod
    def generate_explanation(self, image, bboxes, score, category) -> str: ...

    @abstractmethod
    def health_check(self) -> dict: ...

    @abstractmethod
    def get_metadata(self) -> dict: ...
```

**Factory Pattern**:
```python
from core.vlm import create_vlm_backend

# Automatic backend selection from config
backend = create_vlm_backend()  # Uses settings.vlm_backend

# With fallback
backend = create_backend_with_fallback(
    primary="qwen",
    fallback="mock"
)
```

**Lazy Imports**: QwenBackend only imports torch when instantiated, avoiding dependency requirements unless used.

### 3. Core Processing (`core/`)

#### Inference (`inference.py`)
- Image preprocessing (resize, normalize)
- Model-specific preprocessing
- Forward pass through anomaly detection model
- Returns heatmap, raw mask, anomaly score

#### Postprocessing (`postprocess.py`)
- Heatmap normalization and thresholding
- Contour extraction and filtering
- Bounding box generation
- Model-specific logic (PatchCore vs EfficientAD)

#### Visualization (`visualization.py`)
- Heatmap rendering with colormap
- Overlay creation (heatmap on original)
- Mask visualization
- Bounding box drawing

#### Explanation (`explain.py`)
- Integrates VLM backend
- Formats prompts with anomaly metadata
- Returns human-readable explanations

### 4. Video Processing (`core/video/`)

**Purpose**: End-to-end video anomaly detection with temporal analysis.

**Pipeline**:
```
FrameExtractor → FrameProcessor → TemporalSmoother → AnomalyTracker → VideoAnalyzer → VideoVisualizer
```

**Components**:

- **`extractor.py` - FrameExtractor**
  - Supports video files (MP4, AVI, MOV, MKV)
  - Webcam capture (`source=0`)
  - RTSP streams (`source="rtsp://..."`)
  - FPS control and frame sampling
  - Keyframe extraction

- **`processor.py` - FrameProcessor**
  - Processes single frames through existing inference pipeline
  - Returns `FrameResult` with heatmap, mask, bboxes, score
  - Handles errors gracefully

- **`smoothing.py` - TemporalSmoother & MultiThresholdSmoother**
  - **EMA (Exponential Moving Average)**: Smooths scores with decay
  - **Moving Average**: Simple sliding window average
  - **Median Filter**: Robust to outliers
  - **Multi-threshold hysteresis**: Prevents flickering by requiring sustained anomaly

- **`tracker.py` - AnomalyTracker**
  - IOU-based matching of anomalies across frames
  - Track lifecycle management (new, active, ended)
  - Non-Maximum Suppression (NMS) for overlapping boxes
  - Returns `Track` objects with ID, bboxes, scores, duration

- **`analyzer.py` - VideoAnalyzer**
  - Computes statistics: anomaly rate, event count, durations
  - Detects anomaly events (continuous anomaly periods)
  - Returns `VideoAnalysisResult` with comprehensive metrics

- **`visualizer.py` - VideoVisualizer**
  - Score timeline plot (per-frame anomaly scores)
  - Event timeline (anomaly periods highlighted)
  - Keyframe gallery (representative frames from each event)
  - Dashboard summary (text + plots)
  - Saves plots to files or returns PIL images

- **`video.py` - VideoProcessor**
  - Main orchestrator combining all components
  - Configurable pipeline (enable/disable smoothing, tracking)
  - Progress callback support for UI updates
  - Returns `VideoAnalysisResult` and visualizations

**Example Usage**:
```python
from core.video import VideoProcessor

processor = VideoProcessor(
    smoothing_method="ema",  # or "moving_average", "median"
    smoothing_window=5,
    tracking_iou_threshold=0.5,
    min_anomaly_frames=3
)

result, visuals = processor.process_video(
    source="video.mp4",
    target_fps=10,
    progress_callback=lambda i, total: print(f"{i}/{total}")
)

print(f"Anomaly rate: {result.anomaly_rate:.2%}")
print(f"Events detected: {len(result.events)}")
```

### 5. Model Management (`models/model_loader.py`)

**Purpose**: Lazy loading and caching of pre-trained models.

**Features**:
- Downloads from Hugging Face Hub if not cached
- Caches models in memory to avoid reloading
- Supports both PatchCore and EfficientAD
- Automatic device placement (CUDA if available)

**Usage**:
```python
from models.model_loader import load_model, clear_model_cache

model = load_model("patchcore", "bottle")  # Cached after first load
# ... use model ...
clear_model_cache()  # Free memory
```

### 6. Quantization & Benchmarking (`scripts/`)

#### `quantize.py`
- **Dynamic INT8**: No calibration needed, runtime quantization
- **Static INT8**: Requires calibration dataset, better accuracy
- **FP16**: Half-precision conversion
- **ONNX Export**: Cross-platform deployment
- **Benchmarking**: Compares original vs quantized models
- **Metadata**: Saves quantization config alongside model

**CLI**:
```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method dynamic_int8 \
    --output models/quantized/
```

#### `benchmark.py`
- Measures latency (avg, p50, p95, p99)
- Measures throughput (FPS)
- Tracks memory usage (CPU/GPU)
- Compares multiple configurations
- Generates JSON reports with summary tables

**CLI**:
```bash
python scripts/benchmark.py \
    --model models/quantized/model.ckpt \
    --iterations 100 \
    --batch-sizes 1 4 8 16 \
    --output benchmark_report.json
```

### 7. UI Layer (`app.py`)

**Gradio Interface** with three tabs:

1. **Image Detection Tab**
   - Upload image
   - Select model (PatchCore/EfficientAD)
   - Select category (15 MVTec AD categories)
   - Run detection → shows original, heatmap, overlay, mask, score, threshold, status
   - Explain button → VLM-generated explanation

2. **Video Processing Tab**
   - Upload video or use webcam
   - Configure: target FPS, smoothing method, tracking threshold
   - Progress bar during processing
   - Results: summary stats, score timeline, event timeline, keyframe gallery
   - Download visualizations

3. **Configuration Tab**
   - VLM backend selector (Gemini/Qwen/Mock)
   - Display current settings
   - Test VLM connection button
   - Environment variable status

**Features**:
- Real-time progress updates
- Error handling with user-friendly messages
- Responsive layout with columns
- Theme customization (Soft theme)

## Data Flow

### Image Detection Flow
```
1. User uploads image → Gradio Image component
2. Click "Run Detection" → detect() function
   ├─ Load model (cached)
   ├─ Preprocess image (resize to IMAGE_SIZE)
   ├─ Run inference → heatmap, raw_mask, score
   ├─ Postprocess → final_mask, bboxes
   └─ Create visuals → original, heatmap, overlay, mask
3. Display results in UI
4. Click "Explain" → explain() function
   ├─ Get VLM backend from config
   ├─ Format prompt with image, bboxes, score, category
   └─ Return explanation text
```

### Video Processing Flow
```
1. User uploads video → FrameExtractor
2. For each frame (at target_fps):
   ├─ FrameProcessor.process_frame()
   │  ├─ Run inference
   │  ├─ Postprocess
   │  └─ Return FrameResult(score, bboxes, mask)
   ├─ TemporalSmoother.update() → smoothed_score
   ├─ AnomalyTracker.update() → tracks
3. After all frames:
   ├─ VideoAnalyzer.analyze() → statistics, events
   └─ VideoVisualizer.create_dashboard() → plots
4. Display results in UI
```

## Configuration Hierarchy

Settings are loaded in this order (later sources override earlier):

1. **Default values** in `settings.py`
2. **YAML config file** (if `CONFIG_PATH` set)
3. **Environment variables** (prefixed with `APP_`)
4. **Runtime overrides** (if any)

Example:
```bash
# .env file
APP_VLM_BACKEND=qwen
APP_THRESHOLD_MULTIPLIER=0.90

# Override at runtime
export APP_VLM_BACKEND=gemini
python app.py
```

## Deployment Options

### 1. Local Development
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# Edit .env with GEMINI_API_KEY
python app.py
```

### 2. Docker
```bash
docker-compose build
docker-compose up -d
# Access http://localhost:7860
```

### 3. Kubernetes
See `DEPLOYMENT.md` for Helm charts and manifests.

### 4. Edge Deployment
- Quantize model to INT8 or FP16
- Use Qwen backend (local, no API calls)
- Optimize with ONNX Runtime
- See `QUANTIZATION_GUIDE.md`

## Performance Considerations

- **Model Caching**: Models loaded once and reused
- **Lazy VLM Imports**: Qwen only loads when selected
- **Frame Sampling**: Video processing can reduce FPS to improve throughput
- **Temporal Smoothing**: Reduces false positives without hurting true positive rate
- **Quantization**: 2-4x speedup, 50-75% memory reduction
- **Batch Processing**: Video frames can be batched for GPU efficiency

## Testing Strategy

- **Unit Tests**: Each module tested in isolation
- **Integration Tests**: End-to-end video pipeline
- **Mock Backend**: VLM tests without API costs
- **Test Reports**: JSON output with timing and pass/fail status

Run all tests:
```bash
python run_tests.py --all
```

## Extensibility Points

### Adding a New Model
1. Add model to `config/settings.py` `ModelSettings` enum
2. Implement postprocessing in `core/postprocess.py`
3. Add thresholds to `config.py` or YAML
4. Update `models/model_loader.py` if custom loading needed

### Adding a New VLM Backend
1. Create `core/vlm/your_backend.py` inheriting from `VLMBackend`
2. Implement required methods: `generate_explanation`, `health_check`, `get_metadata`
3. Add to `core/vlm/__init__.py` `_BACKENDS` registry
4. Add tests in `test_vlm.py`

### Adding New Video Processing Algorithm
1. Add class in appropriate `core/video/` module
2. Update `VideoProcessor` to use it
3. Add configuration in `settings.py`
4. Add tests in `test_video.py`

## Security Considerations

- **API Keys**: Never commit `.env` file. Use environment variables.
- **Input Validation**: All user uploads validated (file type, size)
- **Rate Limiting**: VLM backends can implement rate limiting
- **Resource Limits**: Docker containers have memory/CPU limits
- **Model Integrity**: Models downloaded from Hugging Face with hash verification

## Monitoring & Observability

- **Health Checks**: VLM backend health_check() method
- **Metrics**: Video analysis statistics (anomaly rate, processing time)
- **Logging**: Structured logging with timestamps
- **Benchmarks**: Performance reports for regression detection

## Future Enhancements

- Real-time webcam streaming with live display
- REST API wrapper for Gradio app
- Multi-GPU support for batch video processing
- Advanced tracking (Kalman filter, DeepSORT)
- Model explainability (Grad-CAM, LIME)
- Distributed processing with Celery/RQ
- Prometheus metrics endpoint
- Alerting/notification system for anomalies
