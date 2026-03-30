# 🔍 Industrial Anomaly Detection

A modular, production-ready anomaly detection system using state-of-the-art deep learning models (PatchCore & EfficientAD) with explainable AI and comprehensive video support.

## ✨ Features

### Core Capabilities
- **Dual Model Support**: PatchCore and EfficientAD for comprehensive anomaly detection
- **MVTec AD Dataset**: Pre-trained on 15 industrial categories
- **Real-time Inference**: Optimized for fast predictions with quantization support
- **Explainable AI**: Pluggable VLM backends (Gemini, Qwen, Mock) for human-readable defect explanations

### Video Processing
- **Video Analysis**: Process video files, webcam feeds, and RTSP streams
- **Temporal Smoothing**: Reduce false positives with EMA, moving average, or median filtering
- **Anomaly Tracking**: Track anomalies across frames with IOU-based matching
- **Rich Visualizations**: Score timelines, event timelines, keyframe galleries, dashboards

### Production Ready
- **Type-Safe Configuration**: Pydantic v2 with validation and YAML support
- **Pluggable Architecture**: Easy to extend with new models, VLM backends, or algorithms
- **Comprehensive Testing**: Unit tests, integration tests, and performance benchmarks
- **Docker & Kubernetes**: Production deployment with health checks and autoscaling
- **Quantization**: INT8/FP16 optimization for edge deployment with benchmarking

### Developer Experience
- **Interactive UI**: Gradio-based web interface with three tabs (Image, Video, Config)
- **Modular Design**: Clean separation of concerns for easy maintenance
- **Extensive Documentation**: Architecture guide, tutorials, deployment guides
- **Testing Suite**: Unified test runner with detailed reports

## 📁 Project Structure

```
iad-explainable/
│
├── app.py                          # Main Gradio UI (entry point)
├── train.py                        # Training script for models
├── run_tests.py                    # Unified test runner
│
├── config/                         # Configuration management
│   ├── settings.py                # Pydantic v2 settings with validation
│   └── __init__.py                # Backward compatibility layer
│
├── core/                           # Core processing modules
│   ├── inference.py               # Model inference & preprocessing
│   ├── postprocess.py             # Mask generation & bbox extraction
│   ├── visualization.py           # Heatmap & overlay rendering
│   ├── explain.py                 # VLM explanation integration
│   ├── video/                     # Video processing pipeline
│   │   ├── extractor.py          # Frame extraction from video/webcam
│   │   ├── processor.py          # Frame-by-frame processing
│   │   ├── smoothing.py          # Temporal smoothing algorithms
│   │   ├── tracker.py            # Anomaly tracking across frames
│   │   ├── analyzer.py           # Statistics and event detection
│   │   ├── visualizer.py         # Video visualizations
│   │   └── video.py              # Main VideoProcessor orchestrator
│   └── vlm/                       # Pluggable VLM backends
│       ├── base.py               # Abstract VLMBackend interface
│       ├── gemini_backend.py     # Google Gemini API implementation
│       ├── qwen_backend.py       # Local Qwen2.5-VL (Transformers)
│       ├── mock_backend.py       # Mock backend for testing
│       └── __init__.py           # Factory functions
│
├── models/                         # Model management
│   └── model_loader.py            # Model loading, caching, HF Hub integration
│
├── scripts/                        # Utility scripts
│   ├── quantize.py                # Model quantization (INT8/FP16/ONNX)
│   └── benchmark.py               # Performance benchmarking suite
│
├── tests/                          # Test suite
│   ├── test_config.py             # Configuration tests
│   ├── test_video.py              # Video processing tests
│   └── test_vlm.py                # VLM backend tests
│
├── test_reports/                  # Test output reports
├── models/                         # Cached models and checkpoints
├── logs/                          # Application and training logs
│
├── config.py                      # Legacy config (re-exported, deprecated)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── README.md
├── ARCHITECTURE.md                # Detailed system design
├── VIDEO_TUTORIAL.md              # Step-by-step video processing guide
├── QUANTIZATION_GUIDE.md          # Model optimization strategies
├── DEPLOYMENT.md                  # Production deployment options
└── .gitignore
```

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/anomaly-detection-app.git
cd iad-explainable
```

### 2. Set Up Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Create a `.env` file in the project root:

```env
# VLM Backend (gemini, qwen, mock)
VLM_BACKEND=mock

# Gemini API Key (required if VLM_BACKEND=gemini)
# GEMINI_API_KEY=your_gemini_api_key_here

# Qwen Model Path (required if VLM_BACKEND=qwen)
# QWEN_MODEL_PATH=/path/to/qwen2.5-vl

# Configuration
THRESHOLD_MULTIPLIER=0.85
VIDEO_SMOOTHING_METHOD=ema
VIDEO_SMOOTHING_WINDOW=5
```

> **Note**: Get a Gemini API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

### 5. Run the Application

```bash
python app.py
```

The UI will launch at `http://127.0.0.1:7860`.

### 🐳 Running with Docker

**Prerequisites:**
- Docker and Docker Compose installed
- NVIDIA Docker runtime (for GPU support)

**1. Build and run:**

```bash
# Build the image
docker-compose build

# Run the application
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the application
docker-compose down
```

The UI will be available at `http://localhost:7860`.

**2. Training with Docker:**

```bash
# Run training for a specific category
docker-compose run --rm trainer

# Or customize the training command in docker-compose.yml
```

**Volume Mounts:**
- `./models`: Persists downloaded/trained models
- `./datasets`: Mounts MVTec AD dataset
- `./logs`: Stores training and application logs

## 🎯 Usage

### Image Detection Tab

1. **Upload an image** of an industrial product
2. **Select a model** (PatchCore or EfficientAD)
3. **Choose a category** from the MVTec AD dataset
4. Click **"🚀 Run Detection"** to analyze
5. View results:
   - Original image
   - Heatmap (anomaly intensity)
   - Overlay (heatmap on original)
   - Predicted mask (anomaly regions)
   - Score, threshold, and status
6. Click **"🧠 Explain Anomaly"** to get a VLM-powered explanation

### Video Processing Tab

1. **Upload a video** (MP4, AVI, MOV, MKV) or use webcam
2. **Configure settings**:
   - Target FPS (frame extraction rate)
   - Smoothing method (EMA, moving average, median, none)
   - Smoothing window (temporal context)
   - Minimum anomaly frames (event detection sensitivity)
3. Click **"Process Video"**
4. Review results:
   - Summary statistics (anomaly rate, events, duration)
   - Score timeline (per-frame anomaly scores)
   - Event timeline (anomaly periods)
   - Keyframe gallery (representative frames from each event)

### Configuration Tab

- **VLM Backend**: Select between Gemini, Qwen, or Mock
- **View Current Settings**: All configuration values displayed
- **Test VLM Connection**: Verify VLM backend is working
- **Environment Status**: Check which environment variables are set

## 🎓 Training

The project includes a comprehensive training script for both models.

### Training EfficientAD

```bash
python train.py \
    --model efficientad \
    --category bottle \
    --data path/to/MVTecAD \
    --epochs 100 \
    --lr 1e-4 \
    --output models
```

### Building PatchCore Memory Bank

PatchCore doesn't require traditional training. Instead, it builds a memory bank of normal image features:

```bash
python train.py \
    --model patchcore \
    --category bottle \
    --data path/to/MVTecAD \
    --output models
```

### Computing Thresholds

After training, compute optimal thresholds for your model:

```bash
python train.py \
    --model efficientad \
    --category bottle \
    --data path/to/MVTecAD \
    --compute-thresholds \
    --output models
```

This will generate a `thresholds.json` file that can be used in production.

### Uploading to Hugging Face

Share your trained models with the community:

```bash
python train.py \
    --model efficientad \
    --category bottle \
    --data path/to/MVTecAD \
    --upload \
    --hf-repo your-username/mvtec-anomaly-checkpoints
```

### Training with Docker

```bash
# Edit docker-compose.yml to set your training parameters
docker-compose run --rm trainer
```

## 🔧 Configuration

### Environment Variables

All configuration can be set via environment variables with `APP_` prefix:

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_VLM_BACKEND` | `mock` | VLM backend: `gemini`, `qwen`, or `mock` |
| `APP_GEMINI_API_KEY` | (required) | Gemini API key (if using Gemini) |
| `APP_QWEN_MODEL_PATH` | (optional) | Path to Qwen2.5-VL model |
| `APP_THRESHOLD_MULTIPLIER` | `0.85` | Threshold sensitivity (0.1-2.0) |
| `APP_VIDEO_SMOOTHING_METHOD` | `ema` | Smoothing: `ema`, `moving_average`, `median`, `none` |
| `APP_VIDEO_SMOOTHING_WINDOW` | `5` | Smoothing window size (3-20) |
| `APP_VIDEO_MIN_ANOMALY_FRAMES` | `3` | Minimum frames for anomaly event |
| `APP_DEVICE` | `cuda` | Device: `cuda` or `cpu` |
| `APP_LOG_LEVEL` | `INFO` | Logging level |
| `APP_MAX_UPLOAD_SIZE` | `50` | Max upload size in MB |

### YAML Configuration

Create a `config.yaml` file:

```yaml
vlm_backend: "gemini"
threshold_multiplier: 0.90
video:
  smoothing_method: "ema"
  smoothing_window: 7
  min_anomaly_frames: 3
  target_fps: 10
  tracking_iou_threshold: 0.5
```

Set `CONFIG_PATH=config.yaml` to load it.

## 🏗️ Architecture

For detailed architecture diagrams and component descriptions, see [ARCHITECTURE.md](ARCHITECTURE.md).

### Key Components

- **Configuration Layer**: Pydantic v2 settings with validation, environment variables, YAML support
- **VLM Backend System**: Abstract factory pattern with pluggable backends (Gemini, Qwen, Mock)
- **Core Processing**: Inference, postprocessing, visualization, explanation modules
- **Video Pipeline**: Frame extraction → processing → temporal smoothing → tracking → analysis → visualization
- **Model Management**: Lazy loading, caching, Hugging Face Hub integration
- **Quantization Tools**: INT8/FP16/ONNX conversion with benchmarking

### Data Flow

```
User Input (Image/Video)
    ↓
Preprocessing (resize, normalize)
    ↓
Model Inference (PatchCore/EfficientAD)
    ↓
Postprocessing (heatmap → mask → bboxes)
    ↓
Visualization (heatmap, overlay, mask)
    ↓
VLM Explanation (optional, for anomalies)
```

For video, temporal smoothing and tracking are applied between inference and analysis.

## 📊 Models

### PatchCore
- **Approach**: Memory-based using a bank of normal image patches
- **Strengths**: Excellent for texture anomalies, fast inference
- **Best for**: Textured surfaces (carpet, leather, wood, etc.)
- **Inference time**: ~50-100ms on GPU, ~500ms on CPU

### EfficientAD
- **Approach**: Efficient student-teacher distillation
- **Strengths**: Fast, lightweight, good for subtle defects
- **Best for**: Small objects and fine-grained anomalies
- **Inference time**: ~20-40ms on GPU, ~200ms on CPU

## 🎥 Video Processing

The video processing pipeline supports:

- **Multiple sources**: Video files (MP4, AVI, MOV, MKV), webcam (index 0, 1, ...), RTSP streams
- **Temporal smoothing**: EMA, moving average, median filter to reduce false positives
- **Anomaly tracking**: IOU-based matching to track anomalies across frames
- **Event detection**: Identify continuous anomaly periods
- **Visualizations**: Score timelines, event timelines, keyframe galleries, dashboards

See [VIDEO_TUTORIAL.md](VIDEO_TUTORIAL.md) for complete usage examples.

## ⚡ Quantization & Performance

Optimize models for edge deployment:

- **Dynamic INT8**: No calibration, 2-3x speedup, 75% size reduction
- **Static INT8**: Calibration required, 3-4x speedup, best accuracy
- **FP16**: Minimal accuracy loss, 1.2-1.5x speedup, 50% size reduction
- **ONNX**: Cross-platform deployment with ONNX Runtime optimizations

```bash
# Quantize a model
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method static_int8 \
    --calibration-data datasets/MVTecAD/bottle/train/good \
    --output models/quantized/

# Benchmark
python scripts/benchmark.py \
    --model models/quantized/model.ckpt \
    --iterations 100 \
    --output benchmarks/report.json
```

See [QUANTIZATION_GUIDE.md](QUANTIZATION_GUIDE.md) for detailed strategies.

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
python run_tests.py --all

# Run specific test suite
python run_tests.py --suite config
python run_tests.py --suite video
python run_tests.py --suite vlm

# Generate detailed report
python run_tests.py --all --output test_report.txt
```

Test suites:
- **Configuration System**: 7 tests covering settings, validation, backward compatibility
- **Video Processing**: 5 tests covering extractor, smoother, tracker, analyzer
- **VLM Backends**: 5 tests covering discovery, mock backend, fallback logic

All tests pass ✅

## 🚢 Deployment

Ready for production deployment with:

- **Docker**: Single-container with docker-compose
- **Kubernetes**: Scalable deployment with HPA, GPU support, health checks
- **Edge**: Quantized models for Jetson Nano, Raspberry Pi, industrial PCs
- **REST API**: FastAPI wrapper for programmatic access

See [DEPLOYMENT.md](DEPLOYMENT.md) for complete deployment guides.

## 🛠️ Development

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

### Adding Custom Video Processing Algorithm

1. Add class in appropriate `core/video/` module
2. Update `VideoProcessor` to use it
3. Add configuration in `settings.py`
4. Add tests in `test_video.py`

## 📝 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [Anomalib](https://github.com/openvinotoolkit/anomalib) by Intel
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset
- Google Gemini for explainable AI capabilities
- Qwen (Alibaba) for open-source VLM option

## 📧 Contact

For issues, feature requests, or questions, please open an issue on GitHub.

## 📚 Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** - System design and component details
- **[VIDEO_TUTORIAL.md](VIDEO_TUTORIAL.md)** - Complete video processing guide
- **[QUANTIZATION_GUIDE.md](QUANTIZATION_GUIDE.md)** - Model optimization strategies
- **[DEPLOYMENT.md](DEPLOYMENT.md)** - Production deployment options

---

**Made with ❤️ for industrial quality control**

**Standout Features for Autonomy/ML Engineering Roles:**
- ✅ Pluggable VLM architecture (Gemini + local Qwen)
- ✅ Full video processing pipeline with temporal understanding
- ✅ Quantization and performance optimization for edge deployment
- ✅ Production-ready configuration with Pydantic
- ✅ Comprehensive testing and benchmarking
- ✅ Docker/Kubernetes deployment with GPU support
- ✅ Clean, extensible codebase with full documentation
