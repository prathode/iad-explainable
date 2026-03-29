# 🔍 Industrial Anomaly Detection

A modular, production-ready anomaly detection system using state-of-the-art deep learning models (PatchCore & EfficientAD) with explainable AI powered by Google Gemini.

## ✨ Features

- **Dual Model Support**: PatchCore and EfficientAD for comprehensive anomaly detection
- **MVTec AD Dataset**: Pre-trained on 15 industrial categories
- **Real-time Inference**: Optimized for fast predictions
- **Explainable AI**: Gemini VLM provides human-readable defect explanations
- **Interactive UI**: Gradio-based web interface for easy testing
- **Modular Architecture**: Clean separation of concerns for easy maintenance

## 📁 Project Structure

```
anomaly-detection-app/
│
├── app.py                      # Gradio UI (entry point)
├── train.py                    # Training script for models
│
├── core/
│   ├── inference.py            # Model inference & preprocessing
│   ├── postprocess.py          # Mask generation & bbox extraction
│   ├── visualization.py        # Heatmap & overlay rendering
│   └── explain.py              # Gemini VLM explanation
│
├── models/
│   └── model_loader.py         # Model loading & caching
│
├── config.py                   # Configuration & thresholds
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── README.md
└── .gitignore
```

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/anomaly-detection-app.git
cd anomaly-detection-app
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

### 4. Configure API Keys

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> **Note**: You can get a Gemini API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

### 5. Run the Application

```bash
python app.py
```

The UI will launch at `http://127.0.0.1:7860` (or a different port if 7860 is busy).

### 🐳 Running with Docker

**Prerequisites:**
- Docker and Docker Compose installed
- NVIDIA Docker runtime (for GPU support)
- MVTec AD dataset (if training) or pre-trained models will be downloaded

**1. Set environment variables:**

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

**2. Build and run:**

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

**3. Training with Docker:**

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
6. Click **"🧠 Explain Anomaly"** to get a Gemini-powered explanation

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

All thresholds and settings are in `config.py`:

- **THRESHOLDS**: Precomputed anomaly thresholds for each model/category
- **THRESHOLD_MULTIPLIER**: Adjust sensitivity (lower = more sensitive)
- **IMAGE_SIZE**: Model input resolution (default: 256)
- **PATCHCORE_*** / **EFFICIENTAD_***: Model-specific postprocessing parameters

## 🏗️ Architecture

### Core Modules

- **`models/model_loader.py`**: Handles model downloading from Hugging Face Hub and caching
- **`core/inference.py`**: Image preprocessing and model inference
- **`core/postprocess.py`**: Heatmap-to-mask conversion with model-specific logic
- **`core/visualization.py`**: Creates heatmaps, overlays, and mask visualizations
- **`core/explain.py`**: Integrates Gemini VLM for natural language explanations
- **`app.py`**: Orchestrates the pipeline and provides Gradio UI

### Data Flow

```
Input Image → Preprocessing → Model Inference → Postprocessing → Visualization
                                    ↓
                              Gemini Explanation
```

## 📊 Models

### PatchCore
- **Approach**: Memory-based using a bank of normal image patches
- **Strengths**: Excellent for texture anomalies, fast inference
- **Best for**: Textured surfaces (carpet, leather, wood, etc.)

### EfficientAD
- **Approach**: Efficient student-teacher distillation
- **Strengths**: Fast, lightweight, good for subtle defects
- **Best for**: Small objects and fine-grained anomalies

## 🛠️ Development

### Adding a New Model

1. Add model directory mapping in `config.py`:
   ```python
   MODEL_TO_DIR = {
       "your_model": "YourModel",
   }
   ```

2. Implement model-specific postprocessing in `core/postprocess.py`:
   ```python
   def postprocess_your_model(heatmap, is_anomaly):
       # Your logic here
       pass
   ```

3. Update the `postprocess()` function to route to your new function

4. Add thresholds to `config.py` for your model

### Custom Thresholds

To recompute thresholds for your dataset:

```python
from core.inference import run_inference
import numpy as np

scores = []
for img in normal_images:
    _, _, score = run_inference(model, img, "patchcore", "bottle")
    scores.append(score)

threshold = np.percentile(scores, 95)  # 95th percentile
```

## 📝 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [Anomalib](https://github.com/openvinotoolkit/anomalib) by Intel
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset
- Google Gemini for explainable AI capabilities

## 📧 Contact

For issues, feature requests, or questions, please open an issue on GitHub.

---

**Made with ❤️ for industrial quality control**
