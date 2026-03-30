# Deployment Guide

This guide covers production deployment options for the Industrial Anomaly Detection system, from simple Docker containers to scalable Kubernetes clusters and edge devices.

## Table of Contents

1. [Quick Start: Docker](#docker)
2. [Kubernetes Deployment](#kubernetes)
3. [Edge Deployment](#edge)
4. [REST API Wrapper](#rest-api)
5. [Monitoring & Observability](#monitoring)
6. [Security Hardening](#security)
7. [Scaling Strategies](#scaling)

## Docker

### Single-Container Deployment

The simplest production deployment uses Docker Compose.

**Prerequisites**:
- Docker 20.10+
- Docker Compose 2.0+
- NVIDIA Container Toolkit (for GPU support)

**Steps**:

1. **Clone and configure**:
```bash
git clone <repository>
cd iad-explainable
cp .env.example .env
# Edit .env with your settings
```

2. **Build the image**:
```bash
docker-compose build
```

3. **Run the application**:
```bash
docker-compose up -d
```

4. **Verify**:
```bash
docker-compose ps
docker-compose logs -f
curl http://localhost:7860/health  # If health endpoint added
```

5. **Access**:
Open browser to `http://localhost:7860`

### Production Docker Configuration

For production, use a custom `docker-compose.prod.yml`:

```yaml
version: '3.8'

services:
  anomaly-detection:
    build:
      context: .
      dockerfile: Dockerfile.prod
    container_name: anomaly-detection-prod
    restart: always
    ports:
      - "7860:7860"
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY}
      - APP_VLM_BACKEND=${VLM_BACKEND:-gemini}
      - APP_THRESHOLD_MULTIPLIER=${THRESHOLD_MULTIPLIER:-0.85}
      - APP_LOG_LEVEL=INFO
      - APP_MAX_UPLOAD_SIZE=50
    volumes:
      - ./models:/home/app/models:ro  # Read-only mount
      - ./logs:/home/app/logs
      - ./config:/home/app/config:ro
    secrets:
      - gemini_api_key
    networks:
      - anomaly-network
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
        limits:
          memory: 4G
          cpus: '2.0'
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:7860/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

networks:
  anomaly-network:
    driver: bridge

secrets:
  gemini_api_key:
    file: ./secrets/gemini_api_key.txt
```

**Dockerfile.prod** (multi-stage with optimizations):
```dockerfile
# Builder stage
FROM python:3.11-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Final stage
FROM python:3.11-slim
WORKDIR /home/app

# Install runtime deps
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy app code
COPY --chown=1000:1000 . .

# Create non-root user
RUN useradd -m -u 1000 app
USER app

# Environment
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV GRADIO_ROOT_PATH=

EXPOSE 7860

CMD ["python", "app.py"]
```

### Running Production Stack

```bash
# Build and start
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d

# View logs
docker-compose logs -f anomaly-detection

# Stop
docker-compose down

# Update (after code changes)
docker-compose pull  # If using registry
docker-compose build --no-cache
docker-compose up -d
```

## Kubernetes

### Prerequisites

- Kubernetes cluster (v1.24+)
- `kubectl` configured
- NVIDIA GPU nodes (optional, for GPU acceleration)
- Container registry (Docker Hub, ECR, GCR, etc.)

### 1. Build and Push Image

```bash
# Build
docker build -t anomaly-detection:latest .

# Tag for registry
docker tag anomaly-detection:latest registry.example.com/anomaly-detection:latest

# Push
docker push registry.example.com/anomaly-detection:latest
```

### 2. Create Namespace and Secrets

```yaml
# k8s/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: anomaly-detection
```

```yaml
# k8s/secrets.yaml
apiVersion: v1
kind: Secret
metadata:
  name: anomaly-secrets
  namespace: anomaly-detection
type: Opaque
stringData:
  gemini-api-key: "${GEMINI_API_KEY}"
```

Apply:
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/secrets.yaml
```

### 3. Deployment Manifest

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: anomaly-detection
  namespace: anomaly-detection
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
        image: registry.example.com/anomaly-detection:latest
        imagePullPolicy: Always
        ports:
        - containerPort: 7860
          name: http
          protocol: TCP
        env:
        - name: GEMINI_API_KEY
          valueFrom:
            secretKeyRef:
              name: anomaly-secrets
              key: gemini-api-key
        - name: APP_VLM_BACKEND
          value: "gemini"
        - name: APP_LOG_LEVEL
          value: "INFO"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
            nvidia.com/gpu: 1  # Remove if no GPU
          limits:
            memory: "4Gi"
            cpu: "2000m"
            nvidia.com/gpu: 1
        volumeMounts:
        - name: models
          mountPath: /home/app/models
          readOnly: true
        - name: logs
          mountPath: /home/app/logs
        livenessProbe:
          httpGet:
            path: /health
            port: 7860
          initialDelaySeconds: 60
          periodSeconds: 30
          timeoutSeconds: 10
          failureThreshold: 3
        readinessProbe:
          httpGet:
            path: /health
            port: 7860
          initialDelaySeconds: 30
          periodSeconds: 10
          timeoutSeconds: 5
          failureThreshold: 2
        securityContext:
          runAsNonRoot: true
          runAsUser: 1000
          allowPrivilegeEscalation: false
          readOnlyRootFilesystem: false  # Set true if models mounted read-only
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
      - name: logs
        emptyDir: {}  # Or use persistent volume for logs
```

### 4. Service and Ingress

```yaml
# k8s/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: anomaly-detection-service
  namespace: anomaly-detection
  annotations:
    metallb.universe.tf/address-pool: production  # If using MetalLB
spec:
  selector:
    app: anomaly-detection
  ports:
  - name: http
    port: 80
    targetPort: 7860
    protocol: TCP
  type: LoadBalancer  # Or ClusterIP + Ingress
```

```yaml
# k8s/ingress.yaml (optional, if using Ingress controller)
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: anomaly-detection-ingress
  namespace: anomaly-detection
  annotations:
    kubernetes.io/ingress.class: nginx
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
    nginx.ingress.kubernetes.io/proxy-body-size: "50m"
spec:
  tls:
  - hosts:
    - anomaly.example.com
    secretName: anomaly-tls
  rules:
  - host: anomaly.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: anomaly-detection-service
            port:
              number: 80
```

### 5. Persistent Volume for Models

```yaml
# k8s/pvc.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: models-pvc
  namespace: anomaly-detection
spec:
  accessModes:
    - ReadWriteMany  # Or ReadWriteOnce if single node
  storageClassName: standard  # Adjust based on your storage class
  resources:
    requests:
      storage: 50Gi
```

### 6. Deploy

```bash
# Create all resources
kubectl apply -f k8s/

# Check status
kubectl get all -n anomaly-detection
kubectl get pods -n anomaly-detection -w

# Get external IP
kubectl get svc anomaly-detection-service -n anomaly-detection

# View logs
kubectl logs -f deployment/anomaly-detection -n anomaly-detection

# Port forward for testing
kubectl port-forward svc/anomaly-detection-service 7860:80 -n anomaly-detection
```

### 7. Autoscaling (Optional)

```yaml
# k8s/hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: anomaly-detection-hpa
  namespace: anomaly-detection
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: anomaly-detection
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

Apply:
```bash
kubectl apply -f k8s/hpa.yaml
```

## Edge Deployment

Deploy to resource-constrained devices (Jetson Nano, Raspberry Pi, industrial PC).

### 1. Prepare Edge Device

**Jetson Nano** (Ubuntu 20.04/22.04, JetPack 5.x):
```bash
# Install Docker
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl enable docker
sudo systemctl start docker
sudo usermod -aG docker $USER
# Log out and back in

# Install NVIDIA Container Runtime
sudo apt-get install -y nvidia-container-runtime
sudo nvidia-ctk --configure
sudo systemctl restart docker
```

**Raspberry Pi** (Raspberry Pi OS 64-bit):
```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

### 2. Quantize Model for Edge

```bash
# On development machine, quantize for edge deployment
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method static_int8 \
    --calibration-data datasets/MVTecAD/bottle/train/good \
    --output models/edge/
```

### 3. Transfer to Edge Device

```bash
# Create tarball
tar czf edge_models.tar.gz models/edge/

# Copy to device
scp edge_models.tar.gz user@jetson:/home/user/

# On device
tar xzf edge_models.tar.gz
```

### 4. Run on Edge Device

```bash
# Pull base image (or build on device)
docker pull python:3.11-slim

# Create docker-compose.edge.yml
version: '3.8'
services:
  anomaly-detection:
    image: python:3.11-slim
    container_name: anomaly-edge
    restart: always
    ports:
      - "7860:7860"
    environment:
      - APP_VLM_BACKEND=mock  # No API calls on edge
      - APP_MODEL_PATH=/models/edge/model_quantized.ckpt
      - APP_DEVICE=cpu  # or cuda if Jetson with GPU
    volumes:
      - ./models/edge:/models:ro
    command: >
      sh -c "
      pip install --no-cache-dir -r requirements.txt &&
      python app.py
      "
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: '1.0'

# Run
docker-compose -f docker-compose.edge.yml up -d
```

### 5. Systemd Service (Alternative to Docker)

For direct deployment without Docker:

```ini
# /etc/systemd/system/anomaly-detection.service
[Unit]
Description=Industrial Anomaly Detection
After=network.target

[Service]
Type=simple
User=app
WorkingDirectory=/opt/anomaly-detection
Environment="PATH=/opt/anomaly-detection/venv/bin"
Environment="APP_VLM_BACKEND=mock"
Environment="APP_MODEL_PATH=/opt/anomaly-detection/models/edge/model_quantized.ckpt"
Environment="APP_DEVICE=cpu"
ExecStart=/opt/anomaly-detection/venv/bin/python /opt/anomaly-detection/app.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
# Install
sudo cp anomaly-detection.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable anomaly-detection
sudo systemctl start anomaly-detection
sudo systemctl status anomaly-detection
```

## REST API Wrapper

If you need a REST API instead of Gradio UI, create a FastAPI wrapper:

### FastAPI Wrapper (`api_server.py`)

```python
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import cv2
import numpy as np
from PIL import Image
import io

from config.settings import Settings
from models.model_loader import load_model
from core.inference import run_inference
from core.postprocess import postprocess
from core.video import VideoProcessor

app = FastAPI(title="Anomaly Detection API", version="1.0.0")
settings = Settings()

# Load model cache
_model_cache = {}

def get_model(model_name: str, category: str):
    """Get or load model."""
    key = f"{model_name}_{category}"
    if key not in _model_cache:
        _model_cache[key] = load_model(model_name, category)
    return _model_cache[key]

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/categories")
async def list_categories():
    """List available MVTec AD categories."""
    return {"categories": settings.mvtec_categories}

@app.get("/models")
async def list_models():
    """List available models."""
    return {"models": ["patchcore", "efficientad"]}

class DetectionRequest(BaseModel):
    model: str = "patchcore"
    category: str = "bottle"
    threshold_multiplier: Optional[float] = None

@app.post("/detect")
async def detect_image(
    file: UploadFile = File(...),
    model: str = "patchcore",
    category: str = "bottle"
):
    """Detect anomalies in uploaded image."""

    # Validate model and category
    if model not in ["patchcore", "efficientad"]:
        raise HTTPException(status_code=400, detail="Invalid model")
    if category not in settings.mvtec_categories:
        raise HTTPException(status_code=400, detail="Invalid category")

    # Load and preprocess image
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_np = np.array(image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    # Run detection
    try:
        model_obj = get_model(model, category)
        heatmap, pred_mask_raw, score = run_inference(
            model_obj, image_np, model, category
        )

        # Postprocess
        img_resized = cv2.resize(image_np, (settings.image_size, settings.image_size))
        final_mask, bboxes, heatmap_vis = postprocess(
            heatmap, img_resized, model, score > get_threshold(model, category)
        )

        # Prepare response
        threshold = get_threshold(model, category)
        is_anomaly = score > threshold

        return JSONResponse({
            "score": float(score),
            "threshold": float(threshold),
            "is_anomaly": is_anomaly,
            "bboxes": [
                {
                    "x": int(b[0]), "y": int(b[1]),
                    "width": int(b[2] - b[0]),
                    "height": int(b[3] - b[1]),
                    "confidence": float(conf) if conf else None
                }
                for b, conf in bboxes
            ],
            "num_anomalies": len(bboxes)
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    model: str = "patchcore",
    category: str = "bottle",
    target_fps: int = 10
):
    """Process video and return analysis."""

    # Save uploaded video temporarily
    temp_path = f"/tmp/{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    try:
        processor = VideoProcessor()
        result, visuals = processor.process_video(
            source=temp_path,
            target_fps=target_fps
        )

        # Clean up
        os.remove(temp_path)

        return JSONResponse(result.to_dict())

    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Run API Server

```bash
# Install FastAPI and Uvicorn
pip install fastapi uvicorn[standard]

# Run
python api_server.py

# Or with gunicorn for production
gunicorn api_server:app -w 4 -k uvicorn.workers.UvicornWorker -b :8000
```

### API Usage Examples

```bash
# Health check
curl http://localhost:8000/health

# List categories
curl http://localhost:8000/categories

# Detect anomaly in image
curl -X POST "http://localhost:8000/detect?model=patchcore&category=bottle" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_image.png"

# Process video
curl -X POST "http://localhost:8000/detect/video?model=patchcore&category=bottle&target_fps=5" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_video.mp4"
```

## Monitoring & Observability

### Application Logs

Configure structured logging:

```python
# In app.py or api_server.py
import logging
import json
from datetime import datetime

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)

# Configure
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
```

### Metrics Collection

Add Prometheus metrics:

```python
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Metrics
REQUESTS = Counter('anomaly_requests_total', 'Total requests', ['endpoint', 'method'])
REQUEST_DURATION = Histogram('anomaly_request_duration_seconds', 'Request duration')
ACTIVE_ANOMALIES = Gauge('anomaly_active_anomalies', 'Currently tracked anomalies')
MODEL_LOAD_TIME = Histogram('anomaly_model_load_seconds', 'Model load time')

# In FastAPI app
@app.middleware("http")
async def track_metrics(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    REQUEST_DURATION.observe(duration)
    REQUESTS.labels(endpoint=request.url.path, method=request.method).inc()
    return response

# Start metrics server
start_http_server(9090)  # Prometheus scrapes :9090/metrics
```

### Health Checks

Add health endpoint to Gradio app:

```python
# In app.py
import gradio as gr

def health_check():
    """Health check for load balancers."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Add to Gradio Blocks
with demo:
    gr.JSON(health_check, label="Health", every=30)  # Auto-refresh every 30s

# Or create separate Flask/FastAPI health server
from flask import Flask, jsonify
health_app = Flask(__name__)

@health_app.route("/health")
def health():
    return jsonify({"status": "healthy"})

# Run in separate thread
import threading
threading.Thread(target=lambda: health_app.run(port=7861)).start()
```

## Security Hardening

### 1. API Key Management

Never commit API keys. Use secrets management:

**Kubernetes**:
```yaml
apiVersion: v1
kind: Secret
metadata:
  name: gemini-api-key
type: Opaque
stringData:
  key: "${GEMINI_API_KEY}"
```

**Docker Swarm**:
```bash
echo "your-api-key" | docker secret create gemini_api_key -
```

**HashiCorp Vault**:
```python
import hvac
client = hvac.Client(url='https://vault.example.com')
client.token = os.getenv('VAULT_TOKEN')
secret = client.secrets.kv.v2.read_secret_version(path='anomaly-detection')
api_key = secret['data']['data']['gemini_api_key']
```

### 2. Input Validation

Validate all uploads:

```python
ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.mp4', '.avi', '.mov'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

def validate_upload(file: UploadFile):
    # Check extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "File type not allowed")

    # Check size (if content-length available)
    if file.size and file.size > MAX_FILE_SIZE:
        raise HTTPException(400, "File too large")

    # Additional: scan for malware (ClamAV)
    # clamav = clamd.ClamdNetworkSocket()
    # if clamav.instream(file.file).stream['stream'] == 'FOUND':
    #     raise HTTPException(400, "Malware detected")
```

### 3. Network Security

- **TLS/HTTPS**: Always use TLS in production
  ```yaml
  # Ingress with TLS
  spec:
    tls:
    - hosts: [anomaly.example.com]
      secretName: tls-secret
  ```

- **Firewall**: Restrict access to necessary ports only
- **Private Network**: Deploy in private VPC/subnet
- **Rate Limiting**: Prevent abuse
  ```yaml
  # Nginx ingress annotation
  nginx.ingress.kubernetes.io/limit-rps: "10"
  ```

### 4. Container Security

- **Non-root user**: Already configured in Dockerfile (`USER app`)
- **Read-only filesystem**: Mount models as read-only
- **Drop capabilities**:
  ```yaml
  securityContext:
    capabilities:
      drop:
      - ALL
  ```
- **Seccomp profile**: Restrict syscalls
- **AppArmor/SELinux**: Enable mandatory access control

### 5. Regular Updates

- Update base images regularly: `docker pull python:3.11-slim`
- Update dependencies: `pip list --outdated`
- Scan for vulnerabilities: `docker scan <image>`
- Use Dependabot or similar for automated updates

## Scaling Strategies

### Horizontal Scaling (Multiple Pods/Containers)

Deploy multiple replicas behind a load balancer:

```yaml
# In deployment.yaml
spec:
  replicas: 5  # Scale horizontally
```

**Considerations**:
- **Stateless**: Ensure app is stateless (no local file writes except /tmp)
- **Shared storage**: Use shared volume for models (NFS, EFS, PVC)
- **Session affinity**: Not needed (each request independent)
- **Load balancer**: Round-robin works fine

### Vertical Scaling (Bigger Machines)

For heavy video processing:

```yaml
resources:
  limits:
    memory: "16Gi"
    cpu: "8"
    nvidia.com/gpu: 2
```

### Caching Layer

Add Redis for caching frequent model predictions:

```python
import redis
import pickle
import hashlib

redis_client = redis.Redis(host='redis', port=6379, db=0)

def get_cached_detection(image_bytes, model, category):
    key = hashlib.md5(image_bytes + model.encode() + category.encode()).hexdigest()
    cached = redis_client.get(key)
    if cached:
        return pickle.loads(cached)
    return None

def set_cached_detection(image_bytes, model, category, result, ttl=3600):
    key = hashlib.md5(image_bytes + model.encode() + category.encode()).hexdigest()
    redis_client.setex(key, ttl, pickle.dumps(result))
```

### Queue for Async Processing

For long video processing, use a task queue:

```python
# Celery worker
from celery import Celery

celery = Celery('tasks', broker='redis://redis:6379/0')

@celery.task
def process_video_task(video_path, model, category):
    processor = VideoProcessor()
    result, _ = processor.process_video(video_path)
    return result.to_dict()

# API endpoint
@app.post("/detect/video/async")
async def detect_video_async(file: UploadFile = File(...)):
    video_path = save_temp(file)
    task = process_video_task.delay(video_path, model, category)
    return {"task_id": task.id, "status": "processing"}

@app.get("/result/{task_id}")
async def get_result(task_id: str):
    task = process_video_task.AsyncResult(task_id)
    if task.ready():
        return task.result
    return {"status": "processing"}
```

### CDN for Static Assets

Serve Gradio static files via CDN:

```python
# In app.py
demo.launch(
    share=False,
    server_name="0.0.0.0",
    server_port=7860,
    favicon_path="https://cdn.example.com/favicon.ico"
)
```

## Backup and Disaster Recovery

### Model Backups

```bash
# Backup models to S3
aws s3 sync models/ s3://anomaly-detection-models/backup/$(date +%Y%m%d)/

# Restore
aws s3 sync s3://anomaly-detection-models/backup/20250115/ models/
```

### Database (if using metadata storage)

```bash
# PostgreSQL backup
pg_dump anomaly_db > backup_$(date +%Y%m%d).sql

# Restore
psql anomaly_db < backup_20250115.sql
```

### Configuration Backups

```bash
# Git for config files
git add config.yaml .env.production
git commit -m "Config update"
git push origin production
```

## Cost Optimization

### 1. Use Spot Instances (Cloud)

```yaml
# Kubernetes with spot instances (AWS)
apiVersion: apps/v1
kind: Deployment
metadata:
  annotations:
    cluster-autoscaler.kubernetes.io/safe-to-evict: "true"
```

### 2. Auto-scaling Based on Queue Depth

```yaml
# HPA with custom metrics (Celery queue length)
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
spec:
  metrics:
  - type: External
    external:
      metric:
        name: celery_queue_length
      target:
        type: AverageValue
        averageValue: 100
```

### 3. Scheduled Scaling

Scale down during off-hours:

```yaml
# k8s/cron-hpa.yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: scale-down-nightly
spec:
  schedule: "0 22 * * *"  # 10 PM daily
  jobTemplate:
    spec:
      template:
        spec:
          containers:
          - name: kubectl
            image: bitnami/kubectl
            command: ["kubectl", "scale", "deployment", "anomaly-detection", "--replicas=1", "-n", "anomaly-detection"]
```

## Summary

| Environment | Recommended Setup | Key Considerations |
|-------------|-------------------|-------------------|
| Development | Docker Compose | Fast iteration, local resources |
| Staging | Kubernetes (1-2 replicas) | Test deployment process |
| Production (Cloud) | Kubernetes (3-10 replicas) + Load Balancer + Autoscaling | High availability, monitoring |
| Production (Edge) | Docker or Systemd on device | Quantized models, offline capable |
| Batch Processing | Celery + Redis + Worker Pool | Async processing, queue management |

## Next Steps

- Set up monitoring (see `ARCHITECTURE.md` for observability)
- Implement CI/CD pipeline (GitHub Actions, GitLab CI)
- Add alerting (PagerDuty, Slack notifications)
- Create runbooks for common issues
- Load test with `locust` or `k6`
