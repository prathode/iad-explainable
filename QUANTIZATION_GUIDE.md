# Quantization & Performance Optimization Guide

## Overview

This guide covers model quantization and performance optimization techniques to deploy anomaly detection models in resource-constrained environments (edge devices, real-time applications).

## Table of Contents

1. [Introduction to Quantization](#introduction)
2. [Quantization Methods](#methods)
3. [Using the Quantization Script](#usage)
4. [Benchmarking](#benchmarking)
5. [Deployment Strategies](#deployment)
6. [Best Practices](#best-practices)
7. [Troubleshooting](#troubleshooting)

## Introduction to Quantization

**Quantization** reduces the numerical precision of model weights and activations, typically from 32-bit floating point (FP32) to 16-bit (FP16) or 8-bit integers (INT8).

### Benefits

- **Smaller model size**: 50-75% reduction (FP16: 50%, INT8: 75%)
- **Faster inference**: 2-4x speedup on CPUs, 1.2-1.5x on GPUs
- **Lower memory footprint**: Reduced RAM/VRAM usage
- **Energy efficiency**: Less power consumption (critical for edge devices)

### Trade-offs

- **Accuracy loss**: Typically 0.1-1% drop in anomaly detection performance
- **Calibration required**: Static INT8 needs representative data
- **Hardware support**: Not all devices support INT8 equally

## Quantization Methods

### 1. Dynamic INT8 Quantization

**How it works**: Weights are quantized to INT8 during model loading. Activations are quantized on-the-fly per-batch.

**Pros**:
- No calibration data needed
- Easy to apply (one-line conversion)
- Good speedup with minimal accuracy loss

**Cons**:
- Less accurate than static quantization
- Quantization overhead during inference

**Best for**: Quick deployment, unknown hardware, prototyping

**Command**:
```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method dynamic_int8 \
    --output models/quantized/
```

### 2. Static INT8 Quantization

**How it works**: Both weights and activations are quantized using calibration statistics from a representative dataset.

**Pros**:
- Better accuracy than dynamic quantization
- Faster inference (no runtime quantization)
- Optimal for edge deployment

**Cons**:
- Requires calibration dataset
- More complex setup

**Best for**: Production edge deployment, maximum performance

**Command**:
```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method static_int8 \
    --calibration-data path/to/calibration/images \
    --output models/quantized/
```

### 3. FP16 (Half Precision)

**How it works**: Convert weights from FP32 to FP16 (16-bit floating point).

**Pros**:
- Minimal accuracy loss (<0.1% typically)
- 50% size reduction
- GPU-native support (NVIDIA Tensor Cores)
- No calibration needed

**Cons**:
- Less size reduction than INT8
- CPU support varies

**Best for**: GPU deployment, minimal accuracy impact

**Command**:
```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method fp16 \
    --output models/quantized/
```

### 4. ONNX Export + Quantization

**How it works**: Export model to ONNX format, then apply dynamic quantization with ONNX Runtime.

**Pros**:
- Cross-platform deployment (CPU, GPU, various OS)
- ONNX Runtime optimizations
- Easy integration with C++, Java, etc.

**Cons**:
- Additional export step
- Some PyTorch ops not supported in ONNX

**Best for**: Cross-platform deployments, C++ integration

**Command**:
```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method onnx_dynamic \
    --output models/quantized/
```

## Using the Quantization Script

### Basic Usage

```bash
python scripts/quantize.py \
    --model-path PATH_TO_MODEL \
    --method {dynamic_int8,static_int8,fp16,onnx_dynamic} \
    --output OUTPUT_DIR
```

### Full Options

```bash
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/latest/weights/lightning/model.ckpt \
    --method static_int8 \
    --calibration-data datasets/MVTecAD/bottle/train/good \
    --output models/quantized/ \
    --batch-size 16 \
    --num-calibration-batches 10 \
    --skip-verification \
    --metadata '{"quantized_by": "user", "date": "2025-01-15"}'
```

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `--model-path` | str | Yes | Path to `.ckpt` model file |
| `--method` | str | Yes | Quantization method (see above) |
| `--output` | str | No | Output directory (default: `models/quantized/`) |
| `--calibration-data` | str | Conditional | Path to calibration images (required for `static_int8`) |
| `--batch-size` | int | No | Calibration batch size (default: 16) |
| `--num-calibration-batches` | int | No | Number of batches for calibration (default: 10) |
| `--skip-verification` | flag | No | Skip accuracy verification on sample images |
| `--metadata` | str | No | JSON string with custom metadata to save |

### Output Structure

```
models/quantized/
├── model_quantized.ckpt          # Quantized model (PyTorch format)
├── model_quantized.onnx          # ONNX file (if onnx_dynamic)
├── quantization_metadata.json    # Quantization config and stats
└── benchmark_before.json         # Pre-quantization benchmarks (if run)
```

### Metadata File

The `quantization_metadata.json` contains:

```json
{
  "original_model": "models/Patchcore/bottle/.../model.ckpt",
  "method": "static_int8",
  "original_size_mb": 156.78,
  "quantized_size_mb": 39.20,
  "compression_ratio": 0.25,
  "calibration_samples": 160,
  "quantization_time_seconds": 45.2,
  "timestamp": "2025-01-15T10:30:00",
  "custom_metadata": {
    "quantized_by": "user",
    "note": "Production model for edge deployment"
  }
}
```

## Benchmarking

### Running Benchmarks

The quantization script automatically benchmarks before and after quantization. For more detailed analysis, use the dedicated benchmark script:

```bash
python scripts/benchmark.py \
    --model models/quantized/model_quantized.ckpt \
    --iterations 100 \
    --warmup 10 \
    --batch-sizes 1 4 8 16 \
    --output benchmarks/report.json \
    --compare-to models/original/model.ckpt
```

### Benchmark Metrics

The benchmark measures:

- **Latency**:
  - `mean_latency_ms`: Average inference time
  - `p50_latency_ms`: Median (50th percentile)
  - `p95_latency_ms`: 95th percentile (tail latency)
  - `p99_latency_ms`: 99th percentile (worst-case)

- **Throughput**:
  - `fps`: Frames per second (single image)
  - `batch_fps`: Frames per second (batched)

- **Memory**:
  - `cpu_peak_mb`: Peak CPU memory usage
  - `gpu_peak_mb`: Peak GPU memory usage (if CUDA)

- **Model Size**:
  - `model_size_mb`: Disk footprint

### Example Report

```json
{
  "model": "models/quantized/model.ckpt",
  "device": "cuda",
  "batch_size": 1,
  "latency": {
    "mean_ms": 12.5,
    "p50_ms": 12.3,
    "p95_ms": 14.1,
    "p99_ms": 15.2
  },
  "throughput": {
    "fps": 80.0,
    "batch_fps": 80.0
  },
  "memory_mb": 245.3,
  "model_size_mb": 39.2
}
```

### Comparing Models

Generate comparison table:

```bash
python scripts/benchmark.py \
    --model models/quantized/dynamic_int8/model.ckpt \
             models/quantized/static_int8/model.ckpt \
             models/quantized/fp16/model.ckpt \
    --batch-sizes 1 8 \
    --output comparison.json
```

Output:

```
Model                    Batch  Latency(ms)  Throughput(FPS)  Size(MB)  Speedup
dynamic_int8             1      12.5         80.0             39.2      2.1x
static_int8              1      10.2         98.0             39.2      2.6x
fp16                     1      15.3         65.4             78.4      1.7x
original                 1      26.1         38.3             156.8     1.0x
```

## Deployment Strategies

### 1. Edge Device (Jetson Nano, Raspberry Pi)

**Recommended**: Static INT8 quantization

```bash
# Quantize with calibration from target device
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method static_int8 \
    --calibration-data calibration_images/ \
    --output models/edge/

# Copy to device
scp models/edge/model_quantized.ckpt user@jetson:/home/user/models/
```

**Configuration**:
```python
# On edge device, use CPU inference
export DEVICE=cpu
export MODEL_PATH=/home/user/models/model_quantized.ckpt
python app.py
```

### 2. Cloud GPU (T4, A10, A100)

**Recommended**: FP16 or no quantization

```bash
# Use FP16 for maximum throughput on Tensor Core GPUs
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method fp16 \
    --output models/cloud/
```

**Configuration**:
```python
export DEVICE=cuda
export MODEL_PATH=models/cloud/model_quantized.ckpt
python app.py
```

### 3. CPU Server (Xeon, EPYC)

**Recommended**: Dynamic INT8 or ONNX

```bash
# Dynamic INT8 (no calibration needed)
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method dynamic_int8 \
    --output models/cpu/

# Or ONNX for ONNX Runtime optimizations
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method onnx_dynamic \
    --output models/cpu/
```

**Configuration**:
```python
export DEVICE=cpu
export MODEL_PATH=models/cpu/model_quantized.ckpt
# For ONNX, modify model_loader.py to support ONNX Runtime
```

### 4. Mobile (Android, iOS)

**Recommended**: ONNX + ONNX Runtime Mobile

```bash
# Export to ONNX
python scripts/quantize.py \
    --model-path models/Patchcore/bottle/model.ckpt \
    --method onnx_dynamic \
    --output models/mobile/
```

Then convert ONNX to mobile format:
- Android: Use ONNX Runtime Android SDK
- iOS: Use Core ML conversion (coremltools)

## Best Practices

### 1. Always Benchmark Before and After

Never quantize without measuring the impact:

```bash
# Benchmark original
python scripts/benchmark.py --model models/original/model.ckpt --output bench_original.json

# Quantize
python scripts/quantize.py --model-path models/original/model.ckpt --method static_int8 --calibration-data calib/

# Benchmark quantized
python scripts/benchmark.py --model models/quantized/model.ckpt --output bench_quantized.json

# Compare
python -c "
import json
orig = json.load(open('bench_original.json'))
quant = json.load(open('bench_quantized.json'))
print(f\"Speedup: {orig['latency']['mean_ms']/quant['latency']['mean_ms']:.2f}x\")
print(f\"Size reduction: {1 - quant['model_size_mb']/orig['model_size_mb']:.1%}\")
"
```

### 2. Use Representative Calibration Data

For static INT8, calibration data should match production data distribution:

- Use normal (non-anomalous) images from your target domain
- Include variety of products, lighting conditions, angles
- 100-500 images typically sufficient
- Avoid anomalous images in calibration

### 3. Validate Accuracy After Quantization

Quantization can reduce detection accuracy. Always validate:

```python
from core.inference import run_inference
import cv2

# Load test images (with ground truth if available)
test_images = [...]  # List of test images

scores_original = []
scores_quantized = []

for img in test_images:
    _, _, score_orig = run_inference(original_model, img, "patchcore", "bottle")
    _, _, score_quant = run_inference(quantized_model, img, "patchcore", "bottle")
    scores_original.append(score_orig)
    scores_quantized.append(score_quant)

# Compute correlation
import numpy as np
correlation = np.corrcoef(scores_original, scores_quantized)[0, 1]
print(f"Correlation: {correlation:.4f}")

# Check threshold consistency
threshold_orig = np.percentile(scores_original, 95)
threshold_quant = np.percentile(scores_quantized, 95)
print(f"Original threshold: {threshold_orig:.4f}")
print(f"Quantized threshold: {threshold_quant:.4f}")
```

If correlation < 0.95 or threshold shifts significantly, consider:
- Using more calibration data
- Trying a different quantization method
- Adjusting `THRESHOLD_MULTIPLIER` for the quantized model

### 4. Choose the Right Method for Your Hardware

| Hardware | Recommended Method | Why |
|----------|-------------------|-----|
| NVIDIA GPU (Tensor Cores) | FP16 | Native support, minimal accuracy loss |
| Intel CPU (AVX-512) | Static INT8 | VNNI instruction acceleration |
| ARM CPU (Cortex-A) | Dynamic INT8 | No calibration, good speedup |
| Any CPU | ONNX Runtime | Cross-platform optimizations |
| Edge TPU | Post-training INT8 | TPU-specific tools required |

### 5. Keep Original Models

Always keep the original FP32 model as a fallback:

```
models/
├── original/
│   └── Patchcore/bottle/model.ckpt  # FP32 original
├── quantized/
│   ├── dynamic_int8/model.ckpt
│   ├── static_int8/model.ckpt
│   └── fp16/model.ckpt
└── current -> quantized/static_int8/  # Symlink to active model
```

### 6. Version Your Quantized Models

Include quantization parameters in the filename or metadata:

```
model_Patchcore_bottle_static_int8_calib500_20250115.ckpt
```

Or use the metadata JSON to track:
- Original model checksum
- Quantization method and parameters
- Calibration dataset used
- Date and user
- Performance metrics

### 7. Optimize the Entire Pipeline

Quantization is just one optimization. Also consider:

- **Frame sampling**: Reduce video FPS (e.g., 30 → 10 FPS)
- **Image resolution**: Smaller input size (256 → 128) if acceptable
- **Batch processing**: Process multiple frames together
- **Model pruning**: Remove redundant neurons (advanced)
- **Operator fusion**: Combine operations (ONNX Runtime does this automatically)

## Troubleshooting

### Issue: "Calibration data not found"

**Cause**: `--calibration-data` path doesn't exist or has no images.

**Fix**:
```bash
# Verify path
ls -la path/to/calibration/images/

# Should have .png, .jpg, or .jpeg files
# If empty, copy normal training images:
cp -r datasets/MVTecAD/bottle/train/good calibration_images/
```

### Issue: "CUDA out of memory during quantization"

**Cause**: Model too large for GPU memory.

**Fix**:
```bash
# Use CPU for quantization
export CUDA_VISIBLE_DEVICES=-1

# Or reduce batch size
python scripts/quantize.py --batch-size 4 --num-calibration-batches 5 ...
```

### Issue: "Quantized model accuracy is poor"

**Diagnosis**:
1. Check correlation between original and quantized scores
2. Verify calibration data quality
3. Check if threshold needs adjustment

**Solutions**:
- Use more calibration data (`--num-calibration-batches 20`)
- Try different quantization method (e.g., dynamic instead of static)
- Adjust `THRESHOLD_MULTIPLIER` for quantized model
- Fall back to FP16 if INT8 is too aggressive

### Issue: "ONNX export failed"

**Cause**: Model contains unsupported PyTorch operations.

**Fix**:
- Check quantization script output for specific unsupported ops
- Simplify model if possible
- Use PyTorch's `torch.onnx.export` with `opset_version=14` or higher
- Consider using `dynamic_axes` for variable input sizes

### Issue: "Quantized model slower than original"

**Possible causes**:
- Small batch sizes (quantization overhead dominates)
- CPU without INT8 support (AVX2 vs AVX-512)
- Dynamic quantization (runtime quantization overhead)

**Solutions**:
- Increase batch size (if memory allows)
- Use static quantization for CPU
- Use FP16 for GPU
- Ensure you're benchmarking correctly (warm up GPU first)

### Issue: "Model size didn't change"

**Check**:
- Did quantization succeed? Check output for "✓ Quantization complete"
- Are you looking at the right file? Output is `model_quantized.ckpt`, not original
- Some methods (like ONNX) create separate `.onnx` file

**Verify**:
```bash
ls -lh models/quantized/model_quantized.ckpt
ls -lh models/original/model.ckpt
```

## Advanced Topics

### Quantization-Aware Training (QAT)

For maximum accuracy with quantization, consider QAT:

1. Modify model to simulate quantization during training
2. Fine-tune model with quantization noise
3. Result: Better accuracy than post-training quantization

**Note**: This requires modifying the training script and is more involved. See PyTorch's `torch.quantization.prepare_qat()`.

### Mixed Precision

Combine FP16 and FP32 in different layers:

```python
# Not directly supported by current script, but can be done manually
# Keep sensitive layers in FP32, quantize others
```

### Per-Channel Quantization

For better accuracy, use per-channel quantization (default in static_int8):

```python
# Already enabled in the quantization script
# Uses different scale factors per output channel
```

### Quantization for Specific Hardware

- **NVIDIA TensorRT**: Convert to TensorRT engine after quantization
- **Intel OpenVINO**: Use OpenVINO's Model Optimizer
- **ARM Compute Library**: Quantize for ARM Mali GPUs
- **Apple Core ML**: Use `coremltools` to convert and quantize

## Summary

| Method | Size Reduction | Speedup | Accuracy Loss | Calibration | Best For |
|--------|---------------|---------|---------------|-------------|----------|
| Dynamic INT8 | 75% | 2-3x | 0.5-1% | No | Quick CPU deployment |
| Static INT8 | 75% | 3-4x | 0.2-0.5% | Yes | Edge devices |
| FP16 | 50% | 1.2-1.5x | <0.1% | No | GPU deployment |
| ONNX Dynamic | 75% | 2-3x | 0.5-1% | No | Cross-platform |

## Next Steps

1. Run baseline benchmarks on your hardware
2. Choose quantization method based on deployment target
3. Quantize and validate accuracy
4. Deploy and monitor performance
5. See `DEPLOYMENT.md` for production deployment strategies
