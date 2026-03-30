#!/usr/bin/env python
"""
Model quantization script for anomaly detection models.

Supports:
- Dynamic quantization (INT8)
- Static quantization (INT8) with calibration
- FP16 quantization (half precision)
- ONNX export and quantization

Optimizes models for edge deployment and resource-constrained environments.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic, QuantStub, DeQuantStub

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from models.model_loader import load_model, clear_model_cache


class QuantizedModel(nn.Module):
    """Wrapper for quantized models with quantization stubs."""
    
    def __init__(self, model: nn.Module):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()
    
    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def quantize_dynamic_pt(
    model: nn.Module,
    dtype: torch.dtype = torch.qint8
) -> nn.Module:
    """
    Apply dynamic quantization to PyTorch model.
    
    Args:
        model: PyTorch model
        dtype: Quantized dtype (torch.qint8 or torch.quint8)
        
    Returns:
        Quantized model
    """
    print("  Applying dynamic quantization...")
    
    # Quantize linear and LSTM layers
    quantized_model = quantize_dynamic(
        model,
        {nn.Linear, nn.Conv2d},
        dtype=dtype
    )
    
    print("  ✓ Dynamic quantization complete")
    return quantized_model


def quantize_static_pt(
    model: nn.Module,
    calibration_data: torch.utils.data.DataLoader,
    dtype: torch.dtype = torch.qint8
) -> nn.Module:
    """
    Apply static quantization with calibration.
    
    Args:
        model: PyTorch model (must be in eval mode)
        calibration_data: DataLoader for calibration
        dtype: Quantized dtype
        
    Returns:
        Quantized model
    """
    print("  Preparing model for static quantization...")
    
    # Wrap model with quantization stubs
    quantized_model = QuantizedModel(model)
    quantized_model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    
    # Prepare for quantization
    torch.quantization.prepare(quantized_model, inplace=True)
    
    # Calibrate with sample data
    print("  Running calibration...")
    quantized_model.eval()
    with torch.no_grad():
        for batch in calibration_data:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            quantized_model(batch)
    
    # Convert to quantized model
    torch.quantization.convert(quantized_model, inplace=True)
    
    print("  ✓ Static quantization complete")
    return quantized_model


def convert_to_fp16(
    model: nn.Module,
    use_amp: bool = False
) -> nn.Module:
    """
    Convert model to half precision (FP16).
    
    Args:
        model: PyTorch model
        use_amp: Whether to use Automatic Mixed Precision
        
    Returns:
        Model in FP16
    """
    print("  Converting to FP16...")
    
    if use_amp:
        # Keep model in FP32 but use AMP for inference
        print("  Using Automatic Mixed Precision (AMP)")
        return model
    else:
        # Convert model weights to FP16
        model = model.half()
        print("  ✓ FP16 conversion complete")
        return model


def export_to_onnx(
    model: nn.Module,
    input_shape: tuple = (1, 3, 256, 256),
    output_path: str = "model_quantized.onnx",
    dynamic_axes: Optional[Dict] = None
) -> str:
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        output_path: Output ONNX file path
        dynamic_axes: Dynamic axes for variable batch size
        
    Returns:
        Path to exported ONNX model
    """
    print(f"  Exporting to ONNX: {output_path}")
    
    model.eval()
    dummy_input = torch.randn(input_shape)
    
    if dynamic_axes is None:
        dynamic_axes = {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print("  ✓ ONNX export complete")
    return output_path


def quantize_onnx(
    onnx_path: str,
    output_path: Optional[str] = None,
    quantization_type: str = "dynamic"
) -> str:
    """
    Quantize ONNX model using ONNX Runtime.
    
    Args:
        onnx_path: Path to ONNX model
        output_path: Output path for quantized model
        quantization_type: "dynamic" or "static"
        
    Returns:
        Path to quantized ONNX model
    """
    try:
        import onnx
        from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType
    except ImportError:
        raise ImportError(
            "ONNX and ONNX Runtime are required for ONNX quantization. "
            "Install with: pip install onnx onnxruntime"
        )
    
    print(f"  Quantizing ONNX model ({quantization_type})...")
    
    if output_path is None:
        output_path = onnx_path.replace('.onnx', '_quantized.onnx')
    
    # Load model
    onnx_model = onnx.load(onnx_path)
    
    # Apply quantization
    if quantization_type == "dynamic":
        quantized_model = quantize_dynamic(
            onnx_model,
            output_path,
            weight_type=QuantType.QUInt8
        )
    elif quantization_type == "static":
        # Static quantization requires calibration data
        raise NotImplementedError(
            "Static quantization for ONNX requires calibration data. "
            "Use dynamic quantization for now."
        )
    else:
        raise ValueError(f"Unknown quantization type: {quantization_type}")
    
    print("  ✓ ONNX quantization complete")
    return output_path


def benchmark_model(
    model: nn.Module,
    input_shape: tuple = (1, 3, 256, 256),
    num_iterations: int = 100,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Benchmark model performance.
    
    Args:
        model: Model to benchmark
        input_shape: Input tensor shape
        num_iterations: Number of iterations for averaging
        device: Device to run on
        
    Returns:
        Dictionary with latency and memory stats
    """
    import time
    
    model.eval()
    model = model.to(device)
    dummy_input = torch.randn(input_shape, device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Benchmark
    torch.cuda.synchronize() if device == "cuda" else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if device == "cuda" else None
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / num_iterations * 1000  # ms
    
    # Memory usage
    if device == "cuda":
        memory_allocated = torch.cuda.max_memory_allocated(device) / 1024**2  # MB
        memory_reserved = torch.cuda.max_memory_reserved(device) / 1024**2  # MB
    else:
        memory_allocated = 0
        memory_reserved = 0
    
    return {
        "avg_latency_ms": avg_latency,
        "memory_allocated_mb": memory_allocated,
        "memory_reserved_mb": memory_reserved,
        "throughput_fps": 1000 / avg_latency if avg_latency > 0 else 0
    }


def save_quantized_model(
    model: nn.Module,
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None
):
    """
    Save quantized model with metadata.
    
    Args:
        model: Quantized model
        output_path: Save path
        metadata: Additional metadata to save
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model
    torch.save(model.state_dict(), output_path)
    
    # Save metadata if provided
    if metadata:
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    print(f"  ✓ Model saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Quantize anomaly detection models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["patchcore", "efficientad"],
        help="Model to quantize"
    )
    parser.add_argument(
        "--category",
        type=str,
        required=True,
        help="MVTec AD category"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/quantized",
        help="Output directory"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="dynamic",
        choices=["dynamic", "static", "fp16", "onnx_dynamic"],
        help="Quantization method"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="int8",
        choices=["int8", "fp16"],
        help="Quantized data type"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmarks before and after quantization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for quantization"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print(f"QUANTIZATION: {args.model}/{args.category}")
    print(f"Method: {args.method}, dtype: {args.dtype}")
    print("="*60 + "\n")
    
    # Check device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU")
        args.device = "cpu"
    
    # Load model
    print(f"Loading model: {args.model}/{args.category}")
    model = load_model(args.model, args.category)
    model = model.to(args.device)
    model.eval()
    
    # Benchmark original model if requested
    original_stats = None
    if args.benchmark:
        print("\nBenchmarking original model...")
        original_stats = benchmark_model(model, device=args.device)
        print(f"  Latency: {original_stats['avg_latency_ms']:.2f} ms")
        print(f"  Memory: {original_stats['memory_allocated_mb']:.1f} MB")
        print(f"  Throughput: {original_stats['throughput_fps']:.1f} FPS")
    
    # Apply quantization
    print("\nApplying quantization...")
    quantized_model = model
    
    if args.method == "dynamic":
        quantized_model = quantize_dynamic_pt(model)
    elif args.method == "fp16":
        quantized_model = convert_to_fp16(model, use_amp=False)
    elif args.method == "onnx_dynamic":
        # Export to ONNX first
        onnx_path = f"{args.output}/{args.model}_{args.category}.onnx"
        export_to_onnx(model, output_path=onnx_path)
        
        # Then quantize ONNX
        quantized_onnx_path = quantize_onnx(onnx_path, quantization_type="dynamic")
        print(f"\n✓ Quantized ONNX model saved to: {quantized_onnx_path}")
        return
    
    # Benchmark quantized model if requested
    if args.benchmark:
        print("\nBenchmarking quantized model...")
        quantized_stats = benchmark_model(quantized_model, device=args.device)
        print(f"  Latency: {quantized_stats['avg_latency_ms']:.2f} ms")
        print(f"  Memory: {quantized_stats['memory_allocated_mb']:.1f} MB")
        print(f"  Throughput: {quantized_stats['throughput_fps']:.1f} FPS")
        
        if original_stats:
            print("\nComparison:")
            speedup = original_stats['avg_latency_ms'] / quantized_stats['avg_latency_ms']
            memory_reduction = (1 - quantized_stats['memory_allocated_mb'] / original_stats['memory_allocated_mb']) * 100
            print(f"  Speedup: {speedup:.2f}x")
            print(f"  Memory reduction: {memory_reduction:.1f}%")
    
    # Save quantized model
    output_dir = Path(args.output) / args.model / args.category
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "model_quantized.pt"
    metadata = {
        "model": args.model,
        "category": args.category,
        "method": args.method,
        "dtype": args.dtype,
        "device": args.device
    }
    
    if original_stats and quantized_stats:
        metadata["original_latency_ms"] = original_stats['avg_latency_ms']
        metadata["quantized_latency_ms"] = quantized_stats['avg_latency_ms']
        metadata["speedup"] = speedup
        metadata["memory_reduction_percent"] = memory_reduction
    
    save_quantized_model(quantized_model, str(output_path), metadata)
    
    print("\n" + "="*60)
    print("QUANTIZATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
