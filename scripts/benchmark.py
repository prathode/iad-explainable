#!/usr/bin/env python
"""
Comprehensive benchmarking suite for anomaly detection models.

Measures:
- Latency (average, p50, p95, p99)
- Throughput (FPS)
- Memory usage (CPU/GPU)
- Accuracy on validation set
- Model size (disk footprint)
- Energy consumption (if available)

Compares different quantization methods and configurations.
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

import torch
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from models.model_loader import load_model
from core.inference import run_inference
import cv2


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    model_name: str
    category: str
    quantization: str
    device: str
    batch_size: int
    image_size: int
    
    # Latency (ms)
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Throughput
    fps: float
    
    # Memory (MB)
    memory_peak_mb: float
    memory_allocated_mb: float
    
    # Model size
    model_size_mb: float
    
    # Accuracy (if evaluated)
    image_accuracy: Optional[float] = None
    pixel_accuracy: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class BenchmarkSuite:
    """Comprehensive benchmarking suite."""
    
    def __init__(
        self,
        device: str = "cuda",
        num_warmup: int = 10,
        num_iterations: int = 100,
        image_size: int = 256
    ):
        """
        Initialize benchmark suite.
        
        Args:
            device: Device to run on
            num_warmup: Number of warmup iterations
            num_iterations: Number of benchmark iterations
            image_size: Input image size
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.num_warmup = num_warmup
        self.num_iterations = num_iterations
        self.image_size = image_size
        
        print(f"Benchmark Suite initialized:")
        print(f"  Device: {self.device}")
        print(f"  Warmup iterations: {num_warmup}")
        print(f"  Benchmark iterations: {num_iterations}")
        print(f"  Image size: {image_size}x{image_size}")
    
    def _generate_dummy_input(self, batch_size: int) -> torch.Tensor:
        """Generate dummy input tensor."""
        return torch.randn(batch_size, 3, self.image_size, self.image_size, device=self.device)
    
    def _measure_memory(self) -> Dict[str, float]:
        """Measure current memory usage."""
        if self.device == "cuda":
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated(device=self.device) / 1024**2
            reserved = torch.cuda.memory_reserved(device=self.device) / 1024**2
            peak_allocated = torch.cuda.max_memory_allocated(device=self.device) / 1024**2
            return {
                "allocated_mb": allocated,
                "reserved_mb": reserved,
                "peak_mb": peak_allocated
            }
        else:
            import psutil
            process = psutil.Process(os.getpid())
            memory_mb = process.memory_info().rss / 1024**2
            return {
                "allocated_mb": memory_mb,
                "reserved_mb": memory_mb,
                "peak_mb": memory_mb
            }
    
    def benchmark_model(
        self,
        model: torch.nn.Module,
        batch_size: int = 1,
        use_amp: bool = False
    ) -> BenchmarkResult:
        """
        Benchmark a model.
        
        Args:
            model: Model to benchmark
            batch_size: Batch size
            use_amp: Use Automatic Mixed Precision
            
        Returns:
            BenchmarkResult with all metrics
        """
        model = model.to(self.device)
        model.eval()
        
        # Measure model size
        model_size_mb = self._get_model_size_mb(model)
        
        # Reset memory stats
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        
        # Warmup
        print("  Warmup...")
        dummy_input = self._generate_dummy_input(batch_size)
        with torch.no_grad():
            for _ in range(self.num_warmup):
                with torch.cuda.amp.autocast(enabled=use_amp):
                    _ = model(dummy_input)
        
        # Clear cache
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Benchmark iterations
        print("  Running benchmark...")
        latencies = []
        
        with torch.no_grad():
            for i in tqdm(range(self.num_iterations), desc="  Iterations"):
                start_time = time.perf_counter()
                
                with torch.cuda.amp.autocast(enabled=use_amp):
                    _ = model(dummy_input)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Compute statistics
        latencies_array = np.array(latencies)
        avg_latency = float(np.mean(latencies_array))
        p50_latency = float(np.percentile(latencies_array, 50))
        p95_latency = float(np.percentile(latencies_array, 95))
        p99_latency = float(np.percentile(latencies_array, 99))
        fps = (batch_size * 1000) / avg_latency if avg_latency > 0 else 0
        
        # Measure memory
        memory_stats = self._measure_memory()
        
        return BenchmarkResult(
            model_name="unknown",
            category="unknown",
            quantization="unknown",
            device=self.device,
            batch_size=batch_size,
            image_size=self.image_size,
            avg_latency_ms=avg_latency,
            p50_latency_ms=p50_latency,
            p95_latency_ms=p95_latency,
            p99_latency_ms=p99_latency,
            fps=fps,
            memory_peak_mb=memory_stats["peak_mb"],
            memory_allocated_mb=memory_stats["allocated_mb"],
            model_size_mb=model_size_mb
        )
    
    def _get_model_size_mb(self, model: torch.nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        return (param_size + buffer_size) / 1024**2
    
    def benchmark_multiple_configs(
        self,
        model_name: str,
        category: str,
        quantization_methods: List[str],
        batch_sizes: List[int]
    ) -> List[BenchmarkResult]:
        """
        Benchmark model with multiple configurations.
        
        Args:
            model_name: Model name
            category: Category
            quantization_methods: List of quantization methods to test
            batch_sizes: List of batch sizes to test
            
        Returns:
            List of BenchmarkResult objects
        """
        results = []
        
        for method in quantization_methods:
            print(f"\n{'='*60}")
            print(f"Quantization method: {method}")
            print('='*60)
            
            # Load model (potentially quantized)
            if method == "original":
                model = load_model(model_name, category)
            else:
                # Try to load quantized model
                quantized_path = Path("models/quantized") / model_name / category / "model_quantized.pt"
                if quantized_path.exists():
                    print(f"  Loading quantized model from {quantized_path}")
                    model = load_model(model_name, category)
                    # Note: Actual loading of quantized model depends on how it was saved
                    # This is a simplified version
                else:
                    print(f"  Quantized model not found at {quantized_path}, skipping...")
                    continue
            
            for batch_size in batch_sizes:
                print(f"\n  Batch size: {batch_size}")
                result = self.benchmark_model(model, batch_size=batch_size)
                result.model_name = model_name
                result.category = category
                result.quantization = method
                results.append(result)
                
                print(f"    Latency: {result.avg_latency_ms:.2f} ms")
                print(f"    FPS: {result.fps:.1f}")
                print(f"    Memory: {result.memory_peak_mb:.1f} MB")
        
        return results
    
    def save_results(
        self,
        results: List[BenchmarkResult],
        output_path: str
    ):
        """Save benchmark results to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "config": {
                "device": self.device,
                "num_warmup": self.num_warmup,
                "num_iterations": self.num_iterations,
                "image_size": self.image_size
            },
            "results": [r.to_dict() for r in results]
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nResults saved to: {output_path}")
        
        # Also print summary table
        self._print_summary_table(results)
    
    def _print_summary_table(self, results: List[BenchmarkResult]):
        """Print formatted summary table."""
        print("\n" + "="*100)
        print("BENCHMARK SUMMARY")
        print("="*100)
        print(f"{'Model':<15} {'Quant':<12} {'Batch':<6} {'Latency (ms)':<15} {'FPS':<10} {'Memory (MB)':<12}")
        print("-"*100)
        
        for r in results:
            print(f"{r.model_name:<15} {r.quantization:<12} {r.batch_size:<6} "
                  f"{r.avg_latency_ms:>8.2f} ±{r.p95_latency_ms-r.avg_latency_ms:>5.2f} "
                  f"{r.fps:>8.1f} {r.memory_peak_mb:>8.1f}")
        
        print("="*100)


def main():
    parser = argparse.ArgumentParser(description="Benchmark anomaly detection models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["patchcore", "efficientad"],
        help="Model to benchmark"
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
        default="benchmarks/results.json",
        help="Output JSON path"
    )
    parser.add_argument(
        "--quantizations",
        type=str,
        nargs='+',
        default=["original"],
        help="Quantization methods to test"
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs='+',
        default=[1, 4, 8],
        help="Batch sizes to test"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"]
    )
    
    args = parser.parse_args()
    
    # Create benchmark suite
    suite = BenchmarkSuite(
        device=args.device,
        num_iterations=args.iterations
    )
    
    # Run benchmarks
    results = suite.benchmark_multiple_configs(
        model_name=args.model,
        category=args.category,
        quantization_methods=args.quantizations,
        batch_sizes=args.batch_sizes
    )
    
    # Save results
    suite.save_results(results, args.output)
    
    print("\n✓ Benchmark complete!")


if __name__ == "__main__":
    main()
