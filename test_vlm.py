#!/usr/bin/env python
"""
Test suite for VLM backend system.
Tests all available backends and fallback logic.
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.vlm import (
    create_vlm_backend,
    get_available_backends,
    create_backend_with_fallback,
    VLMBackend
)


def test_available_backends():
    """Test that we can discover available backends."""
    print("\n" + "="*60)
    print("Testing VLM Backend Discovery")
    print("="*60)
    
    backends = get_available_backends()
    print(f"  Available backends: {backends}")
    
    # Should at least have mock
    assert "mock" in backends, "Mock backend should always be available"
    print("  [OK] Backend discovery works")
    
    return backends


def test_mock_backend():
    """Test mock backend (no dependencies)."""
    print("\n" + "="*60)
    print("Testing Mock Backend")
    print("="*60)
    
    backend = create_vlm_backend("mock")
    assert backend is not None
    assert isinstance(backend, VLMBackend)
    
    # Test health check
    health = backend.health_check()
    assert health["healthy"] == True, f"Health check failed: {health}"
    print(f"  Health: {health}")
    
    # Test explanation
    explanation = backend.generate_explanation(
        image=np.zeros((256, 256, 3), dtype=np.uint8),
        bboxes=[[10, 10, 50, 50]],
        score=0.8,
        category="bottle"
    )
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    print(f"  Explanation: {explanation[:100]}...")
    
    # Test metadata
    metadata = backend.get_metadata()
    assert metadata.get("type") == "mock" or metadata.get("backend") == "mock"
    print(f"  Metadata: {metadata}")
    
    print("  [OK] Mock backend works correctly")


def test_gemini_backend():
    """Test Gemini backend (requires API key)."""
    print("\n" + "="*60)
    print("Testing Gemini Backend")
    print("="*60)
    
    # Check if API key is set
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("  [SKIP] GEMINI_API_KEY not set, skipping test")
        return
    
    try:
        backend = create_vlm_backend("gemini", api_key=api_key)
        assert backend is not None
        
        # Test health check
        health = backend.health_check()
        print(f"  Health: {health}")
        assert health["healthy"] == True, f"Health check failed: {health}"
        
        # Test explanation (simple)
        explanation = backend.explain_anomaly(
            image=None,  # Can test without image
            bboxes=[[10, 10, 50, 50]],
            score=0.8,
            category="bottle"
        )
        assert isinstance(explanation, str)
        assert len(explanation) > 0
        print(f"  Explanation: {explanation[:100]}...")
        
        print("  [OK] Gemini backend works correctly")
        
    except Exception as e:
        print(f"  [FAIL] Gemini backend test failed: {e}")
        raise


def test_qwen_backend():
    """Test Qwen backend (requires local model)."""
    print("\n" + "="*60)
    print("Testing Qwen Backend")
    print("="*60)
    
    # Check if model path is set
    model_path = os.getenv("QWEN_MODEL_PATH")
    if not model_path or not Path(model_path).exists():
        print("  [SKIP] QWEN_MODEL_PATH not set or model not found, skipping test")
        return
    
    try:
        backend = create_vlm_backend("qwen", model_path=model_path)
        assert backend is not None
        
        # Test health check
        health = backend.health_check()
        print(f"  Health: {health}")
        assert health["status"] == "healthy"
        
        print("  [OK] Qwen backend works correctly")
        
    except Exception as e:
        print(f"  [FAIL] Qwen backend test failed: {e}")
        raise


def test_fallback_logic():
    """Test fallback to mock when backend fails."""
    print("\n" + "="*60)
    print("Testing Fallback Logic")
    print("="*60)
    
    # Try to create with invalid backend
    try:
        backend = create_backend_with_fallback(
            primary="nonexistent",
            fallback="mock"
        )
        assert backend is not None
        metadata = backend.get_metadata()
        assert metadata.get("type") == "mock" or metadata.get("backend") == "mock"
        print("  [OK] Fallback to mock works")
    except Exception as e:
        print(f"  [FAIL] Fallback test failed: {e}")
        raise


def run_all_tests():
    """Run all VLM tests."""
    print("\n" + "="*60)
    print("VLM BACKEND TEST SUITE")
    print("="*60)
    
    try:
        backends = test_available_backends()
        test_mock_backend()
        test_gemini_backend()
        test_qwen_backend()
        test_fallback_logic()
        
        print("\n" + "="*60)
        print("ALL VLM TESTS PASSED [OK]")
        print("="*60)
        return True
        
    except Exception as e:
        print(f"\n[FAIL] VLM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
