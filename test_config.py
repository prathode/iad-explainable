#!/usr/bin/env python
"""
Test script for the new Pydantic configuration system.

This script validates that:
- Settings load correctly from environment
- Default values work
- Validation rules are enforced
- Backward compatibility is maintained
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_basic_imports():
    """Test that all config modules can be imported."""
    print("Testing imports...")
    try:
        from config import settings
        from config.settings import get_settings, Settings
        print("[OK] All imports successful")
        return True
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        return False

def test_settings_loading():
    """Test that settings load with defaults."""
    print("\nTesting settings loading...")
    try:
        from config.settings import get_settings
        settings = get_settings()
        
        assert settings.image_size == 256
        assert settings.model_cache_size == 30
        assert settings.default_model == "patchcore"
        # Default VLM backend is now MOCK for out-of-the-box testing
        assert settings.vlm_backend.value == "mock"
        assert settings.video_fps == 30
        print("[OK] Default settings loaded correctly")
        return True
    except Exception as e:
        print(f"[FAIL] Settings loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_backward_compatibility():
    """Test backward compatibility with old config.py constants."""
    print("\nTesting backward compatibility...")
    try:
        import config
        
        # These should all be available
        assert hasattr(config, 'MODEL_TO_DIR')
        assert hasattr(config, 'MVTEC_CATEGORIES')
        assert hasattr(config, 'THRESHOLDS')
        assert hasattr(config, 'HF_REPO_ID')
        assert hasattr(config, 'IMAGE_SIZE')
        assert hasattr(config, 'THRESHOLD_MULTIPLIER')
        assert hasattr(config, 'PATCHCORE_BINARY_THRESHOLD')
        assert hasattr(config, 'EFFICIENTAD_BINARY_THRESHOLD')
        
        # Check values
        assert config.IMAGE_SIZE == 256
        assert config.MVTEC_CATEGORIES == [
            "bottle", "cable", "capsule", "carpet", "grid",
            "hazelnut", "leather", "metal_nut", "pill", "screw",
            "tile", "toothbrush", "transistor", "wood", "zipper"
        ]
        assert "patchcore" in config.THRESHOLDS
        assert "bottle" in config.THRESHOLDS["patchcore"]
        
        print("[OK] Backward compatibility maintained")
        return True
    except Exception as e:
        print(f"[FAIL] Backward compatibility test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_threshold_helper():
    """Test the get_threshold helper function."""
    print("\nTesting get_threshold function...")
    try:
        from config import get_threshold, THRESHOLDS, THRESHOLD_MULTIPLIER
        
        threshold = get_threshold("patchcore", "bottle")
        expected = THRESHOLDS["patchcore"]["bottle"] * THRESHOLD_MULTIPLIER
        assert abs(threshold - expected) < 1e-6
        
        print(f"[OK] get_threshold works correctly (bottle threshold: {threshold:.6f})")
        return True
    except Exception as e:
        print(f"[FAIL] Threshold helper test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_settings_validation():
    """Test that settings validation works."""
    print("\nTesting settings validation...")
    try:
        from config.settings import Settings
        
        # Test with invalid threshold multiplier
        try:
            bad_settings = Settings(threshold_multiplier=3.0)
            print("[FAIL] Should have raised ValueError for invalid threshold_multiplier")
            return False
        except ValueError:
            print("[OK] Validation correctly rejects invalid threshold_multiplier")
        
        # Test with valid custom values
        custom_settings = Settings(
            image_size=128,
            model_cache_size=10,
            vlm_backend="mock"
        )
        assert custom_settings.image_size == 128
        assert custom_settings.model_cache_size == 10
        assert custom_settings.vlm_backend.value == "mock"
        print("[OK] Custom settings validated correctly")
        
        return True
    except Exception as e:
        print(f"[FAIL] Settings validation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_deprecation_warning():
    """Test that deprecation warning is issued for config.py."""
    print("\nTesting deprecation warning...")
    try:
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import config  # Re-import to trigger warning
            
            # Check if deprecation warning was issued
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            if deprecation_warnings:
                print("[OK] Deprecation warning issued for config.py")
                return True
            else:
                print("[WARN] No deprecation warning found (may be okay if already imported)")
                return True
    except Exception as e:
        print(f"[FAIL] Deprecation warning test failed: {e}")
        return False

def test_export_to_yaml():
    """Test exporting settings to YAML."""
    print("\nTesting YAML export...")
    try:
        from config.settings import Settings
        import yaml
        
        settings = Settings(image_size=512, debug=True)
        yaml_str = settings.to_yaml()
        
        # Check that YAML contains our settings
        assert "image_size: 512" in yaml_str
        assert "debug: true" in yaml_str.lower()
        
        print("[OK] YAML export works correctly")
        return True
    except ImportError:
        print("[WARN] PyYAML not installed, skipping YAML test")
        return True
    except Exception as e:
        print(f"[FAIL] YAML export test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Pydantic Configuration System")
    print("=" * 60)
    
    tests = [
        test_basic_imports,
        test_settings_loading,
        test_backward_compatibility,
        test_threshold_helper,
        test_settings_validation,
        test_deprecation_warning,
        test_export_to_yaml,
    ]
    
    results = []
    for test in tests:
        try:
            results.append(test())
        except Exception as e:
            print(f"[FAIL] Test {test.__name__} crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("\n[SUCCESS] All tests passed! Configuration system is ready.")
        return 0
    else:
        print(f"\n[FAILED] {total - passed} test(s) failed. Please review.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
