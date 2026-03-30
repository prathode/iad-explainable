"""
Configuration package.

This module provides backward compatibility by exposing the old config.py
constants while migrating to the new Pydantic-based settings system.

During transition period, existing code can continue to import from `config`
while new code should use `from config.settings import get_settings`.
"""

import warnings
from typing import Any, List

# Import the new settings system
from .settings import get_settings, Settings

# Load global settings
_settings = get_settings()

# ──────────────────────────────────────────────────────────────
# Backward Compatibility: Expose old constants
# ──────────────────────────────────────────────────────────────
# These are derived from the Pydantic settings to maintain compatibility
# with existing code that imports these constants directly from config.

# Model directory mapping (for backward compatibility)
MODEL_TO_DIR = {
    "patchcore": "Patchcore",
    "efficientad": "EfficientAd",
}

# MVTec AD categories - from settings
MVTEC_CATEGORIES = _settings.get_available_categories()

# Precomputed thresholds - from settings (direct access for compatibility)
THRESHOLDS = _settings.thresholds

# Hugging Face repository ID
HF_REPO_ID = _settings.hf_repo_id

# Image size for model input
IMAGE_SIZE = _settings.image_size

# Threshold multiplier for sensitivity adjustment
THRESHOLD_MULTIPLIER = _settings.threshold_multiplier

# Visualization parameters
HEATMAP_ALPHA = 0.5
OVERLAY_ALPHA = 0.5

# PatchCore specific parameters
PATCHCORE_BINARY_THRESHOLD = 0.60
PATCHCORE_MIN_CONTOUR_AREA = 100
PATCHCORE_MAX_INTENSITY_THRESHOLD = 0.75
PATCHCORE_BLUR_KERNEL = (7, 7)
PATCHCORE_MORPH_KERNEL = (5, 5)
PATCHCORE_FG_THRESHOLD = 15
PATCHCORE_FG_MORPH_KERNEL = (9, 9)

# EfficientAD specific parameters
EFFICIENTAD_BINARY_THRESHOLD = 0.5
EFFICIENTAD_MIN_CONTOUR_AREA = 5

# ──────────────────────────────────────────────────────────────
# Deprecation Warnings
# ──────────────────────────────────────────────────────────────

def __getattr__(name: str) -> Any:
    """
    Provide lazy access to settings with deprecation warnings.

    This function is called when an attribute is not found in the module.
    It attempts to get the value from settings and issues a deprecation warning.
    """
    # Map of old constant names to settings attributes
    # Note: Only include attributes that are NOT directly defined above
    mapping = {
        "THRESHOLDS": "thresholds",
        "HF_REPO_ID": "hf_repo_id",
        "IMAGE_SIZE": "image_size",
        "THRESHOLD_MULTIPLIER": "threshold_multiplier",
    }

    if name in mapping:
        warnings.warn(
            f"Direct import of '{name}' from 'config' is deprecated. "
            f"Use 'from config.settings import get_settings; settings = get_settings()' instead. "
            f"Alternatively, import specific values from 'config' module which maintains backward compatibility.",
            DeprecationWarning,
            stacklevel=2
        )
        # Return the value from settings
        attr = mapping[name]
        if callable(getattr(_settings, attr)):
            return getattr(_settings, attr)()
        return getattr(_settings, attr)

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


# ──────────────────────────────────────────────────────────────
# Helper Functions (Backward Compatible)
# ──────────────────────────────────────────────────────────────

def get_threshold(model_name: str, category: str) -> float:
    """
    Get the threshold for a specific model and category, applying the multiplier.

    Args:
        model_name: Name of the model
        category: MVTec AD category

    Returns:
        Adjusted threshold value
    """
    return _settings.get_threshold(model_name, category)


def get_available_categories() -> List[str]:
    """Get list of all available categories."""
    return _settings.get_available_categories()


# ──────────────────────────────────────────────────────────────
# Export Public API
# ─────────────────────────────────────────────────────────────_

__all__ = [
    # New API
    'Settings',
    'get_settings',
    'reload_settings',

    # Backward compatibility constants
    'MODEL_TO_DIR',
    'MVTEC_CATEGORIES',
    'THRESHOLDS',
    'HF_REPO_ID',
    'IMAGE_SIZE',
    'THRESHOLD_MULTIPLIER',
    'HEATMAP_ALPHA',
    'OVERLAY_ALPHA',
    'PATCHCORE_BINARY_THRESHOLD',
    'PATCHCORE_MIN_CONTOUR_AREA',
    'PATCHCORE_MAX_INTENSITY_THRESHOLD',
    'PATCHCORE_BLUR_KERNEL',
    'PATCHCORE_MORPH_KERNEL',
    'PATCHCORE_FG_THRESHOLD',
    'PATCHCORE_FG_MORPH_KERNEL',
    'EFFICIENTAD_BINARY_THRESHOLD',
    'EFFICIENTAD_MIN_CONTOUR_AREA',

    # Helper functions
    'get_threshold',
    'get_available_categories',
]
