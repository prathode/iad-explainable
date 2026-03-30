"""
Configuration settings for the anomaly detection project.

.. deprecated::
    This module is deprecated and will be removed in a future version.
    Use :mod:`config.settings` for the new Pydantic-based configuration system.

This module now re-exports from the new config package for backward compatibility.
See config/__init__.py for details.
"""

import warnings

# Emit deprecation warning on import
warnings.warn(
    "The 'config.py' module is deprecated. "
    "Use 'from config import settings' or 'from config.settings import get_settings' instead. "
    "This module will be removed in a future version.",
    DeprecationWarning,
    stacklevel=2
)

# Re-export from the new config package for backward compatibility
from config import (
    MODEL_TO_DIR,
    MVTEC_CATEGORIES,
    THRESHOLDS,
    HF_REPO_ID,
    IMAGE_SIZE,
    THRESHOLD_MULTIPLIER,
    HEATMAP_ALPHA,
    OVERLAY_ALPHA,
    PATCHCORE_BINARY_THRESHOLD,
    PATCHCORE_MIN_CONTOUR_AREA,
    PATCHCORE_MAX_INTENSITY_THRESHOLD,
    PATCHCORE_BLUR_KERNEL,
    PATCHCORE_MORPH_KERNEL,
    PATCHCORE_FG_THRESHOLD,
    PATCHCORE_FG_MORPH_KERNEL,
    EFFICIENTAD_BINARY_THRESHOLD,
    EFFICIENTAD_MIN_CONTOUR_AREA,
    get_threshold,
    get_available_categories,
)

__all__ = [
    "MODEL_TO_DIR",
    "MVTEC_CATEGORIES",
    "THRESHOLDS",
    "HF_REPO_ID",
    "IMAGE_SIZE",
    "THRESHOLD_MULTIPLIER",
    "HEATMAP_ALPHA",
    "OVERLAY_ALPHA",
    "PATCHCORE_BINARY_THRESHOLD",
    "PATCHCORE_MIN_CONTOUR_AREA",
    "PATCHCORE_MAX_INTENSITY_THRESHOLD",
    "PATCHCORE_BLUR_KERNEL",
    "PATCHCORE_MORPH_KERNEL",
    "PATCHCORE_FG_THRESHOLD",
    "PATCHCORE_FG_MORPH_KERNEL",
    "EFFICIENTAD_BINARY_THRESHOLD",
    "EFFICIENTAD_MIN_CONTOUR_AREA",
    "get_threshold",
    "get_available_categories",
]
