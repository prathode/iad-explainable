"""
Production-ready configuration using Pydantic.

This module provides validated, environment-aware settings for the entire application.
All configuration is centralized and type-safe.
"""

from pydantic import Field, validator, PositiveInt
from pydantic_settings import BaseSettings
from typing import Dict, List, Optional, Any
from enum import Enum
import json
from pathlib import Path


class VLMBackend(str, Enum):
    """Supported VLM backends."""
    GEMINI = "gemini"
    QWEN = "qwen"
    MOCK = "mock"


class QuantizationType(str, Enum):
    """Supported quantization types."""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    Configuration can be set via:
    - Environment variables (prefixed with APP_)
    - .env file in project root
    - YAML config file (config_path)
    """

    # ──────────────────────────────────────────────────────────────
    # Application
    # ──────────────────────────────────────────────────────────────
    app_name: str = "Industrial Anomaly Detection"
    debug: bool = False
    log_level: LogLevel = LogLevel.INFO
    timezone: str = "UTC"

    # ──────────────────────────────────────────────────────────────
    # Model Settings
    # ──────────────────────────────────────────────────────────────
    image_size: PositiveInt = 256
    model_cache_size: PositiveInt = Field(default=30, ge=1, le=100)
    default_model: str = Field(default="patchcore", pattern="^(patchcore|efficientad)$")
    default_category: str = "bottle"

    # ──────────────────────────────────────────────────────────────
    # Thresholds & Sensitivity
    # ──────────────────────────────────────────────────────────────
    # Precomputed thresholds for each model and category (95th percentile of normal training scores)
    thresholds: Dict[str, Dict[str, float]] = Field(
        default_factory=lambda: {
            "patchcore": {
                "bottle": 0.3218444108963013,
                "cable": 0.34408192038536073,
                "capsule": 0.5454285681247711,
                "carpet": 0.3088440954685211,
                "grid": 0.25913039445877073,
                "hazelnut": 0.10068576037883759,
                "leather": 0.2726534068584442,
                "metal_nut": 0.34413049668073653,
                "pill": 0.26968240439891816,
                "screw": 0.49187072515487673,
                "tile": 0.3581161931157112,
                "toothbrush": 0.3721309259533882,
                "transistor": 0.45495494604110714,
                "wood": 0.1711873710155487,
                "zipper": 0.4981046631932258
            },
            "efficientad": {
                "bottle": 0.49928921461105347,
                "cable": 0.4673861160874367,
                "capsule": 0.5370000839233399,
                "carpet": 0.49847708493471143,
                "grid": 0.5295769184827804,
                "hazelnut": 0.5202932059764862,
                "leather": 0.504090940952301,
                "metal_nut": 0.5047085165977478,
                "pill": 0.5043391764163971,
                "screw": 0.7167768508195878,
                "tile": 0.5030474990606308,
                "toothbrush": 0.5439804702997207,
                "transistor": 0.5076832294464111,
                "wood": 0.5024313390254974,
                "zipper": 1.0
            }
        }
    )
    threshold_multiplier: float = Field(default=0.85, ge=0.1, le=2.0)

    @validator('thresholds')
    def validate_thresholds(cls, v):
        """Ensure all thresholds are valid floats between 0 and 1."""
        for model, categories in v.items():
            for cat, thresh in categories.items():
                if not 0 <= thresh <= 1:
                    raise ValueError(f"Threshold for {model}/{cat} must be in [0, 1], got {thresh}")
        return v

    # ──────────────────────────────────────────────────────────────
    # VLM Configuration
    # ──────────────────────────────────────────────────────────────
    vlm_backend: VLMBackend = VLMBackend.MOCK  # Default to mock for out-of-the-box testing
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-flash-lite-latest"
    qwen_model_path: Optional[str] = "models/qwen3.5-0.8b"
    vlm_timeout: PositiveInt = 30
    vlm_max_retries: PositiveInt = 3

    # ──────────────────────────────────────────────────────────────
    # Video Processing
    # ──────────────────────────────────────────────────────────────
    video_fps: PositiveInt = Field(default=30, ge=1, le=120)
    video_buffer_size: PositiveInt = Field(default=10, ge=1, le=100)
    temporal_smoothing_window: PositiveInt = Field(default=5, ge=1, le=30)
    anomaly_tracking_iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    keyframe_extraction_interval: PositiveInt = Field(default=10, ge=1, le=100)
    min_consecutive_anomalies: PositiveInt = Field(default=3, ge=1, le=20)

    # ──────────────────────────────────────────────────────────────
    # Quantization & Performance
    # ──────────────────────────────────────────────────────────────
    quantization_dtypes: List[QuantizationType] = Field(
        default_factory=lambda: [QuantizationType.FP32, QuantizationType.FP16, QuantizationType.INT8]
    )
    default_quantization: QuantizationType = QuantizationType.FP16
    benchmark_iterations: PositiveInt = Field(default=100, ge=10, le=10000)

    # ──────────────────────────────────────────────────────────────
    # Paths
    # ──────────────────────────────────────────────────────────────
    models_dir: str = "models"
    datasets_dir: str = "datasets"
    logs_dir: str = "logs"
    cache_dir: str = ".cache"
    config_path: Optional[str] = None  # Path to YAML config file (optional)

    # ──────────────────────────────────────────────────────────────
    # Hugging Face
    # ──────────────────────────────────────────────────────────────
    hf_repo_id: str = "micguida1/mvtec-anomaly-checkpoints"
    hf_token: Optional[str] = None
    hf_cache_dir: str = Field(default=".cache/huggingface", env="HF_HOME")

    # ──────────────────────────────────────────────────────────────
    # Gradio UI
    # ──────────────────────────────────────────────────────────────
    gradio_share: bool = False
    gradio_debug: bool = False
    gradio_server_name: str = Field(default="0.0.0.0", env="GRADIO_SERVER_NAME")
    gradio_server_port: PositiveInt = Field(default=7860, env="GRADIO_SERVER_PORT", ge=1024, le=65535)

    # ──────────────────────────────────────────────────────────────
    # Logging
    # ──────────────────────────────────────────────────────────────
    log_to_file: bool = True
    log_max_bytes: PositiveInt = 10 * 1024 * 1024  # 10 MB
    log_backup_count: PositiveInt = 5

    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"
        case_sensitive = False
        validate_assignment = True
        extra = "ignore"  # Ignore extra fields from environment

    @validator('gemini_api_key', always=True)
    def validate_gemini_key(cls, v, values):
        """Validate Gemini API key if gemini backend is selected."""
        vlm_backend = values.get('vlm_backend')
        # Only validate if vlm_backend is explicitly set to GEMINI
        if vlm_backend == VLMBackend.GEMINI and not v:
            raise ValueError("GEMINI_API_KEY is required when using Gemini backend")
        return v
    
    @validator('qwen_model_path', always=True)
    def validate_qwen_path(cls, v, values):
        """Validate Qwen model path if qwen backend is selected."""
        vlm_backend = values.get('vlm_backend')
        # Only validate if vlm_backend is explicitly set to QWEN
        if vlm_backend == VLMBackend.QWEN and not v:
            raise ValueError("QWEN_MODEL_PATH is required when using Qwen backend")
        return v

    @validator('config_path')
    def validate_config_path(cls, v):
        """Ensure config file exists if specified."""
        if v and not Path(v).exists():
            raise ValueError(f"Config file not found: {v}")
        return v

    def __init__(self, **kwargs):
        """Initialize settings, optionally loading from YAML config file."""
        super().__init__(**kwargs)

        # Load from YAML if config_path is provided
        config_path = kwargs.get('config_path') or self.config_path
        if config_path:
            self._load_from_yaml(config_path)

    def _load_from_yaml(self, config_path: str):
        """Load configuration from YAML file."""
        try:
            import yaml
            with open(config_path, 'r') as f:
                yaml_config = yaml.safe_load(f) or {}

            # Update settings from YAML (overrides environment)
            for key, value in yaml_config.items():
                if hasattr(self, key):
                    setattr(self, key, value)
        except ImportError:
            raise ImportError("PyYAML is required for YAML configuration. Install with: pip install pyyaml")
        except Exception as e:
            raise ValueError(f"Failed to load config from {config_path}: {e}")

    def get_model_dir(self, model_name: str) -> str:
        """Get directory path for a specific model."""
        base_dir = Path(self.models_dir)
        model_dir_map = {
            "patchcore": "Patchcore",
            "efficientad": "EfficientAd"
        }
        dir_name = model_dir_map.get(model_name, model_name)
        return str(base_dir / dir_name)

    def get_threshold(self, model_name: str, category: str) -> float:
        """Get threshold for a specific model and category, applying multiplier."""
        try:
            base_thresh = self.thresholds[model_name][category]
            return base_thresh * self.threshold_multiplier
        except KeyError:
            raise ValueError(f"Threshold not found for model '{model_name}' and category '{category}'")

    def get_available_categories(self) -> List[str]:
        """Get list of all available MVTec AD categories."""
        return list(self.thresholds.get("patchcore", {}).keys())

    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary (excluding sensitive data)."""
        data = self.dict()
        # Remove sensitive information
        data.pop('gemini_api_key', None)
        data.pop('hf_token', None)
        return data

    def to_yaml(self, path: Optional[str] = None) -> str:
        """Export settings to YAML format."""
        import yaml
        yaml_str = yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)
        if path:
            with open(path, 'w') as f:
                f.write(yaml_str)
        return yaml_str


# Global settings instance (singleton)
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    Get the global settings instance.

    Returns:
        Settings instance (singleton)

    Note:
        This function ensures settings are loaded only once.
        Call at application startup.
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """
    Reload settings from environment and config file.

    Returns:
        Fresh Settings instance
    """
    global _settings
    _settings = Settings()
    return _settings


# Convenience imports for backward compatibility
# These will be used by existing code during migration
def create_settings(**kwargs) -> Settings:
    """Create a new Settings instance with custom parameters."""
    return Settings(**kwargs)
