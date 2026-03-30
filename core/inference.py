"""
Inference module for anomaly detection.

This module handles image preprocessing, model inference, and basic output extraction.
It does not include postprocessing logic for mask generation.
"""

import cv2
import numpy as np
import torch

from config import IMAGE_SIZE


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    """
    Preprocess an image for model input.

    Args:
        image: Input image in RGB format (H, W, 3)

    Returns:
        Preprocessed tensor ready for model inference (1, 3, H, W)
    """
    # Resize to model input size
    img_resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    # Normalize to [0, 1]
    img = img_resized / 255.0

    # Transpose from (H, W, C) to (C, H, W)
    img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Convert to tensor
    tensor = torch.tensor(img, dtype=torch.float32)

    return tensor


def run_inference(model, image: np.ndarray, model_name: str, category: str):
    """
    Run inference on a single image.

    Args:
        model: Loaded anomaly detection model
        image: Input image in RGB format
        model_name: Name of the model being used
        category: MVTec AD category

    Returns:
        tuple: (heatmap, pred_mask_raw, score)
            - heatmap: Raw anomaly heatmap (H, W)
            - pred_mask_raw: Raw predicted mask if available (H, W) or None
            - score: Anomaly score (float)
    """
    # Preprocess the image
    tensor = preprocess_image(image)

    # Get device from model
    device = next(model.parameters()).device
    tensor = tensor.to(device)

    # Run inference
    with torch.no_grad():
        output = model(tensor)

    # Extract outputs based on output format with validation
    pred_mask_raw = None

    if hasattr(output, "anomaly_map") and hasattr(output, "pred_score"):
        heatmap = output.anomaly_map
        score = output.pred_score
        pred_mask_raw = getattr(output, "pred_mask", None)
    elif isinstance(output, dict) and "anomaly_map" in output and "pred_score" in output:
        heatmap = output["anomaly_map"]
        score = output["pred_score"]
        pred_mask_raw = output.get("pred_mask", None)
    elif isinstance(output, tuple) and len(output) >= 2:
        score, heatmap = output[0], output[1]
    else:
        raise ValueError(
            f"Model output must contain anomaly_map and pred_score. "
            f"Got output type: {type(output)}. "
            f"If using a dict, ensure it has 'anomaly_map' and 'pred_score' keys. "
            f"If using an object, ensure it has 'anomaly_map' and 'pred_score' attributes."
        )

    # Convert to numpy
    heatmap = heatmap.squeeze().cpu().numpy()
    
    # Convert score to a Python float, handling tensors and arrays with multiple elements
    if torch.is_tensor(score):
        score = score.cpu().numpy()
    score = np.squeeze(score)
    if isinstance(score, np.ndarray) and score.ndim > 0:
        score = score.mean()
    score = float(score)

    if pred_mask_raw is not None:
        pred_mask_raw = pred_mask_raw.squeeze().cpu().numpy()

    return heatmap, pred_mask_raw, score
