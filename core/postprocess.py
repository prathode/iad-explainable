"""
Postprocessing module for anomaly detection.

This module handles mask generation, bounding box extraction, and validation
from raw anomaly heatmaps. It contains model-specific logic for both PatchCore
and EfficientAD.
"""

import cv2
import numpy as np

from config import (
    PATCHCORE_BINARY_THRESHOLD,
    PATCHCORE_MIN_CONTOUR_AREA,
    PATCHCORE_MAX_INTENSITY_THRESHOLD,
    PATCHCORE_BLUR_KERNEL,
    PATCHCORE_MORPH_KERNEL,
    PATCHCORE_FG_THRESHOLD,
    PATCHCORE_FG_MORPH_KERNEL,
    EFFICIENTAD_BINARY_THRESHOLD,
    EFFICIENTAD_MIN_CONTOUR_AREA,
)


def postprocess_patchcore(heatmap: np.ndarray, original_image: np.ndarray, is_anomaly: bool):
    """
    Postprocess heatmap for PatchCore model.

    Args:
        heatmap: Raw anomaly heatmap (H, W)
        original_image: Original resized image (H, W, 3)
        is_anomaly: Whether the image is classified as an anomaly

    Returns:
        tuple: (final_mask, bboxes, heatmap_vis)
            - final_mask: Binary mask of anomaly regions (uint8)
            - bboxes: List of bounding boxes [x1, y1, x2, y2]
            - heatmap_vis: Normalized heatmap for visualization (H, W)
    """
    h, w = heatmap.shape

    # Blur the heatmap for smoother contours
    heatmap_blurred = cv2.GaussianBlur(heatmap, PATCHCORE_BLUR_KERNEL, 0)

    # Normalize to [0, 1] with robust handling of constant heatmaps
    h_min = float(heatmap_blurred.min())
    h_max = float(heatmap_blurred.max())
    h_range = h_max - h_min
    if h_range < 1e-6:
        # Heatmap is essentially constant, normalize to all zeros
        heatmap_vis = np.zeros_like(heatmap_blurred)
    else:
        heatmap_vis = (heatmap_blurred - h_min) / h_range

    # Foreground masking to ignore background
    gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
    _, fg_mask = cv2.threshold(gray, PATCHCORE_FG_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel_fg = np.ones(PATCHCORE_FG_MORPH_KERNEL, np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_fg)

    heatmap_vis[fg_mask == 0] = 0

    # Initialize outputs
    final_mask = np.zeros_like(heatmap_vis, dtype=np.uint8)
    bboxes = []

    if is_anomaly:
        # Threshold to binary
        binary = (heatmap_vis > PATCHCORE_BINARY_THRESHOLD).astype(np.uint8) * 255

        # Morphological operations to clean up
        kernel = np.ones(PATCHCORE_MORPH_KERNEL, np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter valid contours based on area and intensity
        valid_contours = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch

            if area < PATCHCORE_MIN_CONTOUR_AREA:
                continue

            # Check max intensity within contour
            mask_temp = np.zeros_like(heatmap_vis, dtype=np.uint8)
            cv2.drawContours(mask_temp, [c], -1, 1, thickness=-1)
            max_intensity = heatmap_vis[mask_temp == 1].max()

            if max_intensity > PATCHCORE_MAX_INTENSITY_THRESHOLD:
                valid_contours.append(c)

        # Draw valid contours and extract bounding boxes
        if valid_contours:
            valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)
            cv2.drawContours(final_mask, valid_contours, -1, 255, thickness=-1)

            for c in valid_contours:
                x, y, cw, ch = cv2.boundingRect(c)
                bboxes.append([x, y, x + cw, y + ch])

    return final_mask, bboxes, heatmap_vis


def postprocess_efficientad(heatmap: np.ndarray, is_anomaly: bool):
    """
    Postprocess heatmap for EfficientAD model.

    Args:
        heatmap: Raw anomaly heatmap (H, W)
        is_anomaly: Whether the image is classified as an anomaly

    Returns:
        tuple: (final_mask, bboxes, heatmap_vis)
            - final_mask: Binary mask of anomaly regions (uint8)
            - bboxes: List of bounding boxes [x1, y1, x2, y2]
            - heatmap_vis: Normalized heatmap for visualization (H, W)
    """
    h, w = heatmap.shape

    # Normalize with adaptive strategy and robust handling
    amap_min = float(heatmap.min())
    amap_max = float(heatmap.max())
    amap_range = amap_max - amap_min

    if amap_range < 0.1:
        if amap_range > 1e-6:
            heatmap_vis = (heatmap - amap_min) / amap_range
        else:
            # Heatmap is essentially constant
            heatmap_vis = np.zeros_like(heatmap)
    else:
        # Clip to [0, 1] range, assuming heatmap is already roughly normalized
        heatmap_vis = np.clip(heatmap, 0, 1)

    # Dim the heatmap if not an anomaly
    if not is_anomaly:
        heatmap_vis = heatmap_vis * 0.3

    # Initialize outputs
    final_mask = np.zeros_like(heatmap, dtype=np.uint8)
    bboxes = []

    if is_anomaly:
        # Threshold exactly at 0.5
        binary = (heatmap_vis > EFFICIENTAD_BINARY_THRESHOLD).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter by minimum area
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw * ch > EFFICIENTAD_MIN_CONTOUR_AREA:
                cv2.drawContours(final_mask, [c], -1, 255, thickness=-1)
                bboxes.append([x, y, x + cw, y + ch])

    return final_mask, bboxes, heatmap_vis


def postprocess(heatmap: np.ndarray, original_image: np.ndarray, model_name: str, is_anomaly: bool):
    """
    Main postprocessing function that routes to the appropriate model-specific processor.

    Args:
        heatmap: Raw anomaly heatmap (H, W)
        original_image: Original resized image (H, W, 3)
        model_name: Name of the model ("patchcore" or "efficientad")
        is_anomaly: Whether the image is classified as an anomaly

    Returns:
        tuple: (final_mask, bboxes, heatmap_vis)
    """
    if model_name == "efficientad":
        return postprocess_efficientad(heatmap, is_anomaly)
    else:
        return postprocess_patchcore(heatmap, original_image, is_anomaly)
