"""
Main application entry point with Gradio UI.

This module orchestrates the anomaly detection pipeline by integrating
all core modules and providing a user-friendly web interface.
"""

import gradio as gr
import numpy as np
import cv2

from config import THRESHOLDS, MVTEC_CATEGORIES, IMAGE_SIZE, THRESHOLD_MULTIPLIER
from models.model_loader import load_model
from core.inference import run_inference
from core.postprocess import postprocess
from core.visualization import create_visuals
from core.explain import get_explanation, init_gemini_client


def get_threshold(model_name: str, category: str) -> float:
    """
    Get the threshold for a specific model and category, applying the multiplier.

    Args:
        model_name: Name of the model
        category: MVTec AD category

    Returns:
        Adjusted threshold value
    """
    base_thresh = THRESHOLDS[model_name][category]
    return base_thresh * THRESHOLD_MULTIPLIER


def get_status(score: float, model_name: str, category: str) -> str:
    """
    Determine the anomaly status based on score and threshold.

    Args:
        score: Anomaly score
        model_name: Name of the model
        category: MVTec AD category

    Returns:
        Status string with emoji
    """
    threshold = get_threshold(model_name, category)

    if score < threshold:
        return "🟢 Normal"
    elif score < threshold + 0.1:
        return "🟡 Slight Deviation"
    else:
        return "🔴 Strong Anomaly"


def is_valid_anomaly(score: float, model_name: str, category: str) -> bool:
    """
    Check if the score indicates a valid anomaly.

    Args:
        score: Anomaly score
        model_name: Name of the model
        category: MVTec AD category

    Returns:
        True if score exceeds threshold
    """
    threshold = get_threshold(model_name, category)
    return score > threshold


def scale_efficientad_score(score: float) -> float:
    """
    Scale EfficientAD score for better visualization and display.

    Args:
        score: Raw EfficientAD score

    Returns:
        Scaled score
    """
    if score < 0.5:
        return (score * 2) ** 2 / 4
    else:
        k = 500
        return 1 / (1 + np.exp(-k * (score - 0.5)))


def detect(image, model_name: str, category: str, gemini_client):
    """
    Main detection function that runs the full anomaly detection pipeline.

    Args:
        image: Input image (PIL Image or numpy array)
        model_name: Selected model name
        category: Selected MVTec AD category
        gemini_client: Initialized Gemini client for explanations

    Returns:
        Tuple of visualization outputs and metadata
    """
    if image is None:
        return None, None, None, None, "", "", "", None

    # Convert PIL Image to numpy array
    image_np = np.array(image)

    # Load model
    model = load_model(model_name, category)

    # Run inference to get raw outputs
    heatmap, pred_mask_raw, score = run_inference(model, image_np, model_name, category)

    # Determine if it's an anomaly
    is_anomaly = is_valid_anomaly(score, model_name, category)

    # Postprocess to get final mask and bounding boxes
    # Note: We pass the resized image for postprocessing
    img_resized = cv2.resize(image_np, (IMAGE_SIZE, IMAGE_SIZE))
    final_mask, bboxes, heatmap_vis = postprocess(heatmap, img_resized, model_name, is_anomaly)

    # Create visualizations
    original_vis, heatmap_color, overlay, mask_vis = create_visuals(
        image_np, heatmap_vis, final_mask, bboxes, model_name
    )

    # Get threshold and status
    threshold = get_threshold(model_name, category)
    status = get_status(score, model_name, category)

    # Scale score for display if using EfficientAD
    if model_name == "efficientad":
        display_score = scale_efficientad_score(score)
    else:
        display_score = score

    # Store state for explanation
    state = {
        "image": image_np,
        "bboxes": bboxes,
        "score": score,
        "category": category,
        "gemini_client": gemini_client
    }

    return (
        original_vis,
        heatmap_color,
        overlay,
        mask_vis,
        f"{display_score:.4f}",
        f"{threshold:.4f}",
        status,
        state
    )


def explain(state):
    """
    Generate an explanation for the detected anomaly.

    Args:
        state: State dictionary containing image, bboxes, score, category, and gemini_client

    Returns:
        Explanation text
    """
    if state is None:
        return "Run detection first."

    gemini_client = state.get("gemini_client")
    if gemini_client is None:
        return "Gemini client not initialized. Please set GEMINI_API_KEY environment variable."

    return get_explanation(
        state["image"],
        state["bboxes"],
        state["score"],
        state["category"],
        gemini_client
    )


def create_ui(gemini_client):
    """
    Create and configure the Gradio UI.

    Args:
        gemini_client: Initialized Gemini client

    Returns:
        Gradio Blocks interface
    """
    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🔍 Industrial Anomaly Detection")
        gr.Markdown("PatchCore + EfficientAD + Explainable AI")

        state = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Upload Image", type="numpy", height=300)

                model_dropdown = gr.Dropdown(
                    choices=["patchcore", "efficientad"],
                    value="patchcore",
                    label="Model"
                )

                category_dropdown = gr.Dropdown(
                    choices=list(THRESHOLDS["patchcore"].keys()),
                    value="bottle",
                    label="Category"
                )

                detect_btn = gr.Button("🚀 Run Detection")
                explain_btn = gr.Button("🧠 Explain Anomaly")

            with gr.Column(scale=2):
                with gr.Row():
                    out_original = gr.Image(label="Original")
                    out_heatmap = gr.Image(label="Heatmap")

                with gr.Row():
                    out_overlay = gr.Image(label="Overlay")
                    out_mask = gr.Image(label="Predicted Mask")

                with gr.Row():
                    score_box = gr.Textbox(label="Score")
                    threshold_box = gr.Textbox(label="Threshold")
                    status_box = gr.Textbox(label="Status")

                explanation_box = gr.Textbox(label="Explanation", lines=3)

        # Button actions
        detect_btn.click(
            fn=lambda img, model, cat: detect(img, model, cat, gemini_client),
            inputs=[input_image, model_dropdown, category_dropdown],
            outputs=[
                out_original,
                out_heatmap,
                out_overlay,
                out_mask,
                score_box,
                threshold_box,
                status_box,
                state
            ],
        )

        explain_btn.click(
            fn=explain,
            inputs=[state],
            outputs=explanation_box
        )

    return demo


def main():
    """Main entry point for the application."""
    import os
    from dotenv import load_dotenv

    # Load environment variables
    load_dotenv()

    # Get Gemini API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Please set it in .env file or environment variables."
        )

    # Initialize Gemini client
    gemini_client = init_gemini_client(api_key)

    # Create and launch UI
    demo = create_ui(gemini_client)
    
    # Configure Gradio settings from environment variables
    share = os.getenv("GRADIO_SHARE", "False").lower() == "true"
    debug = os.getenv("GRADIO_DEBUG", "False").lower() == "true"
    
    demo.launch(share=share, debug=debug)


if __name__ == "__main__":
    main()
