"""
Main application entry point with Gradio UI.

This module orchestrates the anomaly detection pipeline by integrating
all core modules and providing a user-friendly web interface.
"""

import gradio as gr
import numpy as np
import cv2
import os
from pathlib import Path
from dotenv import load_dotenv

# Import configuration - using new Pydantic settings system
from config import (
    THRESHOLDS,
    MVTEC_CATEGORIES,
    IMAGE_SIZE,
    THRESHOLD_MULTIPLIER,
    get_settings,
)
from models.model_loader import load_model
from core.inference import run_inference
from core.postprocess import postprocess
from core.visualization import create_visuals
from core.vlm import get_available_backends
from core.explain import get_explanation, init_vlm_client
from core.video import (
    VideoProcessor,
    VideoProcessingConfig,
    process_video_file,
    process_webcam
)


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
        return "Normal"
    elif score < threshold + 0.1:
        return "Slight Deviation"
    else:
        return "Strong Anomaly"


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


def detect(image, model_name: str, category: str, vlm_client):
    """
    Main detection function that runs the full anomaly detection pipeline.

    Args:
        image: Input image (PIL Image or numpy array)
        model_name: Selected model name
        category: Selected MVTec AD category
        vlm_client: Initialized VLM client for explanations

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
        "vlm_client": vlm_client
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
        state: State dictionary containing image, bboxes, score, category, and vlm_client

    Returns:
        Explanation text
    """
    if state is None:
        return "Run detection first."

    vlm_client = state.get("vlm_client")
    if vlm_client is None:
        return "VLM client not initialized. Please check your VLM configuration."

    return get_explanation(
        state["image"],
        state["bboxes"],
        state["score"],
        state["category"],
        vlm_client
    )


def process_video(
    video_path: str,
    model_name: str,
    category: str,
    target_fps: float,
    smoothing_method: str,
    progress=gr.Progress()
):
    """
    Process video file and return analysis results.

    Args:
        video_path: Path to video file
        model_name: Model to use
        category: MVTec AD category
        target_fps: Target processing FPS
        smoothing_method: Temporal smoothing method

    Returns:
        Tuple of visualizations and summary text
    """
    if not video_path or not os.path.exists(video_path):
        return None, None, None, "No video file provided.", None, None

    try:
        progress(0, desc="Initializing video processor...")
        
        config = VideoProcessingConfig(
            model_name=model_name,
            category=category,
            target_fps=target_fps,
            smoothing_method=smoothing_method,
            save_visualizations=True,
            output_dir="output/video_analysis"
        )
        
        processor = VideoProcessor(config)
        
        progress(0.1, desc="Processing video...")
        analysis = processor.process_video(video_path, show_progress=False)
        
        progress(0.8, desc="Generating visualizations...")
        
        # Get visualizations
        visualizer = processor.visualizer
        
        # Score timeline
        fig_timeline = visualizer.plot_score_timeline(analysis.frame_results)
        
        # Event timeline
        fig_events = visualizer.plot_anomaly_events_timeline(analysis.tracks, analysis.total_frames)
        
        # Dashboard
        fig_dashboard = visualizer.plot_summary_dashboard(analysis)
        
        # Summary text
        summary = analysis.format_summary()
        
        progress(1.0, desc="Complete!")
        
        return (
            fig_timeline,
            fig_events,
            fig_dashboard,
            summary,
            analysis.num_anomaly_events,
            analysis.anomaly_rate * 100
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        error_msg = f"Error processing video: {str(e)}"
        return None, None, None, error_msg, 0, 0.0


def create_ui(vlm_client):
    """
    Create and configure the Gradio UI.

    Args:
        vlm_client: Initialized VLM client

    Returns:
        Gradio Blocks interface
    """
    # Get available VLM backends
    available_backends = get_available_backends()
    
    with gr.Blocks(theme=gr.themes.Soft(), title="Industrial Anomaly Detection") as demo:
        gr.Markdown("# 🔍 Industrial Anomaly Detection")
        gr.Markdown("PatchCore + EfficientAD + Explainable AI + Video Support")
        
        # State
        image_state = gr.State()
        video_state = gr.State()
        
        with gr.Tabs():
            # Image Detection Tab
            with gr.TabItem("📸 Image Detection"):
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
                        
                        detect_btn = gr.Button("🚀 Run Detection", variant="primary")
                        explain_btn = gr.Button("🧠 Explain Anomaly", variant="secondary")
                    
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
            
            # Video Processing Tab
            with gr.TabItem("🎥 Video Processing"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Upload Video", height=300)
                        
                        video_model_dropdown = gr.Dropdown(
                            choices=["patchcore", "efficientad"],
                            value="patchcore",
                            label="Model"
                        )
                        
                        video_category_dropdown = gr.Dropdown(
                            choices=list(THRESHOLDS["patchcore"].keys()),
                            value="bottle",
                            label="Category"
                        )
                        
                        video_fps = gr.Slider(
                            minimum=1,
                            maximum=30,
                            value=10,
                            step=1,
                            label="Target FPS"
                        )
                        
                        video_smoothing = gr.Radio(
                            choices=["ema", "moving_avg", "median"],
                            value="ema",
                            label="Smoothing Method"
                        )
                        
                        process_video_btn = gr.Button("🎬 Process Video", variant="primary")
                    
                    with gr.Column(scale=2):
                        with gr.Row():
                            fig_timeline = gr.Plot(label="Score Timeline")
                            fig_events = gr.Plot(label="Anomaly Events")
                        
                        fig_dashboard = gr.Plot(label="Dashboard")
                        
                        with gr.Row():
                            video_summary = gr.Textbox(
                                label="Summary",
                                lines=10,
                                max_lines=20
                            )
                            anomaly_count = gr.Number(label="Anomaly Events")
                            anomaly_rate = gr.Number(label="Anomaly Rate (%)")
            
            # VLM Configuration Tab
            with gr.TabItem("⚙️ Configuration"):
                with gr.Row():
                    with gr.Column():
                        vlm_backend_dropdown = gr.Dropdown(
                            choices=available_backends,
                            value=available_backends[0] if available_backends else "mock",
                            label="VLM Backend"
                        )
                        
                        vlm_status = gr.Textbox(
                            label="VLM Status",
                            value=f"Current: {vlm_client.__class__.__name__}",
                            interactive=False
                        )
                        
                        gr.Markdown("### Environment Variables")
                        gr.Markdown("""
                        - `VLM_BACKEND`: Select VLM backend (gemini, qwen, mock)
                        - `GEMINI_API_KEY`: API key for Gemini (if using gemini)
                        - `QWEN_MODEL_PATH`: Path to local Qwen model (if using qwen)
                        """)
        
        # Button actions - Image Detection
        detect_btn.click(
            fn=lambda img, model, cat: detect(img, model, cat, vlm_client),
            inputs=[input_image, model_dropdown, category_dropdown],
            outputs=[
                out_original,
                out_heatmap,
                out_overlay,
                out_mask,
                score_box,
                threshold_box,
                status_box,
                image_state
            ],
        )
        
        explain_btn.click(
            fn=explain,
            inputs=[image_state],
            outputs=explanation_box
        )
        
        # Video processing
        process_video_btn.click(
            fn=lambda video, model, cat, fps, smoothing: process_video(
                video, model, cat, fps, smoothing
            ),
            inputs=[video_input, video_model_dropdown, video_category_dropdown, video_fps, video_smoothing],
            outputs=[
                fig_timeline,
                fig_events,
                fig_dashboard,
                video_summary,
                anomaly_count,
                anomaly_rate
            ]
        )
        
        # VLM backend change
        def change_vlm_backend(backend: str):
            """Change VLM backend."""
            try:
                new_client = init_vlm_client(backend)
                status_text = f"Switched to: {backend} ({new_client.__class__.__name__})"
                return new_client, status_text
            except Exception as e:
                return vlm_client, f"Error: {str(e)}"
        
        vlm_backend_dropdown.change(
            fn=change_vlm_backend,
            inputs=vlm_backend_dropdown,
            outputs=[video_state, vlm_status]
        )
    
    return demo


def main():
    """Main entry point for the application."""
    # Load environment variables
    load_dotenv()
    
    # Get settings from Pydantic configuration
    settings = get_settings()
    
    # Initialize VLM client using factory (respects settings.vlm_backend)
    try:
        vlm_client = init_vlm_client()
    except Exception as e:
        print(f"[ERROR] Failed to initialize VLM client: {e}")
        print("Falling back to mock backend for testing...")
        try:
            vlm_client = init_vlm_client("mock")
        except:
            vlm_client = None
            print("[WARNING] No VLM client available. Some features will be disabled.")
    
    # Create and launch UI
    demo = create_ui(vlm_client)
    
    # Configure Gradio settings from Pydantic settings
    demo.launch(
        share=settings.gradio_share,
        debug=settings.gradio_debug,
        server_name=settings.gradio_server_name,
        server_port=settings.gradio_server_port
    )


if __name__ == "__main__":
    main()
