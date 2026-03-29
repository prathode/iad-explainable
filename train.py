#!/usr/bin/env python
"""
Training script for anomaly detection models.

This script supports:
- Training EfficientAD from scratch
- Building PatchCore memory bank (inference on normal training data)
- Computing thresholds for both models

Usage:
    python train.py --model patchcore --category bottle --data path/to/MVTecAD
    python train.py --model efficientad --category bottle --data path/to/MVTecAD --epochs 100
"""

import os
import argparse
import json
from pathlib import Path

import torch
import cv2
import numpy as np
from tqdm import tqdm

from anomalib.models import Patchcore, EfficientAd
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.utils.post_process import anomaly_map_to_color_map

from config import MVTEC_CATEGORIES, IMAGE_SIZE, HF_REPO_ID, MODEL_TO_DIR
from huggingface_hub import HfApi, upload_folder


def get_device():
    """Get the appropriate device for training."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_dataset(data_path, category, model_name):
    """
    Load MVTec AD dataset for a specific category.

    Args:
        data_path: Path to MVTec AD dataset
        category: Category name (e.g., 'bottle')
        model_name: Model name for dataset configuration

    Returns:
        DataModule object
    """
    # Note: anomalib expects specific dataset structure
    # MVTecAD format: root/category/train/good, root/category/test/good, root/category/test/defect_types
    dataset = MVTecAD(
        root=data_path,
        category=category,
        image_size=IMAGE_SIZE,
        train_batch_size=16 if model_name == "efficientad" else 4,
        eval_batch_size=16,
        num_workers=4,
    )
    dataset.setup()
    return dataset


def train_efficientad(data_path, category, epochs=100, lr=1e-4, save_dir="models/EfficientAd"):
    """
    Train EfficientAD model on a specific category.

    Args:
        data_path: Path to MVTec AD dataset
        category: Category to train on
        epochs: Number of training epochs
        lr: Learning rate
        save_dir: Directory to save checkpoints

    Returns:
        Path to saved checkpoint
    """
    print(f"\n{'='*60}")
    print(f"Training EfficientAD on {category}")
    print(f"{'='*60}\n")

    device = get_device()
    print(f"Using device: {device}")

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(data_path, category, "efficientad")

    # Initialize model
    print("Initializing model...")
    model = EfficientAd(
        lr=lr,
        epochs=epochs,
        image_size=IMAGE_SIZE,
    )

    # Setup engine
    engine = Engine(
        max_epochs=epochs,
        devices=1,
        accelerator="gpu" if device == "cuda" else "cpu",
        logger="tensorboard",
        default_root_dir=save_dir,
    )

    # Train
    print(f"\nStarting training for {epochs} epochs...")
    engine.fit(model=model, train_dataloaders=dataset.train_dataloader())

    # Save checkpoint
    checkpoint_dir = Path(save_dir) / category / "latest" / "weights" / "lightning"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "model.ckpt"

    # The engine automatically saves checkpoints to default_root_dir
    # We'll copy the best checkpoint to our desired location
    best_checkpoint = Path(engine.trainer.checkpoint_callback.best_model_path)
    if best_checkpoint.exists():
        import shutil
        shutil.copy(best_checkpoint, checkpoint_path)
        print(f"\n✓ Checkpoint saved to: {checkpoint_path}")
    else:
        print(f"\n✗ No checkpoint found at {best_checkpoint}")

    return str(checkpoint_path)


def build_patchcore_memory(data_path, category, save_dir="models/Patchcore"):
    """
    Build PatchCore memory bank from normal training images.

    Args:
        data_path: Path to MVTec AD dataset
        category: Category to build memory for
        save_dir: Directory to save the model

    Returns:
        Path to saved checkpoint
    """
    print(f"\n{'='*60}")
    print(f"Building PatchCore memory for {category}")
    print(f"{'='*60}\n")

    device = get_device()
    print(f"Using device: {device}")

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(data_path, category, "patchcore")

    # Initialize model
    print("Initializing model...")
    model = Patchcore(
        image_size=IMAGE_SIZE,
    )

    # Setup engine
    engine = Engine(
        devices=1,
        accelerator="gpu" if device == "cuda" else "cpu",
        logger="tensorboard",
        default_root_dir=save_dir,
    )

    # Build memory bank (this is essentially "training" for PatchCore)
    print("\nBuilding memory bank from normal training images...")
    engine.fit(model=model, train_dataloaders=dataset.train_dataloader())

    # Save checkpoint
    checkpoint_dir = Path(save_dir) / category / "latest" / "weights" / "lightning"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "model.ckpt"

    # Copy the checkpoint
    # For PatchCore, the engine saves during validation
    # We'll look for the latest checkpoint
    checkpoints = list(Path(engine.trainer.default_root_dir).rglob("*.ckpt"))
    if checkpoints:
        latest = max(checkpoints, key=lambda x: x.stat().st_mtime)
        import shutil
        shutil.copy(latest, checkpoint_path)
        print(f"\n✓ Model saved to: {checkpoint_path}")
    else:
        print(f"\n✗ No checkpoint found")

    return str(checkpoint_path)


def compute_thresholds(model_name, data_path, categories=None, save_path="thresholds.json"):
    """
    Compute anomaly thresholds for all categories using normal training images.

    Args:
        model_name: Model name ('patchcore' or 'efficientad')
        data_path: Path to MVTec AD dataset
        categories: List of categories to process (None for all)
        save_path: Path to save thresholds JSON

    Returns:
        Dictionary of thresholds
    """
    from models.model_loader import load_model, clear_model_cache
    from core.inference import run_inference

    if categories is None:
        categories = MVTEC_CATEGORIES

    print(f"\n{'='*60}")
    print(f"Computing thresholds for {model_name}")
    print(f"{'='*60}\n")

    thresholds = {}
    device = get_device()

    for category in tqdm(categories, desc=f"{model_name} categories"):
        print(f"\nProcessing category: {category}")

        # Load model
        model = load_model(model_name, category)

        # Get normal training images
        normal_dir = os.path.join(data_path, category, "train", "good")
        if not os.path.exists(normal_dir):
            print(f"  ⚠ Warning: {normal_dir} not found, skipping...")
            continue

        image_files = [f for f in os.listdir(normal_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        if len(image_files) == 0:
            print(f"  ⚠ Warning: No images found in {normal_dir}")
            continue

        print(f"  Found {len(image_files)} normal images")

        scores = []

        for img_name in tqdm(image_files, desc=f"{category}", leave=False, ncols=80):
            img_path = os.path.join(normal_dir, img_name)

            # Load and preprocess image
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Run inference
            _, _, score = run_inference(model, image, model_name, category)
            scores.append(score)

        if len(scores) == 0:
            print(f"  ⚠ Warning: No valid scores for {category}")
            continue

        # Compute threshold at 95th percentile
        threshold = float(np.percentile(scores, 95))
        thresholds[category] = threshold
        print(f"  ✓ Threshold: {threshold:.6f}")

        # Clear cache to free memory
        clear_model_cache()

    # Save thresholds
    if save_path and thresholds:
        with open(save_path, "w") as f:
            json.dump({model_name: thresholds}, f, indent=4)
        print(f"\n✓ Thresholds saved to {save_path}")

    return thresholds


def upload_to_huggingface(model_path, repo_id=None, category=None, model_name=None):
    """
    Upload trained model to Hugging Face Hub.

    Args:
        model_path: Path to the saved checkpoint
        repo_id: Hugging Face repository ID
        category: Category name
        model_name: Model name
    """
    if repo_id is None:
        repo_id = HF_REPO_ID

    print(f"\nUploading {model_name}/{category} to {repo_id}...")

    api = HfApi()

    # The model_path should be in structure: models/Patchcore/MVTecAD/bottle/latest/weights/lightning/model.ckpt
    # We need to upload to the appropriate path in the repo

    # For simplicity, we'll just upload the file
    try:
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo=f"{MODEL_TO_DIR[model_name]}/MVTecAD/{category}/latest/weights/lightning/model.ckpt",
            repo_id=repo_id,
            repo_type="dataset",
        )
        print(f"✓ Uploaded successfully to {repo_id}")
    except Exception as e:
        print(f"✗ Upload failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Train anomaly detection models")
    parser.add_argument("--model", type=str, required=True, choices=["patchcore", "efficientad"],
                        help="Model to train")
    parser.add_argument("--category", type=str, required=True, choices=MVTEC_CATEGORIES,
                        help="Category to train on")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to MVTec AD dataset")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of epochs (EfficientAD only)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (EfficientAD only)")
    parser.add_argument("--output", type=str, default="models",
                        help="Output directory for models")
    parser.add_argument("--compute-thresholds", action="store_true",
                        help="Compute thresholds after training")
    parser.add_argument("--upload", action="store_true",
                        help="Upload model to Hugging Face")
    parser.add_argument("--hf-repo", type=str, default=HF_REPO_ID,
                        help="Hugging Face repository ID")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # Train or build model
    if args.model == "efficientad":
        checkpoint_path = train_efficientad(
            data_path=args.data,
            category=args.category,
            epochs=args.epochs,
            lr=args.lr,
            save_dir=str(output_dir / "EfficientAd")
        )
    elif args.model == "patchcore":
        checkpoint_path = build_patchcore_memory(
            data_path=args.data,
            category=args.category,
            save_dir=str(output_dir / "Patchcore")
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Compute threshold if requested
    if args.compute_thresholds:
        print("\nComputing threshold...")
        compute_thresholds(
            model_name=args.model,
            data_path=args.data,
            categories=[args.category],
            save_path=output_dir / f"thresholds_{args.model}_{args.category}.json"
        )

    # Upload to Hugging Face if requested
    if args.upload and checkpoint_path:
        upload_to_huggingface(
            model_path=checkpoint_path,
            repo_id=args.hf_repo,
            category=args.category,
            model_name=args.model
        )

    print(f"\n{'='*60}")
    print(f"Training completed for {args.model}/{args.category}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
