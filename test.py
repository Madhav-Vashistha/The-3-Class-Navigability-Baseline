"""
test.py
Inference and evaluation script.
Measures execution time per image to ensure < 50ms latency.
Generates a confusion matrix and outputs mIoU.
"""
import os
import time
import argparse
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from config import Config
from model import UNet
from dataset import SegmentationDataset, get_transforms
from torch.utils.data import DataLoader

def setup_logging():
    """Configure python standard logging for inference."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s'
    )

def plot_confusion_matrix(cm, class_names, output_path):
    """Plots and saves the confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logging.info(f"Confusion matrix saved to {output_path}")

def run_inference():
    parser = argparse.ArgumentParser(description="Test U-Net for Semantic Segmentation")
    parser.add_argument("--weights", type=str, default=Config.MODEL_SAVE_PATH, help="Path to model weights")
    args = parser.parse_args()

    # Pre-setup Config to ensure output dir exists
    Config.setup()
    setup_logging()
    
    if not os.path.exists(args.weights):
        logging.error(f"Model weights not found at {args.weights}. Please train the model first.")
        return

    # Load Model
    model = UNet(n_channels=3, n_classes=Config.NUM_CLASSES).to(Config.DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=Config.DEVICE))
    model.eval()

    # Load Test Data
    test_dataset = SegmentationDataset(
        image_dir=Config.TEST_IMG_DIR,
        mask_dir=Config.TEST_MASK_DIR,
        transform=get_transforms(is_train=False)
    )

    if len(test_dataset) == 0:
        logging.error("Test dataset is empty. Ensure test images and masks are populated.")
        return

    test_loader = DataLoader(
        test_dataset, 
        batch_size=1, # Batch size 1 for accurate per-image latency measurement
        shuffle=False, 
        num_workers=1
    )

    all_preds = []
    all_targets = []
    latencies = []

    logging.info("Starting inference on test set...")
    
    # Warmup for CUDA
    if Config.DEVICE == "cuda":
        dummy_input = torch.randn(1, 3, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]).to(Config.DEVICE)
        for _ in range(5):
            _ = model(dummy_input)
        torch.cuda.synchronize()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch["image"].to(Config.DEVICE)
            masks = batch["mask"].cpu().numpy()
            
            # Synchronize before starting timer for accurate measurement on GPU
            if Config.DEVICE == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            
            preds = model(images)
            
            # Synchronize before stopping timer
            if Config.DEVICE == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            latencies.append((end_time - start_time) * 1000) # Convert to ms
            
            pred_classes = torch.argmax(preds, dim=1).cpu().numpy()
            
            all_preds.append(pred_classes.flatten())
            all_targets.append(masks.flatten())

    # --- Metrics Computation ---
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    
    avg_latency = np.mean(latencies)
    logging.info(f"Average Inference Time per Image: {avg_latency:.2f} ms")
    if avg_latency > 50:
        logging.warning("Constraint Violated: Inference speed is > 50ms per image. Consider exporting to ONNX or TensorRT.")
    else:
        logging.info("Constraint Satisfied: Inference speed is < 50ms per image.")

    cm = confusion_matrix(all_targets, all_preds, labels=list(range(Config.NUM_CLASSES)))
    
    # Calculate IoU per class
    ious = []
    for i in range(Config.NUM_CLASSES):
        intersection = cm[i, i]
        union = cm[i, :].sum() + cm[:, i].sum() - intersection
        iou = intersection / max(union, 1)
        ious.append(iou)
        logging.info(f"IoU for {Config.CLASSES[i]}: {iou:.4f}")
    
    mean_iou = np.mean(ious) * 100
    logging.info(f"Overall Mean IoU: {mean_iou:.2f}%")
    
    if mean_iou > 50:
        logging.info("Constraint Satisfied: Baseline IoU > 50 points.")
    else:
        logging.warning("Constraint Violated: Baseline IoU is <= 50 points.")

    cm_path = os.path.join(Config.OUTPUT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, Config.CLASSES, cm_path)

if __name__ == "__main__":
    run_inference()
