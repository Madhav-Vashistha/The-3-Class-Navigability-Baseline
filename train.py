"""
train.py
Main training loop for the U-Net Semantic Segmentation project.
Includes logging, AMP, and validation tracking.
"""
import os
import random
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from config import Config
from dataset import get_dataloaders
from model import UNet

def set_seed(seed: int):
    """Ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def setup_logging():
    """Configure python standard logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(Config.LOG_FILE),
            logging.StreamHandler()
        ]
    )

def calculate_iou(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Calculates Mean IoU for a batch."""
    preds = torch.argmax(preds, dim=1)
    ious = []
    
    # Ignore background or obstacle if necessary, but here we calculate mean across all
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union == 0:
            ious.append(float('nan'))  # If there is no ground truth, do not include in mean
        else:
            ious.append(float(intersection) / float(max(union, 1)))
            
    valid_ious = [iou for iou in ious if not np.isnan(iou)]
    return np.mean(valid_ious) if valid_ious else 0.0

def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    epoch_loss = 0.0
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        if Config.USE_AMP and device == 'cuda':
            with autocast():
                preds = model(images)
                loss = criterion(preds, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(images)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()

        epoch_loss += loss.item()
        progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

    return epoch_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_iou = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            
            preds = model(images)
            loss = criterion(preds, masks)
            
            val_loss += loss.item()
            val_iou += calculate_iou(preds, masks, Config.NUM_CLASSES)
            
    return val_loss / len(dataloader), val_iou / len(dataloader)

def main():
    parser = argparse.ArgumentParser(description="Train U-Net for Semantic Segmentation")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE, help="Batch size")
    args = parser.parse_args()

    Config.setup()
    set_seed(Config.SEED)
    setup_logging()
    
    logging.info("Starting training pipeline...")
    logging.info(f"Device: {Config.DEVICE}, AMP: {Config.USE_AMP}")

    train_loader, val_loader = get_dataloaders()
    if train_loader is None or val_loader is None:
        logging.error("DataLoaders could not be created. Please ensure datasets are properly placed.")
        return

    model = UNet(n_channels=3, n_classes=Config.NUM_CLASSES).to(Config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler() if Config.USE_AMP and Config.DEVICE == 'cuda' else None

    best_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        logging.info(f"--- Epoch {epoch}/{args.epochs} ---")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, Config.DEVICE)
        val_loss, val_iou = validate(model, val_loader, criterion, Config.DEVICE)
        
        logging.info(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val mIoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
            logging.info(f"Saved new best model with mIoU: {best_iou:.4f}")

if __name__ == "__main__":
    main()
