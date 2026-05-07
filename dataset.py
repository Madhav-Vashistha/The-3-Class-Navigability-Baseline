"""
dataset.py
PyTorch Dataset and DataLoader implementation with robust image loading
and augmentations using albumentations.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config

class SegmentationDataset(Dataset):
    """
    Standard PyTorch Dataset for Semantic Segmentation.
    """
    def __init__(self, image_dir: str, mask_dir: str, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        # Ensure only valid files are loaded
        if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
            self.images = []
        else:
            self.images = [
                f for f in os.listdir(image_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
            ]
        
    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Assuming mask name matches image name (or has a standard change, like _mask.png)
        # Modify the extension logic if your masks use a different naming convention.
        mask_name = os.path.splitext(img_name)[0] + ".png" 
        mask_path = os.path.join(self.mask_dir, mask_name)

        # 1. Safe Image Loading
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED) # Load as unchanged to keep raw values
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {mask_path}")

        # 2. Class Mapping (Landscape -> 0, Sky -> 1, Obstacles -> 2)
        mapped_mask = np.full_like(mask, 2, dtype=np.int64) # Default to 2 (Obstacles)
        for original_val, new_val in Config.CLASS_MAPPING.items():
            mapped_mask[mask == original_val] = new_val
        
        # 3. Augmentations
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mapped_mask)
            image = augmented["image"]
            mapped_mask = augmented["mask"]
        else:
            # Basic fallback if no transform provided
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mapped_mask = torch.from_numpy(mapped_mask).long()

        return {
            "image": image,
            "mask": mapped_mask,
            "image_name": img_name
        }

def get_transforms(is_train: bool):
    """
    Returns albumentations transforms for training or validation/testing.
    """
    if is_train:
        return A.Compose([
            A.Resize(Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

def get_dataloaders():
    """
    Creates train and validation dataloaders.
    """
    train_dataset = SegmentationDataset(
        image_dir=Config.TRAIN_IMG_DIR,
        mask_dir=Config.TRAIN_MASK_DIR,
        transform=get_transforms(is_train=True)
    )
    
    val_dataset = SegmentationDataset(
        image_dir=Config.VAL_IMG_DIR,
        mask_dir=Config.VAL_MASK_DIR,
        transform=get_transforms(is_train=False)
    )

    # Prevent crash if datasets are empty
    if len(train_dataset) == 0:
        print("Warning: Train dataset is empty.")
        train_loader = None
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True if Config.DEVICE == "cuda" else False,
            drop_last=True if len(train_dataset) > Config.BATCH_SIZE else False
        )
    
    if len(val_dataset) == 0:
        print("Warning: Validation dataset is empty.")
        val_loader = None
    else:
        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True if Config.DEVICE == "cuda" else False,
            drop_last=False
        )
    
    return train_loader, val_loader
