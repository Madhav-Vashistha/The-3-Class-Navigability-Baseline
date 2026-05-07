"""
config.py
Centralized configuration for the U-Net Semantic Segmentation project.
Contains hyperparameters, dataset mappings, hardware toggles, and file paths.
"""
import os
import torch

class Config:
    # -------------------------------------------------------------------------
    # System and Hardware
    # -------------------------------------------------------------------------
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True  # Automatic Mixed Precision for faster training
    NUM_WORKERS = 4 # Adjust based on CPU cores

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    EPOCHS = 50
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Image dimensions (H, W)
    IMAGE_SIZE = (256, 256) 
    
    # -------------------------------------------------------------------------
    # Dataset and Classes
    # -------------------------------------------------------------------------
    # Number of classes
    NUM_CLASSES = 3
    
    # Class names for logging and visualization
    CLASSES = ["Landscape", "Sky", "Obstacles"]
    
    # Mapping values to our 3 subset classes
    # Assuming original masks might have different values. 
    # Example below maps assumed pixel values (7100->0, 10000->1). 
    # Everything else will map to 2 (Obstacles).
    # If the masks are RGB, this logic will need to be adapted in dataset.py.
    CLASS_MAPPING = {
        7100: 0,   # Landscape
        10000: 1   # Sky
        # All other values -> 2 (Obstacles)
    }
    
    # -------------------------------------------------------------------------
    # File Paths
    # -------------------------------------------------------------------------
    # Base dataset directory
    DATA_DIR = "./data"
    
    # Subdirectories for train/val splits
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train", "images")
    TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "masks")
    VAL_IMG_DIR = os.path.join(DATA_DIR, "val", "images")
    VAL_MASK_DIR = os.path.join(DATA_DIR, "val", "masks")
    TEST_IMG_DIR = os.path.join(DATA_DIR, "test", "images")
    TEST_MASK_DIR = os.path.join(DATA_DIR, "test", "masks")

    # Output directory for saving models, logs, and plots
    OUTPUT_DIR = "./output"
    MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_unet.pth")
    LOG_FILE = os.path.join(OUTPUT_DIR, "training.log")
    
    @classmethod
    def setup(cls):
        """Creates necessary directories if they don't exist."""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        # Creating dummy data dirs so it won't crash when user tests it initially
        os.makedirs(cls.TRAIN_IMG_DIR, exist_ok=True)
        os.makedirs(cls.TRAIN_MASK_DIR, exist_ok=True)
        os.makedirs(cls.VAL_IMG_DIR, exist_ok=True)
        os.makedirs(cls.VAL_MASK_DIR, exist_ok=True)
        os.makedirs(cls.TEST_IMG_DIR, exist_ok=True)
        os.makedirs(cls.TEST_MASK_DIR, exist_ok=True)
