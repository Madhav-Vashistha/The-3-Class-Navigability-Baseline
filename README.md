# 3-Class Navigability Baseline (U-Net Semantic Segmentation)

This repository contains a professional, modular, and production-ready PyTorch implementation of a standard U-Net for a 3-class Semantic Segmentation project. 

The three classes are:
1. **Landscape** 
2. **Sky** 
3. **Obstacles** (all other objects)

## 📁 Directory Structure
```
.
├── config.py       # Centralized hyperparameters and dataset mapping
├── dataset.py      # PyTorch Dataset, DataLoader, and augmentations
├── model.py        # U-Net architecture definition
├── train.py        # Training loop with AMP and checkpoing
├── test.py         # Inference script (latency tracking + confusion matrix)
└── README.md       # Project documentation
```

## 🛠️ Environment Setup

It is recommended to use a virtual environment or conda environment.
Dependencies required:
```bash
pip install torch torchvision numpy opencv-python albumentations tqdm matplotlib seaborn scikit-learn
```

## 🗄️ Data Preparation

Place your dataset inside the `data` directory following this structure:
```
data/
├── train/
│   ├── images/  (e.g., img_01.png)
│   └── masks/   (e.g., img_01.png)
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

**Note on Labels:** 
The `config.py` explicitly handles value mapping in `CLASS_MAPPING`. If your raw mask values differ (e.g. RGB masks instead of grayscale), you will need to slightly adapt the mask loading logic in `dataset.py`. Currently, it maps exact pixel values (like 7100, 10000) to standard class indices `[0, 1]`, while everything else defaults to `2` (Obstacles).

## 🚀 Execution Directives

### Training
To train the model, simply run the following command. The script utilizes PyTorch Automatic Mixed Precision (AMP) to significantly speed up training on modern GPUs.
```bash
python train.py --epochs 50 --batch_size 8
```
*The best model weights based on validation mIoU will be saved in `output/best_unet.pth`.*

### Testing & Inference
The testing script strictly measures the execution time per image using `time.perf_counter()` to verify latency constraints (<50ms per image constraint). It also computes the final mIoU and plots a confusion matrix.
```bash
python test.py
```
*Outputs, including the confusion matrix plot, will be saved to the `output/` directory.*

## ⚙️ Hardware & Optimization Trade-offs
- **AMP (Automatic Mixed Precision):** Used during training to boost speed and reduce VRAM usage. Controlled via `USE_AMP` in `config.py`.
- **Latency Tracking:** To accurately track the execution latency <50ms without Dataloader overhead, inference runs with `batch_size=1` and utilizes `torch.cuda.synchronize()` surrounding the `model(images)` call.
- **Further Optimization:** If the baseline U-Net still exceeds 50ms per image on edge devices, consider applying TorchScript, exporting to ONNX, or migrating to TensorRT.
