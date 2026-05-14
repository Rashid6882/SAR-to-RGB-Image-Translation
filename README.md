# SAR-to-RGB Image Translation

This repository contains a Deep Learning project for translating Synthetic Aperture Radar (SAR) images into optical RGB images using a Dynamic Convolutional Neural Network built with PyTorch.

## Project Overview

Translating SAR images to RGB is a challenging task due to the structural differences and speckle noise inherent in SAR data. This project implements a custom **Dynamic Generator** based on a U-Net architecture. It utilizes dynamic convolutions to adaptively extract features from SAR images and map them to their corresponding RGB representations.

## Architecture

The core architecture consists of:
- **Initial Convolutional Block**: Extracts low-level features.
- **Dynamic Convolution Module**: Generates adaptive convolution kernels based on the input features, allowing the network to capture complex, spatially-varying patterns in SAR imagery.
- **U-Net Backbone**: A sequence of convolutional and transposed convolutional layers to encode spatial information and decode it into a 3-channel RGB output.

## Repository Structure

- `infer.py`: Script for running inference on new SAR images.
- `evaluation.py`: Script for evaluating the model on a validation dataset and computing metrics (PSNR, SSIM, LPIPS).
- `input/`: Directory to place input SAR images for inference.
- `TEST_RESULTS/`: Directory where generated RGB images will be saved.
- `model/`: Contains the pre-trained weights (`.pth` files).
- `Report.pdf`: Comprehensive project report detailing the methodology, experiments, and results.

## Evaluation Metrics

The evaluation script (`evaluation.py`) measures the performance of the generated images using:
- **PSNR (Peak Signal-to-Noise Ratio)**
- **SSIM (Structural Similarity Index)**
- **LPIPS (Learned Perceptual Image Patch Similarity)**

##  Usage

### 1. Requirements

Ensure you have the required dependencies installed:
```bash
pip install torch torchvision pillow matplotlib tqdm pytorch_msssim lpips
```

### 2. Inference

To translate SAR images to RGB, place your `.png`, `.jpg`, or `.tif` SAR images inside the `input/` folder and run:
```bash
python infer.py
```
The script will display the images side-by-side using Matplotlib and save the generated RGB outputs in the `TEST_RESULTS/` directory.

### 3. Evaluation

To evaluate the model on a validation dataset, run:
```bash
python evaluation.py
```
*Note: Make sure your dataset is correctly organized with `SAR` and `RGB` subdirectories within the validation path before running the evaluation.*
