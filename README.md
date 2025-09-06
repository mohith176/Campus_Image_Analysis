# Multi-Task Image Analysis Models

This project implements three deep learning models for different geographical prediction tasks using ConvNeXt architectures:

## 1. Location (Latitude/Longitude) Prediction
### Model Architecture
- Backbone: Pre-trained ConvNeXt Base as feature extractor
- Custom MLP head (512->128->2 dimensions) with dropout for regression
- Multi-GPU support using DataParallel

### Key Features
- Normalized and original coordinate space losses for training stability
- Outlier handling through removing extreme values
- Custom datasets with efficient data loading

## 2. Direction Angle Prediction
### Model Architecture
- Backbone: Pre-trained ConvNeXt Tiny as feature extractor
- Custom head with dual cosine/sine angle prediction
- Optimized for multi-GPU training

### Technical Approach
- Angle regression as cosine/sine prediction for continuity
- Custom loss combining MSE on both components
- Mean Angular Error (MAE) metric with 360° wrapping

## 3. Region Classification
### Model Architecture
- Backbone: ConvNeXt Base (pre-trained on ImageNet)
- Custom classification head with dropout
- Fully trainable layers

### Key Features
- Weighted loss function for class imbalance
- Weighted random sampler for balanced training
- Early stopping based on validation metrics

## Common Preprocessing
- Images resized to 224x224
- ImageNet normalization
- Data augmentation: random flips, rotations, color jittering, affine transforms


# Data set link
https://www.kaggle.com/datasets/saitejamaryala321/campus-images
