# K-Nearest Neighbors (KNN) for CIFAR-10 Image Classification

This project provides a comprehensive analysis of the K-Nearest Neighbors (KNN) algorithm for image classification using the CIFAR-10 dataset. The primary goal is to explore various model evaluation and hyperparameter tuning techniques, demonstrating their impact on performance.

The implementation covers three fundamental scenarios:
1.  **Basic Model Evaluation**: Using a simple train/test split.
2.  **Hyperparameter Tuning**: Using a train/validation/test split.
3.  **Robust Hyperparameter Tuning**: Using 5-fold cross-validation.

To manage the high dimensionality of image data, **Principal Component Analysis (PCA)** is applied for dimensionality reduction, which significantly improves computational efficiency while retaining most of the data's variance.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [1. Data Preprocessing](#1-data-preprocessing)
  - [2. Dimensionality Reduction (PCA)](#2-dimensionality-reduction-pca)
  - [3. Model Evaluation Scenarios](#3-model-evaluation-scenarios)
- [Results and Analysis](#results-and-analysis)
  - [Task 1: Simple Train/Test Split](#task-1-simple-traintest-split)
  - [Task 2: Train/Validation/Test Split](#task-2-trainvalidationtest-split)
  - [Task 3: 5-Fold Cross-Validation](#task-3-5-fold-cross-validation)
- [How to Run](#how-to-run)
- [Dependencies](#dependencies)

## Project Overview

The K-Nearest Neighbors (KNN) algorithm is a non-parametric, instance-based learning algorithm. It classifies a data point by identifying the majority class among its 'k' nearest neighbors in the feature space. While simple and intuitive, its performance is highly dependent on the choice of `k` (the number of neighbors) and the distance metric used.

This project investigates KNN's effectiveness on the CIFAR-10 image dataset and systematically evaluates methods for selecting an optimal `k`.

## Dataset

**CIFAR-10** is a widely used benchmark dataset in computer vision. It consists of 60,000 32x32 color images across 10 distinct classes. For this project, a subset of 50,000 images was used for model development and evaluation.

- **Classes**: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.
- **Image Dimensions**: 32x32 pixels with 3 color channels (RGB).
- **Data Structure**: Images are provided as individual `.png` files, with labels in a corresponding `trainLabels.csv` file.

## Methodology

### 1. Data Preprocessing

Before feeding the data into the model, two preprocessing steps were performed:

-   **Flattening**: Each `32x32x3` image was unrolled into a one-dimensional feature vector of length 3072.
-   **Normalization**: The pixel values were scaled to the range [0, 1] using `MinMaxScaler`. This ensures that all features contribute equally to the distance calculation.

### 2. Dimensionality Reduction (PCA)

KNN suffers from the "curse of dimensionality." To mitigate this, **Principal Component Analysis (PCA)** was applied to reduce the feature space from 3072 to **100 dimensions**, significantly speeding up computation.

### 3. Model Evaluation Scenarios

The core of this project is the comparison of three different evaluation strategies.

#### **Task 1: Simple Train/Test Split**
-   **Method**: The dataset was split into an 80% training set and a 20% test set. A fixed, arbitrary value of `k=7` was used.
-   **Purpose**: To establish a baseline performance without hyperparameter tuning.

#### **Task 2: Train/Validation/Test Split**
-   **Method**: The dataset was split into 70% for training, 15% for validation, and 15% for testing.
-   **Process**: Different `k` values were tested on the training/validation sets to find the best `k`, which was then evaluated on the final test set.
-   **Purpose**: To systematically select `k` while using an untouched test set for unbiased evaluation.

#### **Task 3: 5-Fold Cross-Validation**
-   **Method**: An 80% training pool was used for cross-validation, and the remaining 20% was held out as a final test set.
-   **Process**: For each `k`, the model was trained and validated 5 times on different subsets of the training pool. The `k` with the best average performance was chosen.
-   **Purpose**: To provide a robust estimate of model performance and select a stable `k` by reducing the bias of a single validation split.
