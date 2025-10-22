import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
from tqdm import tqdm

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA

# --- [SETUP] Data Loading and Preprocessing ---

# Please ensure these paths are correct for your system.
TRAIN_IMG_DIR = '/Users/younghohuh/Downloads/cifar-10-2/train'
TRAIN_LABEL_FILE = '/Users/younghohuh/Downloads/cifar-10-2/trainLabels.csv'

# Number of samples to use. Set to None to use all 50,000.
# A smaller number (e.g., 5000 or 10000) is recommended for faster execution.
NUM_SAMPLES = None

def load_data(img_dir, label_file, num_samples=None):
    """Loads images and labels, flattening the images into vectors."""
    print("Loading label file...")
    labels_df = pd.read_csv(label_file)

    if num_samples:
        print(f"Sampling {num_samples} out of {len(labels_df)} available samples...")
        labels_df.sort_values(by='id', inplace=True)
        labels_df = labels_df.head(num_samples).reset_index(drop=True)

    images = []
    labels = []

    print("Loading and flattening image files...")
    for _, row in tqdm(labels_df.iterrows(), total=labels_df.shape[0], desc="Processing images"):
        file_id, label = row['id'], row['label']
        img_path = os.path.join(img_dir, f"{file_id}.png")
        try:
            image = imread(img_path)
            images.append(image.flatten())
            labels.append(label)
        except FileNotFoundError:
            print(f"Warning: Image file for ID {file_id} not found. Skipping.")
            pass
            
    return np.array(images), np.array(labels)

# Load, encode, and scale the data
X, y_str = load_data(TRAIN_IMG_DIR, TRAIN_LABEL_FILE, NUM_SAMPLES)
print(f"\nData loading complete. Image data shape: {X.shape}, Label data shape: {y_str.shape}")

le = LabelEncoder()
y = le.fit_transform(y_str)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
print("Data normalization complete.")

# Optional: Dimensionality Reduction with PCA to speed up KNN
print("\n--- [SETUP] Performing Dimensionality Reduction with PCA ---")
N_COMPONENTS = 100
pca = PCA(n_components=N_COMPONENTS, random_state=42)
X_final = pca.fit_transform(X_scaled)
print(f"Data transformed from {X_scaled.shape[1]} to {X_final.shape[1]} dimensions.")
print("-" * 70)


# ==============================================================================
# --- Task 1: KNN with a simple Train/Test Split (80/20) ---
# ==============================================================================
print("\n--- [Task 1] KNN with a Simple Train/Test Split ---")
X_train1, X_test1, y_train1, y_test1 = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y)

print(f"Data split into: Training Set ({len(X_train1)}), Test Set ({len(X_test1)})")
print("Training KNN model with a fixed k=7...")

# Initialize and train the model with a fixed k
knn_task1 = KNeighborsClassifier(n_neighbors=7, n_jobs=-1)
knn_task1.fit(X_train1, y_train1)

# Predict on the test set
y_pred1 = knn_task1.predict(X_test1)

print("\n--- Performance Report for Task 1 ---")
report1 = classification_report(y_test1, y_pred1, target_names=le.classes_)
print(report1)
print("-" * 70)


# ==============================================================================
# --- Task 2: KNN with Train/Validation/Test Split (70/15/15) ---
# ==============================================================================
print("\n--- [Task 2] KNN with Train/Validation/Test Split for Hyperparameter Tuning ---")
# Step 1: Split into a large training pool (85%) and a final test set (15%)
X_train_val, X_test2, y_train_val, y_test2 = train_test_split(
    X_final, y, test_size=0.15, random_state=42, stratify=y)

# Step 2: Split the training pool into a training set (70% of original) and a validation set (15% of original)
X_train2, X_val2, y_train2, y_val2 = train_test_split(
    X_train_val, y_train_val, test_size=(15/85), random_state=42, stratify=y_train_val)

print(f"Data split into: \n  - Training Set: {len(X_train2)} ({len(X_train2)/len(X_final):.0%})")
print(f"  - Validation Set: {len(X_val2)} ({len(X_val2)/len(X_final):.0%})")
print(f"  - Test Set: {len(X_test2)} ({len(X_test2)/len(X_final):.0%})")

# Find the best k using the validation set
k_values = range(1, 21, 2)
best_k2 = -1
best_score2 = 0

print("\nSearching for the optimal k using the validation set...")
for k in k_values:
    knn_val = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn_val.fit(X_train2, y_train2)
    score = knn_val.score(X_val2, y_val2)
    if score > best_score2:
        best_score2 = score
        best_k2 = k
    print(f"  - k={k}, Validation Accuracy: {score:.4f}")

print(f"\nOptimal k found: {best_k2}")

# Train the final model on the combined training+validation data with the best k
knn_task2 = KNeighborsClassifier(n_neighbors=best_k2, n_jobs=-1)
knn_task2.fit(X_train_val, y_train_val)
y_pred2 = knn_task2.predict(X_test2)

print("\n--- Performance Report for Task 2 ---")
print(f"Final evaluation on the test set using optimal k={best_k2}:")
report2 = classification_report(y_test2, y_pred2, target_names=le.classes_)
print(report2)
print("-" * 70)


# ==============================================================================
# --- Task 3: KNN with 5-Fold Cross-Validation ---
# ==============================================================================
print("\n--- [Task 3] KNN with 5-Fold Cross-Validation for Hyperparameter Tuning ---")
# Split data into a training set (80%) for cross-validation and a final test set (20%)
X_train3, X_test3, y_train3, y_test3 = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y)

print(f"Data split into: Training Set for CV ({len(X_train3)}), Test Set ({len(X_test3)})")
k_range = range(1, 31, 2)
k_scores_mean = []
k_scores_std = []

print("\nPerforming 5-fold cross-validation for each k value...")
for k in tqdm(k_range, desc="Cross-validating"):
    knn_cv = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    scores = cross_val_score(knn_cv, X_train3, y_train3, cv=5, scoring='accuracy')
    k_scores_mean.append(scores.mean())
    k_scores_std.append(scores.std())

# Find the best k from cross-validation results
best_k3 = k_range[np.argmax(k_scores_mean)]
print(f"\nOptimal k found via cross-validation: {best_k3}")

# Plot the performance vs. k
print("Generating performance plot...")
plt.figure(figsize=(12, 6))
plt.errorbar(k_range, k_scores_mean, yerr=k_scores_std, marker='o', capsize=5,
             linestyle='-', ecolor='lightgray', elinewidth=3)
plt.xlabel('Value of K for KNN')
plt.ylabel('Cross-Validated Accuracy')
plt.title('Accuracy vs. K Value with 5-Fold Cross-Validation')
plt.grid(True)
plt.xticks(k_range)
plt.savefig('k_performance_plot.png')
print("Performance plot saved as 'k_performance_plot.png'")
plt.show()

# Train the final model on the entire training data with the best k
knn_task3 = KNeighborsClassifier(n_neighbors=best_k3, n_jobs=-1)
knn_task3.fit(X_train3, y_train3)
y_pred3 = knn_task3.predict(X_test3)

print("\n--- Performance Report for Task 3 ---")
print(f"Final evaluation on the test set using optimal k={best_k3}:")
report3 = classification_report(y_test3, y_pred3, target_names=le.classes_)
print(report3)
print("-" * 70)

print("\nAll tasks are complete.")