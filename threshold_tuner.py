#!/usr/bin/env python3
"""
Threshold Tuner for Deepfake Detector

This script tunes the thresholds for the deepfake detector using a labeled dataset.
It analyzes images from parquet files and determines optimal thresholds for both
Benford's Law and DCT coefficient analysis methods.
"""

import os
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from io import BytesIO
import base64
import cv2
import time
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from PIL import Image

from deepfake_detector import DeepfakeDetector

# Label mappings: 0: 'Artificial', 1: 'Deepfake', 2: 'Real'
# For classification: Both 0 (Artificial) and 1 (Deepfake) are considered "fake" for binary classification
LABEL_MAP = {0: 'Artificial', 1: 'Deepfake', 2: 'Real'}
BINARY_MAP = {0: 1, 1: 1, 2: 0}  # 1 = fake, 0 = real

def bytes_to_cv2_image(img_bytes):
    """Convert image bytes to OpenCV format"""
    try:
        # Convert bytes to PIL Image
        pil_img = Image.open(BytesIO(img_bytes))
        # Convert PIL to OpenCV
        if pil_img.mode == 'RGBA':
            pil_img = pil_img.convert('RGB')
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return cv_img
    except Exception as e:
        print(f"Error converting image: {e}")
        return None

def extract_images_batch(parquet_files, max_per_class=500):
    """
    Extract images and labels from parquet files
    Returns images dict, with keys 'images', 'labels', 'binary_labels'
    """
    print(f"Loading up to {max_per_class} images per class from {len(parquet_files)} parquet files")
    all_data = []
    
    # Class counters to ensure balanced dataset
    class_counts = {0: 0, 1: 0, 2: 0}
    target_reached = {0: False, 1: False, 2: False}
    
    for parquet_file in parquet_files:
        if all(target_reached.values()):
            break
            
        print(f"Processing {parquet_file}")
        df = pd.read_parquet(parquet_file)
        
        for _, row in df.iterrows():
            label = row['label']
            # Skip if we have enough images of this class
            if class_counts[label] >= max_per_class:
                target_reached[label] = True
                continue
                
            # Convert bytes to OpenCV image
            img_bytes = row['image']['bytes']
            cv_img = bytes_to_cv2_image(img_bytes)
            
            if cv_img is not None:
                # Convert to grayscale and ensure even dimensions
                gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape
                if h % 2 == 1:
                    gray = gray[:-1, :]
                if w % 2 == 1:
                    gray = gray[:, :-1]
                
                # Store the image and label
                all_data.append({
                    'image': gray,
                    'label': label,
                    'binary_label': BINARY_MAP[label]
                })
                
                class_counts[label] += 1
                
        print(f"Current class counts: {class_counts}")
    
    # Convert to arrays
    images = [item['image'] for item in all_data]
    labels = [item['label'] for item in all_data]
    binary_labels = [item['binary_label'] for item in all_data]
    
    return {
        'images': images,
        'labels': labels,
        'binary_labels': binary_labels
    }

def evaluate_thresholds(detector, images_data, benford_values, dct_values):
    """
    Evaluate detector performance for various threshold combinations
    Returns a dictionary of results
    """
    results = []
    
    images = images_data['images']
    binary_labels = images_data['binary_labels']
    
    # Cache detection results for each image
    print("Running detector on all images (may take a while)")
    cached_results = []
    
    for i, image in enumerate(images):
        if i % 100 == 0:
            print(f"Processing image {i}/{len(images)}")
        
        # Apply DCT transform
        dct = cv2.dct(np.float32(image))
        dct_coeffs = dct.flatten()
        
        # Benford's Law Analysis
        abs_coeffs = np.abs(dct_coeffs)
        filtered_coeffs = abs_coeffs[abs_coeffs > 1e-10]
        leading_digits = np.floor(filtered_coeffs / 10 ** (np.floor(np.log10(filtered_coeffs)))).astype(int)
        
        # Count frequency of each leading digit (1-9)
        digit_counts = np.zeros(9)
        for d in range(1, 10):
            digit_counts[d-1] = np.sum(leading_digits == d)
        
        # Convert to frequencies
        observed_freq = digit_counts / np.sum(digit_counts)
        
        # Calculate Euclidean distance
        benford_freq = detector.benford_freq
        benford_distance = np.linalg.norm(observed_freq - benford_freq)
        
        # DCT analysis
        norm_coeffs = dct_coeffs / (np.max(np.abs(dct_coeffs)) + 1e-10)
        hist, _ = np.histogram(norm_coeffs, bins=100, range=(-1, 1), density=True)
        dct_observed_dist = hist / np.sum(hist)
        
        # Compute scores for all three methods
        hf_score = detector._compute_dct_spectrum_score(dct_observed_dist, detector.dct_expected_dist)
        block_score = detector._analyze_dct_blocks(image)
        multi_scale_score = detector._multi_scale_dct_analysis(image)
        
        # Use the same weights as in the detector
        dct_score = 0.4 * hf_score + 0.3 * block_score + 0.3 * multi_scale_score
        
        cached_results.append({
            'benford_distance': benford_distance,
            'dct_score': dct_score
        })
    
    # Try different threshold combinations
    print("Evaluating threshold combinations:")
    for benford_thresh in benford_values:
        for dct_thresh in dct_values:
            predictions = []
            
            for res in cached_results:
                benford_fake = res['benford_distance'] > benford_thresh
                dct_fake = res['dct_score'] > dct_thresh
                # Combined result (OR logic)
                is_fake = benford_fake or dct_fake
                predictions.append(1 if is_fake else 0)  # 1 for fake, 0 for real
            
            # Calculate metrics
            accuracy = accuracy_score(binary_labels, predictions)
            precision = precision_score(binary_labels, predictions)
            recall = recall_score(binary_labels, predictions)
            f1 = f1_score(binary_labels, predictions)
            
            result = {
                'benford_threshold': benford_thresh,
                'dct_threshold': dct_thresh,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            
            results.append(result)
            print(f"Benford: {benford_thresh:.6f}, DCT: {dct_thresh:.6f} - Acc: {accuracy:.4f}, F1: {f1:.4f}")
    
    return results

def plot_results(results):
    """Plot the evaluation results for different threshold combinations"""
    # Extract data
    df = pd.DataFrame(results)
    
    # Find best combinations
    best_accuracy = df.loc[df['accuracy'].idxmax()]
    best_f1 = df.loc[df['f1_score'].idxmax()]
    
    print("\nBest Results:")
    print(f"Best Accuracy: {best_accuracy['accuracy']:.4f} with Benford threshold {best_accuracy['benford_threshold']:.6f} and DCT threshold {best_accuracy['dct_threshold']:.6f}")
    print(f"Best F1-Score: {best_f1['f1_score']:.4f} with Benford threshold {best_f1['benford_threshold']:.6f} and DCT threshold {best_f1['dct_threshold']:.6f}")
    
    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Reshape data for heatmaps
    benford_values = sorted(df['benford_threshold'].unique())
    dct_values = sorted(df['dct_threshold'].unique())
    
    accuracy_matrix = np.zeros((len(benford_values), len(dct_values)))
    f1_matrix = np.zeros((len(benford_values), len(dct_values)))
    
    for i, b_thresh in enumerate(benford_values):
        for j, d_thresh in enumerate(dct_values):
            mask = (df['benford_threshold'] == b_thresh) & (df['dct_threshold'] == d_thresh)
            if mask.any():
                row = df.loc[mask].iloc[0]
                accuracy_matrix[i, j] = row['accuracy']
                f1_matrix[i, j] = row['f1_score']
    
    # Plot accuracy heatmap
    im1 = axes[0].imshow(accuracy_matrix, cmap='viridis')
    axes[0].set_title('Accuracy by Threshold')
    axes[0].set_xlabel('DCT Threshold Index')
    axes[0].set_ylabel('Benford Threshold Index')
    fig.colorbar(im1, ax=axes[0])
    
    # Plot F1-score heatmap
    im2 = axes[1].imshow(f1_matrix, cmap='viridis')
    axes[1].set_title('F1 Score by Threshold')
    axes[1].set_xlabel('DCT Threshold Index')
    axes[1].set_ylabel('Benford Threshold Index')
    fig.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('threshold_tuning_results.png')
    plt.close()
    
    # Create detailed line plots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    
    # Group by DCT threshold and find best Benford threshold for each
    grouped_by_dct = df.groupby('dct_threshold').apply(lambda x: x.loc[x['f1_score'].idxmax()]).reset_index(drop=True)
    ax1.plot(grouped_by_dct['dct_threshold'], grouped_by_dct['f1_score'], 'o-', label='F1 Score')
    ax1.plot(grouped_by_dct['dct_threshold'], grouped_by_dct['accuracy'], 's-', label='Accuracy')
    ax1.set_xlabel('DCT Threshold')
    ax1.set_ylabel('Score')
    ax1.set_title('Best Scores by DCT Threshold (with optimal Benford threshold)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Group by Benford threshold and find best DCT threshold for each
    grouped_by_benford = df.groupby('benford_threshold').apply(lambda x: x.loc[x['f1_score'].idxmax()]).reset_index(drop=True)
    ax2.plot(grouped_by_benford['benford_threshold'], grouped_by_benford['f1_score'], 'o-', label='F1 Score')
    ax2.plot(grouped_by_benford['benford_threshold'], grouped_by_benford['accuracy'], 's-', label='Accuracy')
    ax2.set_xlabel('Benford Threshold')
    ax2.set_ylabel('Score')
    ax2.set_title('Best Scores by Benford Threshold (with optimal DCT threshold)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('threshold_tuning_detail.png')
    plt.close()
    
    return best_accuracy, best_f1

def main():
    # Check if dataset exists
    dataset_dir = "dataset"
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found.")
        sys.exit(1)
    
    # Get parquet files
    parquet_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) 
                     if f.endswith('.parquet')]
    
    if not parquet_files:
        print(f"Error: No parquet files found in '{dataset_dir}'.")
        sys.exit(1)
    
    # Extract images and labels
    images_data = extract_images_batch(parquet_files, max_per_class=200)
    
    print(f"Loaded {len(images_data['images'])} images")
    print(f"Class distribution: {np.bincount(images_data['labels'])}")
    print(f"Binary class distribution: {np.bincount(images_data['binary_labels'])}")
    
    # Initialize detector with default thresholds
    detector = DeepfakeDetector()
    
    # Define threshold values to evaluate
    benford_values = np.linspace(0.001, 0.05, 10)
    dct_values = np.linspace(0.13, 0.17, 10)
    
    # Evaluate thresholds
    results = evaluate_thresholds(detector, images_data, benford_values, dct_values)
    
    # Plot and analyze results
    best_accuracy, best_f1 = plot_results(results)
    
    # Print optimal thresholds
    print("\nRecommended Thresholds:")
    print(f"For balanced accuracy/precision/recall: Benford={best_f1['benford_threshold']:.6f}, DCT={best_f1['dct_threshold']:.6f}")
    
    # Write optimal thresholds to file
    with open('optimal_thresholds.txt', 'w') as f:
        f.write(f"# Optimal thresholds determined through analysis of labeled dataset\n")
        f.write(f"benford_threshold = {best_f1['benford_threshold']:.6f}\n")
        f.write(f"dct_threshold = {best_f1['dct_threshold']:.6f}\n")
        f.write(f"\n# Metrics with these thresholds:\n")
        f.write(f"accuracy = {best_f1['accuracy']:.6f}\n")
        f.write(f"precision = {best_f1['precision']:.6f}\n")
        f.write(f"recall = {best_f1['recall']:.6f}\n")
        f.write(f"f1_score = {best_f1['f1_score']:.6f}\n")
    
    print(f"Optimal thresholds saved to 'optimal_thresholds.txt'")

if __name__ == "__main__":
    main() 