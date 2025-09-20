import os
import pandas as pd
import numpy as np
import cv2
import io
from PIL import Image
from deepfake_detector import DeepfakeDetector
import argparse

# Map of labels
LABEL_MAP = {0: 'Artificial', 1: 'Deepfake', 2: 'Real'}
# Both artificial and deepfake are considered "fake" for binary classification
BINARY_MAP = {0: 1, 1: 1, 2: 0}  # 1 for fake, 0 for real

def bytes_to_cv2_image(img_bytes):
    """Convert image bytes to OpenCV format"""
    try:
        # Convert bytes to PIL Image
        pil_img = Image.open(io.BytesIO(img_bytes))
        # Convert PIL to OpenCV
        if pil_img.mode == 'RGBA':
            pil_img = pil_img.convert('RGB')
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return cv_img
    except Exception as e:
        print(f"Error converting image: {e}")
        return None

def process_dataset(dataset_folder, max_per_class=None, benford_threshold=0.065, dct_threshold=0.18):
    """
    Process the dataset of parquet files and evaluate the detector
    
    Args:
        dataset_folder: Path to folder containing parquet files
        max_per_class: Maximum number of images per class to process (for testing)
        benford_threshold: Threshold for Benford's Law detection
        dct_threshold: Threshold for DCT spectrum detection
    """
    # Get all parquet files
    parquet_files = sorted([os.path.join(dataset_folder, f) for f in os.listdir(dataset_folder) 
                            if f.endswith('.parquet')])
    
    # Initialize detector with thresholds
    detector = DeepfakeDetector(threshold=benford_threshold, dct_threshold=dct_threshold)
    
    # Tracking counters
    class_counts = {0: 0, 1: 0, 2: 0}
    results = []
    
    # Create temp directory for saving images
    tmp_dir = os.path.join(os.getcwd(), "tmp_images")
    os.makedirs(tmp_dir, exist_ok=True)
    
    # Loop through all files
    for parquet_file in parquet_files:
        print(f"Processing {parquet_file}")
        df = pd.read_parquet(parquet_file)
        
        # Check if we should stop processing
        if max_per_class and all(count >= max_per_class for count in class_counts.values()):
            break
        
        # Process each row
        for idx, row in df.iterrows():
            label = row['label']
            
            # Skip if we have enough images of this class
            if max_per_class and class_counts[label] >= max_per_class:
                continue
            
            # Convert bytes to OpenCV image
            try:
                img_bytes = row['image']['bytes']
                cv_img = bytes_to_cv2_image(img_bytes)
                
                if cv_img is None:
                    continue
                
                # Save the image temporarily to a file
                tmp_file = os.path.join(tmp_dir, f"temp_img_{idx}.jpg")
                cv2.imwrite(tmp_file, cv_img)
                
                # Run detection on the saved file
                is_deepfake, benford_distance, observed_freq, dct_score, _, _ = detector.detect_image(tmp_file)
                
                # Remove temporary file
                try:
                    os.remove(tmp_file)
                except:
                    pass
                
                # Determine individual method results
                is_benford_fake = benford_distance > benford_threshold
                is_dct_fake = dct_score > dct_threshold
                
                # Record result
                results.append({
                    'original_label': label,
                    'label_text': LABEL_MAP[label],
                    'binary_label': BINARY_MAP[label],  # 1 for fake, 0 for real
                    'is_deepfake': is_benford_fake or is_dct_fake,  # Combined result
                    'is_benford_fake': is_benford_fake,
                    'is_dct_fake': is_dct_fake,
                    'benford_distance': benford_distance,
                    'dct_score': dct_score,
                })
                
                # Update counter
                class_counts[label] += 1
                
                # Print progress
                if sum(class_counts.values()) % 10 == 0:
                    print(f"Processed {sum(class_counts.values())} images - Class counts: {class_counts}")
            
            except Exception as e:
                print(f"Error processing image: {e}")
    
    # Convert to DataFrame for analysis
    df_results = pd.DataFrame(results)
    
    # Save results
    df_results.to_csv('dataset_classification_results.csv', index=False)
    print(f"Results saved to dataset_classification_results.csv")
    
    # Calculate metrics
    calculate_metrics(df_results)
    
    # Test different thresholds
    print("\n===== THRESHOLD OPTIMIZATION =====")
    optimize_thresholds(df_results)

def optimize_thresholds(df_results):
    """Test different threshold combinations to find optimal values"""
    benford_thresholds = np.linspace(0.03, 0.09, 7)
    dct_thresholds = np.linspace(0.14, 0.22, 9)
    
    best_accuracy = 0
    best_benford = 0
    best_dct = 0
    best_metrics = None
    
    results = []
    
    for b_thresh in benford_thresholds:
        for d_thresh in dct_thresholds:
            # Calculate predictions with these thresholds
            df_results['pred_benford'] = df_results['benford_distance'] > b_thresh
            df_results['pred_dct'] = df_results['dct_score'] > d_thresh
            df_results['pred_combined'] = df_results['pred_benford'] | df_results['pred_dct']
            
            # Calculate metrics
            y_true = df_results['binary_label'].values
            y_pred = df_results['pred_combined'].astype(int).values
            
            # Calculate metrics
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            tn = ((y_pred == 0) & (y_true == 0)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            
            total = len(y_true)
            accuracy = (tp + tn) / total
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            # For real vs fake classification, we value correctly identifying fakes (recall)
            # while maintaining reasonable precision
            combined_score = 0.7 * f1_score + 0.3 * accuracy
            
            results.append({
                'benford_threshold': b_thresh,
                'dct_threshold': d_thresh,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'combined_score': combined_score
            })
            
            # Track best thresholds
            if combined_score > best_accuracy:
                best_accuracy = combined_score
                best_benford = b_thresh
                best_dct = d_thresh
                best_metrics = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score
                }
    
    # Print best thresholds
    print(f"Optimal Benford's Law Threshold: {best_benford:.6f}")
    print(f"Optimal DCT Threshold: {best_dct:.6f}")
    print(f"Using these thresholds would give:")
    print(f"Accuracy: {best_metrics['accuracy']:.4f}")
    print(f"Precision: {best_metrics['precision']:.4f}")
    print(f"Recall: {best_metrics['recall']:.4f}")
    print(f"F1 Score: {best_metrics['f1_score']:.4f}")
    
    # Save optimal thresholds
    with open('optimal_thresholds.txt', 'w') as f:
        f.write(f"benford_threshold={best_benford:.6f}\n")
        f.write(f"dct_threshold={best_dct:.6f}\n")
        f.write(f"accuracy={best_metrics['accuracy']:.4f}\n")
        f.write(f"precision={best_metrics['precision']:.4f}\n")
        f.write(f"recall={best_metrics['recall']:.4f}\n")
        f.write(f"f1_score={best_metrics['f1_score']:.4f}\n")
    
    print(f"Optimal thresholds saved to optimal_thresholds.txt")
    
    # Save all threshold results for further analysis
    pd.DataFrame(results).to_csv('threshold_optimization_results.csv', index=False)

def calculate_metrics(df_results):
    """Calculate and print metrics from the results DataFrame"""
    # Binary classification (fake vs real)
    y_true = df_results['binary_label'].values
    y_pred = df_results['is_deepfake'].astype(int).values
    
    # Calculate metrics
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    
    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Print results
    print("\n===== DETECTION RESULTS =====")
    print(f"Total images processed: {total}")
    print(f"True Positives (correctly identified fakes): {tp}")
    print(f"False Positives (real incorrectly flagged as fake): {fp}")
    print(f"True Negatives (correctly identified real): {tn}")
    print(f"False Negatives (fakes missed): {fn}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1_score:.4f}")
    
    # Method-specific metrics
    print("\n===== INDIVIDUAL METHOD PERFORMANCE =====")
    # Benford's Law
    benford_y_pred = df_results['is_benford_fake'].astype(int).values
    benford_tp = ((benford_y_pred == 1) & (y_true == 1)).sum()
    benford_fp = ((benford_y_pred == 1) & (y_true == 0)).sum()
    benford_tn = ((benford_y_pred == 0) & (y_true == 0)).sum()
    benford_fn = ((benford_y_pred == 0) & (y_true == 1)).sum()
    
    benford_accuracy = (benford_tp + benford_tn) / total
    benford_precision = benford_tp / (benford_tp + benford_fp) if (benford_tp + benford_fp) > 0 else 0
    benford_recall = benford_tp / (benford_tp + benford_fn) if (benford_tp + benford_fn) > 0 else 0
    benford_f1 = 2 * benford_precision * benford_recall / (benford_precision + benford_recall) if (benford_precision + benford_recall) > 0 else 0
    
    print("Benford's Law Analysis:")
    print(f"Accuracy: {benford_accuracy:.4f}")
    print(f"Precision: {benford_precision:.4f}")
    print(f"Recall: {benford_recall:.4f}")
    print(f"F1 Score: {benford_f1:.4f}")
    
    # DCT Analysis
    dct_y_pred = df_results['is_dct_fake'].astype(int).values
    dct_tp = ((dct_y_pred == 1) & (y_true == 1)).sum()
    dct_fp = ((dct_y_pred == 1) & (y_true == 0)).sum()
    dct_tn = ((dct_y_pred == 0) & (y_true == 0)).sum()
    dct_fn = ((dct_y_pred == 0) & (y_true == 1)).sum()
    
    dct_accuracy = (dct_tp + dct_tn) / total
    dct_precision = dct_tp / (dct_tp + dct_fp) if (dct_tp + dct_fp) > 0 else 0
    dct_recall = dct_tp / (dct_tp + dct_fn) if (dct_tp + dct_fn) > 0 else 0
    dct_f1 = 2 * dct_precision * dct_recall / (dct_precision + dct_recall) if (dct_precision + dct_recall) > 0 else 0
    
    print("\nDCT Coefficient Analysis:")
    print(f"Accuracy: {dct_accuracy:.4f}")
    print(f"Precision: {dct_precision:.4f}")
    print(f"Recall: {dct_recall:.4f}")
    print(f"F1 Score: {dct_f1:.4f}")
    
    # Per-class metrics
    print("\n===== PER-CLASS DETECTION RATE =====")
    class_metrics = {}
    
    for label in [0, 1, 2]:
        class_df = df_results[df_results['original_label'] == label]
        total_class = len(class_df)
        
        if total_class == 0:
            continue
            
        detected = class_df['is_deepfake'].sum()
        detected_benford = class_df['is_benford_fake'].sum()
        detected_dct = class_df['is_dct_fake'].sum()
        
        detection_rate = detected / total_class
        detection_rate_benford = detected_benford / total_class
        detection_rate_dct = detected_dct / total_class
        
        class_metrics[label] = {
            'total': total_class,
            'detected': detected,
            'detected_benford': detected_benford,
            'detected_dct': detected_dct,
            'detection_rate': detection_rate,
            'detection_rate_benford': detection_rate_benford,
            'detection_rate_dct': detection_rate_dct
        }
        
        print(f"Class: {LABEL_MAP[label]}")
        print(f"Total: {total_class}")
        print(f"Combined Detection Rate: {detection_rate:.4f} ({detected}/{total_class})")
        print(f"Benford Detection Rate: {detection_rate_benford:.4f} ({detected_benford}/{total_class})")
        print(f"DCT Detection Rate: {detection_rate_dct:.4f} ({detected_dct}/{total_class})")
        print()

def main():
    parser = argparse.ArgumentParser(description='Process parquet dataset with DeepfakeDetector')
    parser.add_argument('--dataset', default='dataset', help='Path to folder containing parquet files')
    parser.add_argument('--max-per-class', type=int, default=None, 
                        help='Maximum number of images per class to process')
    parser.add_argument('--benford-threshold', type=float, default=0.065,
                        help='Threshold for Benford\'s Law detection')
    parser.add_argument('--dct-threshold', type=float, default=0.18,
                        help='Threshold for DCT spectrum detection')
    
    args = parser.parse_args()
    
    process_dataset(args.dataset, args.max_per_class, args.benford_threshold, args.dct_threshold)

if __name__ == "__main__":
    main() 