import os
import numpy as np
from deepfake_detector import DeepfakeDetector
import cv2

def test_thresholds_on_folder(folder_path, benford_thresholds, dct_thresholds):
    """
    Test different threshold combinations on a folder of known images.
    
    Args:
        folder_path: Path to folder containing test images
        benford_thresholds: List of Benford's Law thresholds to test
        dct_thresholds: List of DCT thresholds to test
    
    Returns:
        List of results for each threshold combination
    """
    # Create detector with default values
    detector = DeepfakeDetector()
    
    # Get list of all image files in the folder
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        for file in [f for f in os.listdir(folder_path) if f.lower().endswith(ext.replace('*', ''))]:
            image_files.append(os.path.join(folder_path, file))
    
    if not image_files:
        print(f"No image files found in {folder_path}")
        return []
    
    # Ground truth labels based on file names
    # Assuming files with 'fake', 'synthetic', or 'ai' in name are fake
    ground_truth = []
    valid_files = []
    
    for file in image_files:
        filename = os.path.basename(file).lower()
        if any(keyword in filename for keyword in ['fake', 'synthetic', 'ai', 'deepfake']):
            ground_truth.append(1)  # Fake
            valid_files.append(file)
        elif 'real' in filename:
            ground_truth.append(0)  # Real
            valid_files.append(file)
        else:
            # Skip files without clear labels
            print(f"Skipping {filename} - cannot determine ground truth")
    
    # Update image_files to only include files with clear labels
    image_files = valid_files
    
    print(f"Testing {len(image_files)} images")
    
    # Run detector on all images first to avoid reprocessing for each threshold
    print("Processing images...")
    cached_results = []
    
    for img_path in image_files:
        try:
            # Load and process image
            img = cv2.imread(img_path)
            if img is None:
                print(f"Could not load image: {img_path}")
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Ensure dimensions are even for DCT
            height, width = gray.shape
            if height % 2 == 1:
                gray = gray[:-1, :]  # Crop one row if height is odd
            if width % 2 == 1:
                gray = gray[:, :-1]  # Crop one column if width is odd
                
            # Apply DCT transform for Benford analysis
            dct_img = cv2.dct(np.float32(gray))
            dct_coeffs = dct_img.flatten()
            
            # Benford's Law Analysis
            abs_coeffs = np.abs(dct_coeffs)
            filtered_coeffs = abs_coeffs[abs_coeffs > 1e-10]
            
            leading_digits = np.floor(filtered_coeffs / 10 ** (np.floor(np.log10(filtered_coeffs)))).astype(int)
            
            # Count frequency of each leading digit (1-9)
            digit_counts = np.zeros(9)
            for d in range(1, 10):
                digit_counts[d-1] = np.sum(leading_digits == d)
            
            observed_freq = digit_counts / np.sum(digit_counts)
            
            # Calculate Euclidean distance
            benford_distance = np.linalg.norm(observed_freq - detector.benford_freq)
            
            # DCT Analysis
            norm_coeffs = dct_coeffs / (np.max(np.abs(dct_coeffs)) + 1e-10)
            hist, _ = np.histogram(norm_coeffs, bins=100, range=(-1, 1), density=True)
            dct_observed_dist = hist / np.sum(hist)
            
            hf_score = detector._compute_dct_spectrum_score(dct_observed_dist, detector.dct_expected_dist)
            block_score = detector._analyze_dct_blocks(gray)
            multi_scale_score = detector._multi_scale_dct_analysis(gray)
            
            # Use same weights as in the detector
            dct_score = 0.4 * hf_score + 0.3 * block_score + 0.3 * multi_scale_score
            
            cached_results.append({
                'file': os.path.basename(img_path),
                'benford_distance': benford_distance,
                'dct_score': dct_score
            })
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    # Test all threshold combinations
    results = []
    
    for benford_thresh in benford_thresholds:
        for dct_thresh in dct_thresholds:
            tp = 0  # True positive (correctly identified fake)
            fp = 0  # False positive (real image identified as fake)
            tn = 0  # True negative (correctly identified real)
            fn = 0  # False negative (fake image identified as real)
            
            for i, res in enumerate(cached_results):
                benford_result = res['benford_distance'] > benford_thresh
                dct_result = res['dct_score'] > dct_thresh
                
                # Combined result (OR logic)
                is_fake_prediction = benford_result or dct_result
                ground_truth_is_fake = ground_truth[i] == 1
                
                if is_fake_prediction and ground_truth_is_fake:
                    tp += 1
                elif is_fake_prediction and not ground_truth_is_fake:
                    fp += 1
                elif not is_fake_prediction and not ground_truth_is_fake:
                    tn += 1
                elif not is_fake_prediction and ground_truth_is_fake:
                    fn += 1
            
            # Calculate metrics
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            results.append({
                'benford_threshold': benford_thresh,
                'dct_threshold': dct_thresh,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn
            })
            
            print(f"Benford: {benford_thresh:.6f}, DCT: {dct_thresh:.6f} - Acc: {accuracy:.4f}, F1: {f1_score:.4f}")
    
    return results

def find_optimal_thresholds(results):
    """Find the optimal thresholds based on F1 score"""
    best_result = None
    best_f1 = -1
    
    for res in results:
        if res['f1_score'] > best_f1:
            best_f1 = res['f1_score']
            best_result = res
    
    return best_result

def main():
    # Define threshold ranges to test
    benford_thresholds = np.linspace(0.001, 0.05, 10)
    dct_thresholds = np.linspace(0.13, 0.17, 10)
    
    # Test on test_images folder
    results = test_thresholds_on_folder('test_images', benford_thresholds, dct_thresholds)
    
    if not results:
        print("No valid results generated.")
        return
    
    # Find optimal thresholds
    best_result = find_optimal_thresholds(results)
    
    if best_result:
        print("\nOptimal Thresholds:")
        print(f"Benford's Law Threshold: {best_result['benford_threshold']:.6f}")
        print(f"DCT Threshold: {best_result['dct_threshold']:.6f}")
        print(f"Accuracy: {best_result['accuracy']:.4f}")
        print(f"Precision: {best_result['precision']:.4f}")
        print(f"Recall: {best_result['recall']:.4f}")
        print(f"F1 Score: {best_result['f1_score']:.4f}")
        print(f"Confusion Matrix: TP={best_result['tp']}, FP={best_result['fp']}, TN={best_result['tn']}, FN={best_result['fn']}")
        
        # Write optimal thresholds to file
        with open('optimal_thresholds.txt', 'w') as f:
            f.write(f"# Optimal thresholds determined through analysis\n")
            f.write(f"benford_threshold = {best_result['benford_threshold']:.6f}\n")
            f.write(f"dct_threshold = {best_result['dct_threshold']:.6f}\n")
            f.write(f"\n# Metrics with these thresholds:\n")
            f.write(f"accuracy = {best_result['accuracy']:.6f}\n")
            f.write(f"precision = {best_result['precision']:.6f}\n")
            f.write(f"recall = {best_result['recall']:.6f}\n")
            f.write(f"f1_score = {best_result['f1_score']:.6f}\n")
        
        print(f"Optimal thresholds saved to 'optimal_thresholds.txt'")

if __name__ == "__main__":
    main() 