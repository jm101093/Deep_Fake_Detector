import os
import cv2
import numpy as np
import warnings
import imghdr
import tempfile
from scipy.fftpack import dct
from scipy import stats

# Try to import for audio/video processing, but make them optional
try:
    import librosa
    import librosa.feature
    LIBROSA_AVAILABLE = True
except ImportError:
    warnings.warn("Could not import librosa. Audio analysis will be disabled.")
    LIBROSA_AVAILABLE = False

try:
    import moviepy.editor as mp
    MOVIEPY_AVAILABLE = True
except ImportError:
    warnings.warn("Could not import moviepy.editor. Video audio analysis will be disabled.")
    MOVIEPY_AVAILABLE = False

class DeepfakeDetector:
    """
    Deepfake detector implementation using Benford's Law and DCT coefficient analysis.
    Analyzes images, audio, and video files using multiple metrics.
    """
    
    def __init__(self, threshold=0.048, dct_threshold=0.16, png_threshold=0.155, ai_threshold=0.25):
        """
        Initialize the detector with threshold values.
        
        Args:
            threshold (float): Threshold for Benford's Law deviation detection.
                               Default: 0.048 (based on testing with labeled data)
            dct_threshold (float): Threshold for DCT coefficient spectrum analysis.
                                   Default: 0.16 (calibrated based on testing with labeled data)
            png_threshold (float): Threshold for PNG-specific DCT analysis.
                                   Default: 0.155 (calibrated for PNG AI-generated images)
            ai_threshold (float): Threshold for AI-specific detection methods.
                                 Default: 0.25 (calibrated to reduce false positives)
        """
        self.threshold = threshold
        self.dct_threshold = dct_threshold
        self.png_threshold = png_threshold
        self.ai_threshold = ai_threshold
        # Benford's expected frequencies for digits 1-9
        self.benford_freq = np.array([
            0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.046
        ])
        
        # Expected DCT coefficient distribution for natural images (empirical model)
        # This is a simplified Laplacian-like model
        self._setup_dct_model()
    
    def _setup_dct_model(self):
        """Initialize the expected DCT coefficient distribution model"""
        # Natural images typically have DCT coefficients that follow a Laplacian distribution
        # Scale parameter (controls width of distribution)
        self.dct_scale = 0.2
        
        # We'll generate a reference distribution for comparison
        x = np.linspace(-1, 1, 100)
        # Create Laplacian distribution with location=0, scale=0.2
        self.dct_expected_dist = stats.laplace.pdf(x, loc=0, scale=self.dct_scale)
        # Normalize to sum to 1
        self.dct_expected_dist = self.dct_expected_dist / np.sum(self.dct_expected_dist)
        
        # Setup zigzag pattern for JPEG-like scanning of DCT blocks
        self.zigzag_pattern = self._create_zigzag_pattern(8)
    
    def _create_zigzag_pattern(self, n):
        """Create zigzag pattern for scanning DCT coefficients in n×n blocks"""
        # Initialize the output array
        zigzag = np.zeros((n, n), dtype=int)
        
        # Initialize variables
        i, j = 0, 0
        count = 0
        
        # Fill the array with zigzag traversal indices
        for _ in range(n * n):
            zigzag[i, j] = count
            count += 1
            
            # Move in zigzag pattern
            if (i + j) % 2 == 0:  # Moving up
                if j == n - 1:
                    i += 1
                elif i == 0:
                    j += 1
                else:
                    i -= 1
                    j += 1
            else:  # Moving down
                if i == n - 1:
                    j += 1
                elif j == 0:
                    i += 1
                else:
                    i += 1
                    j -= 1
                    
            # Check if we're done
            if i >= n or j >= n:
                break
                
        return zigzag
    
    def _compute_dct_spectrum_score(self, observed_dist, expected_dist):
        """Compute a score based on the full DCT coefficient distribution"""
        # Normalize the observed distribution to sum to 1
        observed_dist = observed_dist / np.sum(observed_dist)
        
        # METHOD 1: High-frequency component weighting
        # ---------------------------------------------
        # Create weights that emphasize high frequencies more aggressively
        # Adjusted to give more weight to the highest frequencies
        weights = np.linspace(0.05, 3.0, len(observed_dist))  # Increased max weight
        weighted_observed = observed_dist * weights
        weighted_expected = expected_dist * weights
        
        # Normalize weighted distributions
        weighted_observed = weighted_observed / np.sum(weighted_observed)
        weighted_expected = weighted_expected / np.sum(weighted_expected)
        
        # Calculate Earth Mover's Distance with weighted distributions
        weighted_emd = stats.wasserstein_distance(
            np.linspace(0, 1, len(weighted_observed)), 
            np.linspace(0, 1, len(weighted_expected)),
            weighted_observed, 
            weighted_expected
        )
        
        # Calculate correlation between weighted distributions
        weighted_correlation = np.corrcoef(weighted_observed, weighted_expected)[0, 1]
        if np.isnan(weighted_correlation):
            weighted_correlation = 0
        
        # Calculate KL divergence with weighted distributions
        epsilon = 1e-10
        weighted_kl_div = stats.entropy(weighted_observed + epsilon, weighted_expected + epsilon)
        
        # Calculate high-frequency weighted score
        # Adjusted to make high frequency analysis more sensitive
        hf_score = (0.6 * weighted_emd) + (0.2 * (1 - weighted_correlation)) + (0.2 * min(weighted_kl_div / 5, 1))
        
        # Standard score (original implementation)
        # Calculate Earth Mover's Distance (Wasserstein distance)
        emd = stats.wasserstein_distance(
            np.linspace(0, 1, len(observed_dist)), 
            np.linspace(0, 1, len(expected_dist)),
            observed_dist, 
            expected_dist
        )
        
        # Calculate correlation
        correlation = np.corrcoef(observed_dist, expected_dist)[0, 1]
        if np.isnan(correlation):
            correlation = 0
        
        # Calculate KL divergence
        kl_div = stats.entropy(observed_dist + epsilon, expected_dist + epsilon)
        
        # Original score
        standard_score = (0.5 * emd) + (0.3 * (1 - correlation)) + (0.2 * min(kl_div / 5, 1))
        
        # Return high-frequency weighted score (which should be more sensitive to deepfake artifacts)
        # Apply some normalization to bring the score range more in line with expected thresholds
        return 0.7 * hf_score
    
    def _analyze_dct_blocks(self, image):
        """
        METHOD 2: Block-based DCT analysis
        Analyze 8x8 DCT blocks for anomalies in coefficient distribution
        """
        height, width = image.shape
        
        # Ensure dimensions are multiples of 8
        height_pad = height - (height % 8)
        width_pad = width - (width % 8)
        
        if height_pad == 0 or width_pad == 0:
            return 0.0  # Image too small for block analysis
        
        # Crop to valid dimensions
        image = image[:height_pad, :width_pad]
        
        # Variables to track anomalous blocks
        anomaly_scores = []
        num_blocks = 0
        
        # Process each 8x8 block
        for i in range(0, height_pad, 8):
            for j in range(0, width_pad, 8):
                block = image[i:i+8, j:j+8]
                
                # Apply DCT
                dct_block = cv2.dct(np.float32(block))
                
                # Reshape using zigzag pattern to prioritize frequencies
                # This follows JPEG-like coefficient ordering
                zigzag_indices = np.argsort(self.zigzag_pattern.flatten())
                dct_coeffs = dct_block.flatten()[zigzag_indices]
                
                # Skip DC coefficient (first one)
                ac_coeffs = dct_coeffs[1:]
                
                # Normalize coefficients
                if np.max(np.abs(ac_coeffs)) > 0:
                    norm_coeffs = ac_coeffs / np.max(np.abs(ac_coeffs))
                    
                    # Create histogram
                    hist, _ = np.histogram(norm_coeffs, bins=20, range=(-1, 1), density=True)
                    
                    # Compare to expected distribution (simplified Laplacian)
                    x = np.linspace(-1, 1, 20)
                    expected = stats.laplace.pdf(x, loc=0, scale=0.2)
                    expected = expected / np.sum(expected)
                    
                    # Calculate KL divergence as anomaly score
                    epsilon = 1e-10
                    block_anomaly = stats.entropy(hist + epsilon, expected + epsilon)
                    anomaly_scores.append(min(block_anomaly, 10.0))  # Cap extreme values
                    
                num_blocks += 1
        
        if not anomaly_scores:
            return 0.0
        
        # Calculate statistics of block anomalies
        anomaly_mean = np.mean(anomaly_scores)
        anomaly_std = np.std(anomaly_scores)
        anomaly_max = np.max(anomaly_scores)
        
        # Count blocks with high anomaly (> mean + 1.5*std) - lowered from 2*std to be more sensitive
        threshold = anomaly_mean + 1.5 * anomaly_std
        anomalous_blocks = sum(1 for score in anomaly_scores if score > threshold)
        anomalous_ratio = anomalous_blocks / max(num_blocks, 1)
        
        # Combined block-based score (0-1 range)
        # Adjusted to make block-based analysis more sensitive
        block_score = 0.3 * min(anomaly_mean / 4, 1.0) + 0.3 * min(anomaly_max / 8, 1.0) + 0.4 * anomalous_ratio
        
        return block_score
    
    def _multi_scale_dct_analysis(self, image):
        """
        METHOD 3: Multi-scale DCT analysis
        Analyze DCT coefficients at multiple scales to capture different artifact types
        """
        # Original image is first scale
        scales = []
        scale_scores = []
        
        # Create image pyramid (4 scales)
        current_img = image.copy()
        for scale in range(4):
            if current_img.shape[0] < 16 or current_img.shape[1] < 16:
                break
                
            # Ensure even dimensions
            h, w = current_img.shape
            if h % 2 == 1:
                current_img = current_img[:-1, :]
            if w % 2 == 1:
                current_img = current_img[:, :-1]
                
            scales.append(current_img)
            
            # Downsample for next scale
            if scale < 3:  # Don't downsample after last scale
                current_img = cv2.pyrDown(current_img)
        
        # Process each scale
        for idx, scale_img in enumerate(scales):
            # Apply DCT to the entire image at this scale
            try:
                dct_coeffs = cv2.dct(np.float32(scale_img)).flatten()
                
                # Normalize coefficients
                if np.max(np.abs(dct_coeffs)) > 0:
                    norm_coeffs = dct_coeffs / np.max(np.abs(dct_coeffs))
                    
                    # Create histogram
                    hist, _ = np.histogram(norm_coeffs, bins=100, range=(-1, 1), density=True)
                    hist = hist / np.sum(hist)
                    
                    # Compare to Laplacian model
                    x = np.linspace(-1, 1, 100)
                    expected = stats.laplace.pdf(x, loc=0, scale=0.2)
                    expected = expected / np.sum(expected)
                    
                    # Calculate anomaly score for this scale
                    emd = stats.wasserstein_distance(np.linspace(-1, 1, 100), np.linspace(-1, 1, 100), hist, expected)
                    scale_scores.append(min(emd, 1.0))
            except Exception as e:
                print(f"Error in multi-scale analysis at scale {idx}: {e}")
                scale_scores.append(0.0)
        
        if not scale_scores:
            return 0.0
        
        # Weight scores - higher weights for scales showing larger deviations
        sorted_scores = sorted(scale_scores, reverse=True)
        multi_scale_score = 0.5 * sorted_scores[0]  # Highest score
        
        # Add contributions from other scales with decreasing weights
        for i in range(1, len(sorted_scores)):
            multi_scale_score += (0.5 / (2**i)) * sorted_scores[i]
        
        return multi_scale_score
    
    def _extract_frame(self, video_path):
        """Extract a representative frame from a video file"""
        try:
            cap = cv2.VideoCapture(video_path)
            
            # Get video properties
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if frame_count <= 0:
                raise ValueError("Video has no frames or could not be read")
            
            # Extract a frame from the middle of the video
            middle_frame = frame_count // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
            
            ret, frame = cap.read()
            if not ret:
                raise ValueError("Could not read frame from video")
            
            cap.release()
            return frame
            
        except Exception as e:
            cap.release()
            raise ValueError(f"Error extracting frame from video: {str(e)}")
    
    def _detect_color_biases_ai(self, image):
        """
        Detect AI-specific color biases and patterns in the RGB channels.
        AI generators often have specific biases in their color distributions.
        """
        # Ensure image is in BGR format (OpenCV default)
        if len(image.shape) == 2:  # If grayscale
            return 0.0
        
        # Split into channels
        b, g, r = cv2.split(image)
        
        # Calculate channel statistics
        r_mean, r_std = np.mean(r), np.std(r)
        g_mean, g_std = np.mean(g), np.std(g)
        b_mean, b_std = np.mean(b), np.std(b)
        
        # Channel ratios (AI images often have specific channel biases)
        rg_ratio = r_mean / max(g_mean, 1.0)
        rb_ratio = r_mean / max(b_mean, 1.0)
        gb_ratio = g_mean / max(b_mean, 1.0)
        
        # Calculate standard deviation ratios
        std_ratio_rg = r_std / max(g_std, 1.0)
        std_ratio_rb = r_std / max(b_std, 1.0)
        std_ratio_gb = g_std / max(b_std, 1.0)
        
        # AI generated images often have more uniform channel statistics
        # Calculate deviation from expected natural image statistics
        natural_rg_ratio_range = (0.9, 1.1)  # Expected range for natural images
        natural_rb_ratio_range = (0.85, 1.15)
        natural_gb_ratio_range = (0.95, 1.05)
        
        # Calculate how far ratios are from natural ranges
        rg_deviation = max(0, natural_rg_ratio_range[0] - rg_ratio, rg_ratio - natural_rg_ratio_range[1])
        rb_deviation = max(0, natural_rb_ratio_range[0] - rb_ratio, rb_ratio - natural_rb_ratio_range[1])
        gb_deviation = max(0, natural_gb_ratio_range[0] - gb_ratio, gb_ratio - natural_gb_ratio_range[1])
        
        # Combine into a score (0-1 range)
        color_bias_score = min(1.0, (rg_deviation + rb_deviation + gb_deviation) / 0.5)
        
        # Add deviation from natural standard deviation ratios
        std_ratio_score = min(1.0, abs(1.0 - std_ratio_rg) + abs(1.0 - std_ratio_rb) + abs(1.0 - std_ratio_gb))
        
        # Combine scores
        return 0.6 * color_bias_score + 0.4 * std_ratio_score
    
    def _analyze_noise_patterns(self, image):
        """
        Analyze noise patterns which differ between real and AI-generated images.
        AI-generated images often have unnatural noise patterns or lack natural noise.
        """
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply bilateral filter to separate detail from noise
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Extract noise component
        noise = gray.astype(np.float32) - filtered.astype(np.float32)
        
        # Make sure dimensions are even for DCT
        h, w = noise.shape
        if h % 2 == 1:
            noise = noise[:-1, :]
        if w % 2 == 1:
            noise = noise[:, :-1]
            
        # Check if we have valid dimensions
        if noise.shape[0] == 0 or noise.shape[1] == 0:
            # Can't analyze noise patterns for this image
            return 0.35  # Return moderate-low score when analysis isn't possible
        
        try:
            # Calculate noise statistics
            noise_mean = np.mean(noise)
            noise_std = np.std(noise)
            # Calculate histogram with more bins for better characterization
            hist, bins = np.histogram(noise, bins=100)
            # Calculate entropy from histogram
            hist = hist / (np.sum(hist) + 1e-10)
            noise_entropy = stats.entropy(hist + 1e-10)
            
            # AI images often have different noise distributions
            # Calculate frequency domain characteristics of noise
            noise_dct = cv2.dct(np.float32(noise))
            noise_spectrum = np.abs(noise_dct.flatten())
            
            # High frequency components
            h, w = noise_dct.shape
            high_freq_mask = np.zeros((h, w), dtype=bool)
            high_freq_mask[h//2:, w//2:] = True  # Bottom-right quadrant (high frequencies)
            high_freq_ratio = np.sum(np.abs(noise_dct[high_freq_mask])) / (np.sum(np.abs(noise_dct)) + 1e-10)
            
            # Natural images typically have a high-frequency ratio between 0.10 and 0.30
            # Values outside this range are more likely to be AI-generated
            natural_range = (0.10, 0.30)
            deviation = max(0, natural_range[0] - high_freq_ratio, high_freq_ratio - natural_range[1])
            
            # Calculate normalized noise pattern score (0-1)
            # Adjust the formula to be less sensitive (reduced multiplier from 6.0 to 4.0)
            noise_pattern_score = min(1.0, max(0, deviation) * 4.0)
            
            # Evaluate noise entropy - AI images often have lower noise entropy
            # Adjust the entropy model - real images typically have entropy between 3.5 and 6.5
            natural_entropy_range = (3.5, 6.5)
            entropy_deviation = max(0, natural_entropy_range[0] - noise_entropy, noise_entropy - natural_entropy_range[1])
            noise_entropy_score = min(1.0, entropy_deviation * 0.8)  # Reduced sensitivity
            
            # Examine noise standard deviation - real images typically have higher variation
            # AI images often have unnaturally consistent noise
            std_score = max(0, min(1.0, (15.0 - noise_std) / 15.0))
            
            # Combine scores with adjusted weights that are less likely to cause false positives
            # Reduced influence of noise pattern overall
            return 0.4 * noise_pattern_score + 0.3 * noise_entropy_score + 0.3 * std_score
        except Exception as e:
            print(f"Warning: Error in noise pattern analysis: {e}")
            return 0.35  # Return moderate-low score when analysis fails
    
    def _png_specific_analysis(self, image, is_png):
        """
        Special analysis techniques for PNG images, which may require different thresholds
        and approaches than JPEG images due to different compression artifacts.
        """
        if not is_png:
            return 0.0
            
        # For PNG files we'll analyze:
        # 1. Pixel value distributions (PNG AI images often have specific value distributions)
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Calculate histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / np.sum(hist)
        
        # Calculate entropy of pixel distribution
        pixel_entropy = stats.entropy(hist + 1e-10)
        
        # AI-generated PNGs often have abnormal pixel value distributions
        # Calculate frequency of pixel value changes
        h, w = gray.shape
        h_changes = np.sum(np.abs(np.diff(gray, axis=0)))
        v_changes = np.sum(np.abs(np.diff(gray, axis=1)))
        change_density = (h_changes + v_changes) / (h * w)
        
        # Score based on change density (AI images often have specific change density patterns)
        # Calibrated based on testing AI-generated PNGs
        change_score = min(1.0, max(0, 0.35 - change_density) * 3.0)
        
        # Score based on entropy (AI PNGs often have specific entropy patterns)
        entropy_score = min(1.0, max(0, 7.0 - pixel_entropy) / 3.5)
        
        # Combine scores
        return 0.5 * change_score + 0.5 * entropy_score
    
    def detect_image(self, image_path):
        """
        Detect if an image is a potential deepfake using multiple methods
        """
        try:
            # Check file format
            file_format = imghdr.what(image_path)
            is_png = file_format == 'png'
            
            # Load the image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not read image {image_path}")
                return {
                    "result": "ERROR",
                    "message": "Could not read image"
                }
            
            # Convert to grayscale for DCT analysis
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Ensure dimensions are even (required for some DCT implementations)
            h, w = gray.shape
            if h % 2 == 1:
                gray = gray[:-1, :]
            if w % 2 == 1:
                gray = gray[:, :-1]
            
            # Apply DCT transform
            dct_coeffs = cv2.dct(np.float32(gray))
            
            # Flatten DCT coefficients
            dct_coeffs_flat = dct_coeffs.flatten()
            
            # Take absolute values for leading digit analysis
            abs_coeffs = np.abs(dct_coeffs_flat)
            
            # Filter out very small coefficients that might be due to numerical precision
            filtered_coeffs = abs_coeffs[abs_coeffs > 1e-10]
            
            # Extract leading digits
            leading_digits = np.floor(filtered_coeffs / 10 ** (np.floor(np.log10(filtered_coeffs)))).astype(int)
            
            # Count frequency of each leading digit (1-9)
            digit_counts = np.zeros(9)
            for d in range(1, 10):
                digit_counts[d-1] = np.sum(leading_digits == d)
            
            # Convert to frequencies
            observed_freq = digit_counts / np.sum(digit_counts) if np.sum(digit_counts) > 0 else np.zeros(9)
            
            # Calculate Euclidean distance from Benford's Law
            benford_distance = np.linalg.norm(observed_freq - self.benford_freq)
            
            # Check if the image deviates significantly from Benford's Law
            benford_fake = benford_distance > self.threshold
            
            # ---- DCT Spectrum Analysis ----
            
            # Create histogram of normalized DCT coefficients
            norm_coeffs = dct_coeffs_flat / (np.max(np.abs(dct_coeffs_flat)) + 1e-10)
            hist, bin_edges = np.histogram(norm_coeffs, bins=100, range=(-1, 1), density=True)
            observed_dist = hist / np.sum(hist) if np.sum(hist) > 0 else np.zeros(100)
            
            # Calculate score using high-frequency weighted analysis
            hf_score = self._compute_dct_spectrum_score(observed_dist, self.dct_expected_dist)
            
            # Calculate score using block-based analysis
            block_score = self._analyze_dct_blocks(gray)
            
            # Calculate score using multi-scale analysis
            multi_scale_score = self._multi_scale_dct_analysis(gray)
            
            # Combined DCT analysis score with weighted methods:
            # - 40% High-frequency analysis (most effective for many deepfakes)
            # - 30% Block-based analysis (effective for detecting local inconsistencies)
            # - 30% Multi-scale analysis (effective for detecting artifacts at different scales)
            dct_score = 0.4 * hf_score + 0.3 * block_score + 0.3 * multi_scale_score
            
            # Additional analyses for AI detection
            try:
                color_bias_score = self._detect_color_biases_ai(image)
            except Exception as e:
                print(f"Warning: Error in color bias analysis: {e}")
                color_bias_score = 0.3  # Default moderate-low score
                
            try:
                noise_pattern_score = self._analyze_noise_patterns(image)
            except Exception as e:
                print(f"Warning: Error in noise pattern analysis: {e}")
                noise_pattern_score = 0.35  # Default moderate-low score
                
            try:
                png_score = self._png_specific_analysis(image, is_png)
            except Exception as e:
                print(f"Warning: Error in PNG-specific analysis: {e}")
                png_score = 0.0  # Default score
            
            # Use appropriate threshold based on file format
            dct_threshold_to_use = self.png_threshold if is_png else self.dct_threshold
            
            # Calculate combined AI detection score with adjusted weights
            # Reduce weight of noise pattern analysis and increase weight of DCT score
            ai_detection_score = 0.45 * dct_score + 0.3 * color_bias_score + 0.15 * noise_pattern_score + 0.1 * png_score
            
            # Check if the image shows DCT spectrum anomalies
            dct_fake = dct_score > dct_threshold_to_use
            
            # Check if AI detection score indicates AI generation
            # Use increased threshold to avoid false positives
            ai_fake = ai_detection_score > self.ai_threshold
            
            # Combined result - consider it fake if any method thinks it's fake
            # If DCT is only slightly above threshold and Benford's Law indicates authentic, require AI detection as well
            if dct_fake and not benford_fake and dct_score < dct_threshold_to_use + 0.015:
                # For borderline DCT cases, require additional confirmation from AI detection
                combined_fake = ai_fake
            else:
                combined_fake = benford_fake or dct_fake or ai_fake
            
            # Return detailed results
            return {
                "result": "DEEPFAKE DETECTED" if combined_fake else "LIKELY AUTHENTIC",
                "benford_analysis": {
                    "distance": benford_distance,
                    "threshold": self.threshold,
                    "result": "DEEPFAKE DETECTED" if benford_fake else "LIKELY AUTHENTIC",
                    "observed_frequencies": observed_freq.tolist(),
                    "expected_frequencies": self.benford_freq.tolist()
                },
                "dct_analysis": {
                    "score": dct_score,
                    "threshold": dct_threshold_to_use,
                    "result": "DEEPFAKE DETECTED" if dct_fake else "LIKELY AUTHENTIC",
                    "hf_score": hf_score,
                    "block_score": block_score,
                    "multi_scale_score": multi_scale_score
                },
                "ai_detection": {
                    "score": ai_detection_score,
                    "threshold": self.ai_threshold,
                    "result": "AI GENERATED" if ai_fake else "LIKELY NATURAL",
                    "color_bias_score": color_bias_score,
                    "noise_pattern_score": noise_pattern_score,
                    "png_specific_score": png_score,
                    "is_png": is_png
                }
            }
            
        except Exception as e:
            print(f"Error analyzing image: {e}")
            import traceback
            traceback.print_exc()
            
            # Return error result with properly structured data to avoid KeyErrors
            return {
                "result": "ERROR",
                "message": str(e),
                "benford_analysis": {
                    "distance": 0.0,
                    "threshold": self.threshold,
                    "result": "ERROR",
                    "observed_frequencies": self.benford_freq.tolist(),  # Default to expected
                    "expected_frequencies": self.benford_freq.tolist()
                },
                "dct_analysis": {
                    "score": 0.0,
                    "threshold": self.dct_threshold,
                    "result": "ERROR",
                    "hf_score": 0.0,
                    "block_score": 0.0,
                    "multi_scale_score": 0.0
                },
                "ai_detection": {
                    "score": 0.0,
                    "result": "ERROR",
                    "color_bias_score": 0.0,
                    "noise_pattern_score": 0.0,
                    "png_specific_score": 0.0,
                    "is_png": False
                }
            }
    
    def detect_audio(self, audio_path):
        """
        Detect if audio might be deepfaked using Benford's Law on spectral data
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            dict: Analysis results
        """
        try:
            # Check if audio file exists
            if not os.path.isfile(audio_path):
                return {
                    "result": "ERROR",
                    "message": f"Audio file not found: {audio_path}"
                }
            
            # Check if librosa is available
            if not LIBROSA_AVAILABLE:
                return {
                    "result": "ERROR", 
                    "message": "Could not import librosa. Audio analysis requires librosa to be installed."
                }
            
            # Load the audio file
            try:
                y, sr = librosa.load(audio_path, sr=None)
            except Exception as e:
                return {
                    "result": "ERROR",
                    "message": f"Could not read audio file: {str(e)}"
                }
            
            # Compute spectrograms (magnitudes of Short-Time Fourier Transform)
            D = np.abs(librosa.stft(y))
            
            # Compute Mel-scaled spectrogram
            mel_spec = librosa.feature.melspectrogram(S=D, sr=sr)
            
            # Compute chromagram
            chroma = librosa.feature.chroma_stft(S=D, sr=sr)
            
            # Combine spectral features
            spectral_data = np.concatenate([D.flatten(), mel_spec.flatten(), chroma.flatten()])
            
            # Extract non-zero values for leading digit analysis
            non_zero_values = spectral_data[spectral_data > 1e-10]
            
            # Extract leading digits
            leading_digits = self._extract_leading_digits(non_zero_values)
            
            # Calculate Benford deviation
            result = self._compute_benford_distance(leading_digits)
            
            if result is None:
                return {
                    "result": "ERROR",
                    "message": "Could not compute Benford's Law distribution for audio."
                }
                
            distance, observed_freq = result
            
            # Check if the audio deviates from Benford's Law
            audio_fake = distance > self.threshold
            
            # Get additional spectral features
            spec_contrast = librosa.feature.spectral_contrast(S=D, sr=sr).flatten()
            spec_bandwidth = librosa.feature.spectral_bandwidth(S=D, sr=sr).flatten()
            
            # Calculate statistics of spectral features
            contrast_mean = np.mean(spec_contrast)
            contrast_std = np.std(spec_contrast)
            bandwidth_mean = np.mean(spec_bandwidth)
            bandwidth_std = np.std(spec_bandwidth)
            
            # Create feature array for audio
            audio_features = np.array([
                contrast_mean, contrast_std, bandwidth_mean, bandwidth_std
            ])
            
            # Calculate additional audio analysis score
            # This is a simplified model and could be enhanced with a trained classifier
            audio_score = 0.5 * distance + 0.3 * (contrast_std / (contrast_mean + 1e-10)) + 0.2 * (bandwidth_std / (bandwidth_mean + 1e-10))
            
            # Return comprehensive results
            return {
                "result": "DEEPFAKE DETECTED" if audio_fake else "LIKELY AUTHENTIC",
                "benford_analysis": {
                    "distance": distance,
                    "threshold": self.threshold,
                    "result": "DEEPFAKE DETECTED" if audio_fake else "LIKELY AUTHENTIC",
                    "observed_frequencies": observed_freq.tolist(),
                    "expected_frequencies": self.benford_freq.tolist()
                },
                "spectral_analysis": {
                    "score": audio_score,
                    "contrast_uniformity": contrast_std / (contrast_mean + 1e-10),
                    "bandwidth_uniformity": bandwidth_std / (bandwidth_mean + 1e-10)
                }
            }
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "result": "ERROR",
                "message": f"Audio analysis failed: {str(e)}"
            }
    
    def detect_video(self, video_path, num_frames=10, include_audio=False):
        """
        Detect if a video is a potential deepfake by analyzing frames and optionally audio
        
        Args:
            video_path (str): Path to the video file
            num_frames (int): Number of frames to sample from the video
            include_audio (bool): Whether to include audio analysis
            
        Returns:
            dict: Analysis results with frame-by-frame and overall scores
        """
        try:
            # Check if video file exists
            if not os.path.isfile(video_path):
                return {
                    "result": "ERROR",
                    "message": f"Video file not found: {video_path}"
                }
            
            # Open video file
            video_capture = cv2.VideoCapture(video_path)
            if not video_capture.isOpened():
                return {
                    "result": "ERROR",
                    "message": f"Could not open video file: {video_path}"
                }
            
            # Get video properties
            total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = video_capture.get(cv2.CAP_PROP_FPS)
            
            # Calculate frame sampling positions (evenly distributed)
            frame_positions = []
            if total_frames <= num_frames:
                # Use all frames if there are fewer than requested
                frame_positions = range(total_frames)
            else:
                # Sample frames evenly throughout the video
                for i in range(num_frames):
                    position = int(i * total_frames / num_frames)
                    frame_positions.append(position)
            
            # Initialize analysis results
            frame_results = []
            benford_scores = []
            dct_scores = []
            ai_scores = []
            
            # Process each selected frame
            for frame_position in frame_positions:
                # Set the position
                video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_position)
                success, frame = video_capture.read()
                
                if not success:
                    continue
                
                # Create a temporary file for the frame
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                    temp_frame_path = temp_file.name
                    
                try:
                    # Save the frame to the temporary file
                    cv2.imwrite(temp_frame_path, frame)
                    
                    # Analyze the frame
                    frame_result = self.detect_image(temp_frame_path)
                    
                    # Add frame position information
                    frame_result["frame_position"] = frame_position
                    frame_result["timestamp"] = frame_position / fps if fps > 0 else 0
                    
                    # Store results
                    frame_results.append(frame_result)
                    
                    # Collect scores for overall analysis
                    if "benford_analysis" in frame_result:
                        benford_scores.append(frame_result["benford_analysis"]["distance"])
                    
                    if "dct_analysis" in frame_result:
                        dct_scores.append(frame_result["dct_analysis"]["score"])
                    
                    if "ai_detection" in frame_result:
                        ai_scores.append(frame_result["ai_detection"]["score"])
                        
                finally:
                    # Clean up the temporary file
                    if os.path.exists(temp_frame_path):
                        os.remove(temp_frame_path)
            
            # Release the video capture
            video_capture.release()
            
            # Calculate average scores
            avg_benford_distance = np.mean(benford_scores) if benford_scores else 0
            avg_dct_score = np.mean(dct_scores) if dct_scores else 0
            avg_ai_score = np.mean(ai_scores) if ai_scores else 0
            
            # Analyze audio if requested and MoviePy is available
            audio_result = None
            if include_audio and MOVIEPY_AVAILABLE:
                try:
                    # Extract and analyze audio
                    video = mp.VideoFileClip(video_path)
                    
                    # Create a temporary file for the audio
                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                        temp_audio_path = temp_audio.name
                    
                    try:
                        # Extract audio
                        video.audio.write_audiofile(temp_audio_path, verbose=False, logger=None)
                        
                        # Analyze audio using Benford's Law on spectral data
                        audio_result = self.detect_audio(temp_audio_path)
                    finally:
                        # Clean up
                        if os.path.exists(temp_audio_path):
                            os.remove(temp_audio_path)
                        video.close()
                except Exception as e:
                    audio_result = {
                        "result": "ERROR",
                        "message": f"Audio analysis failed: {str(e)}"
                    }
            
            # Determine if the video is likely a deepfake based on all analyses
            # We weight frame analysis more heavily than audio
            benford_fake = avg_benford_distance > self.threshold
            dct_fake = avg_dct_score > self.dct_threshold
            ai_fake = avg_ai_score > self.ai_threshold
            
            # Calculate percentage of frames flagged by each method
            benford_flagged_percent = sum(1 for result in frame_results 
                                         if "benford_analysis" in result and 
                                         result["benford_analysis"]["result"] == "DEEPFAKE DETECTED") / len(frame_results) * 100 if frame_results else 0
            
            dct_flagged_percent = sum(1 for result in frame_results 
                                     if "dct_analysis" in result and 
                                     result["dct_analysis"]["result"] == "DEEPFAKE DETECTED") / len(frame_results) * 100 if frame_results else 0
            
            ai_flagged_percent = sum(1 for result in frame_results 
                                    if "ai_detection" in result and 
                                    result["ai_detection"]["result"] == "AI GENERATED") / len(frame_results) * 100 if frame_results else 0
            
            # For video, we use more stringent rules to reduce false positives
            # At least 40% of frames should be flagged by any method to consider the video fake
            min_percent_flagged = 40
            
            # Combined detection logic
            is_deepfake = (
                (benford_flagged_percent >= min_percent_flagged) or
                (dct_flagged_percent >= min_percent_flagged) or 
                (ai_flagged_percent >= min_percent_flagged)
            )
            
            # Return comprehensive results
            return {
                "result": "DEEPFAKE DETECTED" if is_deepfake else "LIKELY AUTHENTIC",
                "frame_analysis": {
                    "num_frames_analyzed": len(frame_results),
                    "benford_analysis": {
                        "avg_distance": avg_benford_distance,
                        "threshold": self.threshold,
                        "flagged_percent": benford_flagged_percent,
                        "result": "DEEPFAKE DETECTED" if benford_flagged_percent >= min_percent_flagged else "LIKELY AUTHENTIC"
                    },
                    "dct_analysis": {
                        "avg_score": avg_dct_score,
                        "threshold": self.dct_threshold,
                        "flagged_percent": dct_flagged_percent,
                        "result": "DEEPFAKE DETECTED" if dct_flagged_percent >= min_percent_flagged else "LIKELY AUTHENTIC"
                    },
                    "ai_detection": {
                        "avg_score": avg_ai_score,
                        "threshold": self.ai_threshold,
                        "flagged_percent": ai_flagged_percent,
                        "result": "AI GENERATED" if ai_flagged_percent >= min_percent_flagged else "LIKELY NATURAL"
                    }
                },
                "audio_analysis": audio_result,
                "detailed_frames": frame_results
            }
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "result": "ERROR",
                "message": f"Video analysis failed: {str(e)}"
            }
    
    def detect(self, media_path, media_type, **kwargs):
        """
        Detect if media is a deepfake based on media type.
        
        Args:
            media_path (str): Path to the media file.
            media_type (str): Type of media ('image', 'audio', or 'video').
            **kwargs: Additional arguments for specific media types.
            
        Returns:
            tuple: Various metrics based on media type
            
        Raises:
            ValueError: If media_type is not 'image', 'audio', or 'video'.
        """
        if media_type == "image":
            return self.detect_image(media_path)
        elif media_type == "audio":
            return self.detect_audio(media_path)
        elif media_type == "video":
            num_frames = kwargs.get('num_frames', 10)
            include_audio = kwargs.get('include_audio', False) and MOVIEPY_AVAILABLE
            return self.detect_video(media_path, num_frames, include_audio)
        else:
            raise ValueError("Media type must be 'image', 'audio', or 'video'")
    
    def analyze_folder(self, folder_path):
        """
        Analyze all images in a folder for deepfake detection.
        
        Args:
            folder_path (str): Path to the folder containing images
            
        Returns:
            tuple: (results, summary)
                results: List of dictionaries with detailed results for each file
                summary: Dictionary with summary statistics
        """
        import os
        import glob
        
        if not os.path.isdir(folder_path):
            raise ValueError(f"Not a directory: {folder_path}")
        
        # Get all image files in the folder
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
        
        if not image_files:
            raise ValueError(f"No image files found in {folder_path}")
        
        # Create results list
        results = []
        
        # Track totals for summary
        total_files = len(image_files)
        deepfakes = 0
        benford_fakes = 0
        dct_fakes = 0
        errors = 0
        
        # Process each image
        for img_path in image_files:
            try:
                # Detect deepfake
                result = self.detect_image(img_path)
                
                # Determine individual method results
                is_benford_fake = result["benford_analysis"]["result"] == "DEEPFAKE DETECTED"
                is_dct_fake = result["dct_analysis"]["result"] == "DEEPFAKE DETECTED"
                
                # Update counters
                if result["result"] == "DEEPFAKE DETECTED":
                    deepfakes += 1
                if is_benford_fake:
                    benford_fakes += 1
                if is_dct_fake:
                    dct_fakes += 1
                
                # Add to results
                results.append({
                    "file": os.path.basename(img_path),
                    "is_deepfake": result["result"] == "DEEPFAKE DETECTED",
                    "is_benford_fake": is_benford_fake,
                    "is_dct_fake": is_dct_fake,
                    "benford_distance": result["benford_analysis"]["distance"],
                    "dct_score": result["dct_analysis"]["score"]
                })
            except Exception as e:
                errors += 1
                results.append({
                    "file": os.path.basename(img_path),
                    "error": str(e)
                })
        
        # Create summary
        summary = {
            "total": total_files,
            "deepfakes": deepfakes,
            "benford_fakes": benford_fakes,
            "dct_fakes": dct_fakes,
            "authentic": total_files - deepfakes,
            "errors": errors
        }
        
        return results, summary 