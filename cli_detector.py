#!/usr/bin/env python3
"""
Command Line Interface for Deepfake Detection

This script provides a command-line interface for detecting deepfakes in images and videos.
It supports both individual file analysis and batch processing for folders.
"""

import os
import sys
import cv2
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from tqdm import tqdm
from deepfake_detector import DeepfakeDetector

def plot_benford_distribution(observed_freq, expected_freq, output_path=None):
    """Generate a bar plot comparing observed vs expected leading digit frequencies"""
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Set up bar positions
    digits = np.arange(1, 10)
    width = 0.35
    
    # Create bars
    ax.bar(digits - width/2, observed_freq * 100, width, label='Observed (%)', color='#4472C4')
    ax.bar(digits + width/2, expected_freq * 100, width, label='Expected (Benford\'s Law) (%)', color='#ED7D31')
    
    # Add details
    ax.set_xlabel('Leading Digit')
    ax.set_ylabel('Frequency (%)')
    ax.set_title('Leading Digit Distribution - Observed vs. Benford\'s Law')
    ax.set_xticks(digits)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend()
    
    # Add grid lines
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Tight layout
    plt.tight_layout()
    
    # Save or show the plot
    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()

def print_detailed_results(result):
    """Print detailed analysis results"""
    
    print("\n============================================================")
    if result["result"] == "DEEPFAKE DETECTED":
        print("❌ DEEPFAKE DETECTED")
    else:
        print("✓ LIKELY AUTHENTIC")
    print("============================================================\n")
    
    # Benford's Law Analysis
    print("[ Benford's Law Analysis ]")
    print(f"Euclidean Distance: {result['benford_analysis']['distance']:.6f}")
    print(f"Threshold: {result['benford_analysis']['threshold']:.6f}")
    print(f"Result: {result['benford_analysis']['result']}")
    
    # Print leading digit distribution
    print("\nLeading Digit Distribution:")
    print("Digit | Observed (%) | Expected (%)")
    print("----------------------------------------")
    for i in range(9):
        print(f"  {i+1}   |     {result['benford_analysis']['observed_frequencies'][i]*100:5.2f}%  |     {result['benford_analysis']['expected_frequencies'][i]*100:5.2f}%")
    
    # DCT Analysis
    print("\n[ Enhanced DCT Coefficient Analysis ]")
    print(f"Combined DCT Score: {result['dct_analysis']['score']:.6f}")
    print(f"Threshold: {result['dct_analysis']['threshold']:.6f}")
    print(f"Result: {result['dct_analysis']['result']}")
    
    # Print detailed method scores
    print("\nDetailed method scores:")
    print(f"1. High-frequency Weighted Analysis: {result['dct_analysis']['hf_score']:.6f}")
    print(f"2. Block-based Analysis:            {result['dct_analysis']['block_score']:.6f}")
    print(f"3. Multi-scale DCT Analysis:        {result['dct_analysis']['multi_scale_score']:.6f}")
    
    print("\nMethod weights:")
    print("- High-frequency Analysis: 40%")
    print("- Block-based Analysis:    30%")
    print("- Multi-scale Analysis:    30%")
    
    # Print AI-specific detection results if file is AI generated
    if "ai_detection" in result:
        print("\n[ AI Generation Detection ]")
        print(f"AI Detection Score: {result['ai_detection']['score']:.6f}")
        print(f"Result: {result['ai_detection']['result']}")
        
        if result["ai_detection"]["is_png"]:
            print("\nFile Format: PNG (using specialized PNG analysis)")
        else:
            print("\nFile Format: JPEG/Other")
        
        print("\nAI Detection Components:")
        print(f"- Color Bias Analysis:     {result['ai_detection']['color_bias_score']:.6f}")
        print(f"- Noise Pattern Analysis:  {result['ai_detection']['noise_pattern_score']:.6f}")
        print(f"- Format-specific Score:   {result['ai_detection']['png_specific_score']:.6f}")

def analyze_file(file_path, detector, output_dir=None, save_plot=False):
    """Analyze a single file"""
    print(f"Analyzing {file_path}...")
    
    # Detect file type
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
        # Image file
        result = detector.detect_image(file_path)
    elif ext in ['.mp4', '.mov', '.avi', '.mkv', '.webm']:
        # Video file
        print("Video analysis not currently supported in CLI mode")
        return False
    elif ext in ['.mp3', '.wav', '.ogg', '.flac']:
        # Audio file
        print("Audio analysis not currently supported in CLI mode")
        return False
    else:
        print(f"Unsupported file format: {ext}")
        return False
    
    # Print results
    print_detailed_results(result)
    
    # Plot Benford's distribution if requested
    if save_plot and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}_benford.png")
        plot_benford_distribution(
            np.array(result['benford_analysis']['observed_frequencies']),
            np.array(result['benford_analysis']['expected_frequencies']),
            output_path
        )
        print(f"Benford distribution plot saved to {output_path}")
    
    return result

def analyze_folder(folder_path, detector, output_dir=None, save_plot=False):
    """Analyze all image files in a folder"""
    print(f"Analyzing all images in {folder_path}...")
    
    # Define supported image extensions
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # Get list of all supported image files
    image_files = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            _, ext = os.path.splitext(file)
            if ext.lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print("No supported image files found in the folder.")
        return
    
    print(f"Found {len(image_files)} images to analyze.")
    
    # Initialize counters
    total_files = len(image_files)
    deepfakes_combined = 0
    deepfakes_benford = 0
    deepfakes_dct = 0
    authentic = 0
    
    # Detailed results storage
    detailed_results = []
    
    # Process each file
    for file_path in tqdm(image_files, desc="Processing images"):
        try:
            result = detector.detect_image(file_path)
            
            # Count results
            if result["result"] == "DEEPFAKE DETECTED":
                deepfakes_combined += 1
            else:
                authentic += 1
            
            if result["benford_analysis"]["result"] == "DEEPFAKE DETECTED":
                deepfakes_benford += 1
                
            if result["dct_analysis"]["result"] == "DEEPFAKE DETECTED":
                deepfakes_dct += 1
            
            # Store detailed results
            detailed_results.append({
                "file": os.path.basename(file_path),
                "benford_result": result["benford_analysis"]["result"],
                "benford_distance": result["benford_analysis"]["distance"],
                "dct_result": result["dct_analysis"]["result"],
                "dct_score": result["dct_analysis"]["score"],
                "combined": result["result"]
            })
            
            # Generate plot if requested
            if save_plot and output_dir:
                os.makedirs(output_dir, exist_ok=True)
                base_name = os.path.splitext(os.path.basename(file_path))[0]
                output_path = os.path.join(output_dir, f"{base_name}_benford.png")
                plot_benford_distribution(
                    np.array(result['benford_analysis']['observed_frequencies']),
                    np.array(result['benford_analysis']['expected_frequencies']),
                    output_path
                )
        except Exception as e:
            print(f"Error analyzing {file_path}: {e}")
    
    # Print summary
    print("\nAnalysis Complete\n")
    print(f"Total Files: {total_files}")
    print(f"Deepfakes Detected (Combined): {deepfakes_combined}")
    print(f"Deepfakes Detected (Benford's Law): {deepfakes_benford}")
    print(f"Deepfakes Detected (DCT Spectrum): {deepfakes_dct}")
    print(f"Authentic: {authentic}")
    
    # Print detailed results table
    print("\nDetailed Results:")
    print("File | Benford Result | Benford Distance | DCT Result | DCT Score | Combined")
    print("---------------------------------------------------------------------")
    for result in detailed_results:
        benford_result = "Deepfake" if result["benford_result"] == "DEEPFAKE DETECTED" else "Authentic"
        dct_result = "Deepfake" if result["dct_result"] == "DEEPFAKE DETECTED" else "Authentic"
        combined_result = "Deepfake" if result["combined"] == "DEEPFAKE DETECTED" else "Authentic"
        print(f"{result['file']} | {benford_result} | {result['benford_distance']:.6f} | {dct_result} | {result['dct_score']:.6f} | {combined_result}")
    
    # Save the last result for detailed printing
    return detailed_results[-1] if detailed_results else None

def main():
    parser = argparse.ArgumentParser(description='Deepfake Detector CLI')
    
    # Required argument - specify file or folder to analyze
    parser.add_argument('path', help='Path to image file, audio file, video file, or folder to analyze')
    
    # Media type - used to determine the analysis method
    parser.add_argument('--type', choices=['image', 'audio', 'video', 'folder'], 
                        default=None, help='Type of media to analyze (default: auto-detect)')
    
    # Optional arguments - thresholds for detection
    parser.add_argument('--threshold', type=float, default=0.048, 
                        help='Threshold for Benford\'s Law deviation detection (default: 0.048)')
    parser.add_argument('--dct-threshold', type=float, default=0.16,
                        help='Threshold for DCT coefficient analysis (default: 0.16)')
    parser.add_argument('--png-threshold', type=float, default=0.155,
                        help='Threshold for PNG-specific analysis (default: 0.155)')
    parser.add_argument('--ai-threshold', type=float, default=0.25,
                        help='Threshold for AI-specific detection methods (default: 0.25)')
    
    # Video analysis specific parameters
    parser.add_argument('--frames', type=int, default=10, 
                        help='Number of frames to sample for video analysis (default: 10)')
    parser.add_argument('--audio', action='store_true',
                        help='Include audio analysis for video files (default: False)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Display detailed analysis information (default: False)')
    
    # Parse the arguments
    args = parser.parse_args()
    
    # Create detector with specified thresholds
    detector = DeepfakeDetector(
        threshold=args.threshold, 
        dct_threshold=args.dct_threshold,
        png_threshold=args.png_threshold,
        ai_threshold=args.ai_threshold
    )
    
    # Determine path and content type
    path = args.path
    media_type = args.type
    
    if not os.path.exists(path):
        print(f"Error: Path does not exist: {path}")
        return 1
    
    # Auto-detect media type if not specified
    if media_type is None:
        if os.path.isdir(path):
            media_type = 'folder'
        else:
            # Simple extension-based detection
            ext = os.path.splitext(path)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                media_type = 'image'
            elif ext in ['.mp3', '.wav', '.ogg', '.flac']:
                media_type = 'audio'
            elif ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                media_type = 'video'
            else:
                print(f"Error: Could not determine media type for {path}")
                print("Please specify using --type [image|audio|video|folder]")
                return 1
    
    try:
        # Process based on media type
        if media_type == 'folder':
            print(f"Analyzing folder: {path}")
            results, summary = detector.analyze_folder(path)
            
            # Print results
            print("\nResults:")
            for result in results:
                if 'error' in result:
                    print(f"{result['file']}: Error - {result['error']}")
                else:
                    print(f"{result['file']}: {'DEEPFAKE' if result['is_deepfake'] else 'AUTHENTIC'} (Benford: {result['benford_distance']:.6f}, DCT: {result['dct_score']:.6f})")
            
            # Print summary
            print("\nSummary:")
            print(f"Total files: {summary['total']}")
            print(f"Deepfakes: {summary['deepfakes']} ({summary['deepfakes']/summary['total']*100:.1f}%)")
            print(f"Authentic: {summary['authentic']} ({summary['authentic']/summary['total']*100:.1f}%)")
            if summary['errors'] > 0:
                print(f"Errors: {summary['errors']} ({summary['errors']/summary['total']*100:.1f}%)")
            
        elif media_type == 'image':
            print(f"Analyzing image: {path}")
            result = detector.detect_image(path)
            
            print(f"\nResult: {result['result']}")
            
            # Print Benford's Law results
            print("\nBenford's Law Analysis:")
            print(f"Euclidean Distance: {result['benford_analysis']['distance']}")
            print(f"Threshold: {result['benford_analysis']['threshold']}")
            print(f"Result: {result['benford_analysis']['result']}")
            
            print("\nLeading Digit Distribution:")
            print("Digit | Observed (%) | Expected (%)")
            print("----------------------------------------")
            for i in range(9):
                observed = result['benford_analysis']['observed_frequencies'][i] * 100
                expected = result['benford_analysis']['expected_frequencies'][i] * 100
                print(f"  {i+1}   |     {observed:5.2f}%  |     {expected:5.2f}%")
            
            # Print DCT results
            print("\nEnhanced DCT Coefficient Analysis:")
            print(f"Combined DCT Score: {result['dct_analysis']['score']}")
            print(f"Threshold: {result['dct_analysis']['threshold']}")
            print(f"Result: {result['dct_analysis']['result']}")
            
            print("\nDetailed method scores:")
            print(f"1. High-frequency Weighted Analysis: {result['dct_analysis']['hf_score']}")
            print(f"2. Block-based Analysis:            {result['dct_analysis']['block_score']}")
            print(f"3. Multi-scale DCT Analysis:        {result['dct_analysis']['multi_scale_score']}")
            
            print("\nMethod weights:")
            print("- High-frequency Analysis: 40%")
            print("- Block-based Analysis:    30%")
            print("- Multi-scale Analysis:    30%")
            
            # Print AI Detection results if available
            if 'ai_detection' in result:
                print("\nAI Generation Detection:")
                print(f"AI Detection Score: {result['ai_detection']['score']}")
                print(f"Threshold: {result['ai_detection']['threshold']}")
                print(f"Result: {result['ai_detection']['result']}")
                
                print("\nAI Detection Components:")
                print(f"- Color Bias Analysis:     {result['ai_detection']['color_bias_score']}")
                print(f"- Noise Pattern Analysis:  {result['ai_detection']['noise_pattern_score']}")
                
                if result['ai_detection']['is_png']:
                    print(f"- PNG-specific Analysis:   {result['ai_detection']['png_specific_score']}")
                    print("\nFile Format: PNG (using specialized PNG analysis)")
                else:
                    print("\nFile Format: JPEG/Other")
                
        elif media_type == 'audio':
            print(f"Analyzing audio: {path}")
            result = detector.detect_audio(path)
            
            if "message" in result and result.get("result") == "ERROR":
                print(f"\nError: {result['message']}")
                return 1
                
            print(f"\nResult: {result['result']}")
            
            # Print Benford's Law results
            print("\nBenford's Law Analysis:")
            benford_analysis = result["benford_analysis"]
            print(f"Distance: {benford_analysis['distance']:.6f}")
            print(f"Threshold: {benford_analysis['threshold']:.6f}")
            print(f"Result: {benford_analysis['result']}")
            
            if args.verbose:
                print("\nLeading Digit Distribution:")
                print("Digit | Observed (%) | Expected (%)")
                print("----------------------------------------")
                for i in range(9):
                    observed = benford_analysis['observed_frequencies'][i] * 100
                    expected = benford_analysis['expected_frequencies'][i] * 100
                    print(f"  {i+1}   |     {observed:5.2f}%  |     {expected:5.2f}%")
            
            # Print spectral analysis results
            print("\nSpectral Analysis:")
            spectral_analysis = result["spectral_analysis"]
            print(f"Spectral Score: {spectral_analysis['score']:.6f}")
            print(f"Contrast Uniformity: {spectral_analysis['contrast_uniformity']:.6f}")
            print(f"Bandwidth Uniformity: {spectral_analysis['bandwidth_uniformity']:.6f}")
            
            if args.verbose:
                print("\nNote: Higher uniformity values may indicate synthetic or manipulated audio")
            
        elif media_type == 'video':
            print(f"Analyzing video: {path}")
            print(f"Sampling {args.frames} frames...")
            if args.audio:
                print("Including audio analysis...")
            
            result = detector.detect_video(path, num_frames=args.frames, include_audio=args.audio)
            
            if "message" in result and result.get("result") == "ERROR":
                print(f"\nError: {result['message']}")
                return 1
                
            print(f"\nResult: {result['result']}")
            
            # Print frame analysis summary
            frame_analysis = result["frame_analysis"]
            print(f"\nAnalyzed {frame_analysis['num_frames_analyzed']} frames")
            
            # Print benford analysis results
            print("\nBenford's Law Analysis:")
            benford_analysis = frame_analysis["benford_analysis"]
            print(f"Average Distance: {benford_analysis['avg_distance']:.6f}")
            print(f"Threshold: {benford_analysis['threshold']:.6f}")
            print(f"Flagged Frames: {benford_analysis['flagged_percent']:.1f}%")
            print(f"Result: {benford_analysis['result']}")
            
            # Print DCT analysis results
            print("\nDCT Coefficient Analysis:")
            dct_analysis = frame_analysis["dct_analysis"]
            print(f"Average Score: {dct_analysis['avg_score']:.6f}")
            print(f"Threshold: {dct_analysis['threshold']:.6f}")
            print(f"Flagged Frames: {dct_analysis['flagged_percent']:.1f}%")
            print(f"Result: {dct_analysis['result']}")
            
            # Print AI detection results
            print("\nAI Generation Detection:")
            ai_analysis = frame_analysis["ai_detection"]
            print(f"Average Score: {ai_analysis['avg_score']:.6f}")
            print(f"Threshold: {ai_analysis['threshold']:.6f}")
            print(f"Flagged Frames: {ai_analysis['flagged_percent']:.1f}%")
            print(f"Result: {ai_analysis['result']}")
            
            # Print audio analysis results if available
            if result["audio_analysis"] is not None:
                print("\nAudio Analysis:")
                audio_result = result["audio_analysis"]
                if isinstance(audio_result, dict) and "result" in audio_result:
                    # New format
                    print(f"Result: {audio_result['result']}")
                    if "message" in audio_result:
                        print(f"Details: {audio_result['message']}")
                else:
                    # Old format (tuple)
                    is_fake, distance, _ = audio_result
                    print(f"Result: {'DEEPFAKE DETECTED' if is_fake else 'LIKELY AUTHENTIC'}")
                    print(f"Benford's Law Distance: {distance:.6f}")
            
            # Print frame details (limited to avoid flooding terminal)
            if args.verbose and "detailed_frames" in result:
                print("\nFrame Details (up to 5 frames):")
                for i, frame in enumerate(result["detailed_frames"][:5]):
                    print(f"\nFrame {i+1} (position: {frame['frame_position']}, time: {frame['timestamp']:.2f}s):")
                    print(f"Result: {frame['result']}")
                    
                    if "benford_analysis" in frame:
                        print(f"- Benford: {frame['benford_analysis']['distance']:.6f} ({frame['benford_analysis']['result']})")
                    
                    if "dct_analysis" in frame:
                        print(f"- DCT: {frame['dct_analysis']['score']:.6f} ({frame['dct_analysis']['result']})")
                    
                    if "ai_detection" in frame:
                        print(f"- AI: {frame['ai_detection']['score']:.6f} ({frame['ai_detection']['result']})")
                
                if len(result["detailed_frames"]) > 5:
                    print(f"\n... and {len(result['detailed_frames']) - 5} more frames")
            
            print("\nNote: For videos, at least 40% of frames must be flagged to trigger an alert")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main()) 