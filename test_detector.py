import os
import sys
import numpy as np
import argparse
from deepfake_detector import DeepfakeDetector

def test_detector(media_path, media_type, threshold=0.02, num_frames=10, include_audio=False):
    """
    Test the deepfake detector on a specific media file.
    
    Args:
        media_path (str): Path to the media file.
        media_type (str): Type of media ('image', 'audio', or 'video').
        threshold (float): Detection threshold.
        num_frames (int): Number of frames to analyze (for video).
        include_audio (bool): Whether to include audio analysis (for video).
        
    Returns:
        None
    """
    if not os.path.exists(media_path):
        print(f"Error: File '{media_path}' does not exist.")
        return
        
    print(f"Testing {media_type.capitalize()} Deepfake Detection")
    print(f"File: {media_path}")
    print(f"Threshold: {threshold}")
    
    detector = DeepfakeDetector(threshold=threshold)
    
    try:
        if media_type == "image":
            is_deepfake, distance, observed_freq = detector.detect_image(media_path)
        elif media_type == "audio":
            is_deepfake, distance, observed_freq = detector.detect_audio(media_path)
        elif media_type == "video":
            print(f"Video Analysis Parameters:")
            print(f"- Frames to analyze: {num_frames}")
            print(f"- Include audio: {include_audio}")
            is_deepfake, distance, observed_freq = detector.detect_video(
                media_path, 
                num_frames=num_frames, 
                include_audio=include_audio
            )
        else:
            print(f"Error: Invalid media type '{media_type}'")
            print("Media type must be 'image', 'audio', or 'video'")
            return
            
        print("\nAnalysis Results:")
        print(f"- Classification: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}")
        print(f"- Euclidean Distance: {distance:.6f}")
        
        # Print the comparison of observed vs expected frequencies
        digits = np.arange(1, 10)
        print("\nLeading Digit Distribution:")
        print("Digit | Observed (%) | Expected (%)")
        print("-" * 40)
        for i in range(9):
            print(f"  {digits[i]}   |  {observed_freq[i]*100:8.2f}%  |  {detector.benford_freq[i]*100:8.2f}%")
            
    except Exception as e:
        print(f"Error during analysis: {e}")

def main():
    parser = argparse.ArgumentParser(description='Test the Deepfake Detector')
    parser.add_argument('--file', required=True, help='Path to the media file')
    parser.add_argument('--type', required=True, choices=['image', 'audio', 'video'], 
                        help='Type of media (image, audio, or video)')
    parser.add_argument('--threshold', type=float, default=0.02, 
                        help='Detection threshold (default: 0.02)')
    parser.add_argument('--frames', type=int, default=10, 
                        help='Number of frames to analyze for video (default: 10)')
    parser.add_argument('--include-audio', action='store_true', 
                        help='Include audio analysis for video')
                        
    args = parser.parse_args()
    
    test_detector(
        args.file, 
        args.type, 
        threshold=args.threshold,
        num_frames=args.frames,
        include_audio=args.include_audio
    )

if __name__ == "__main__":
    main() 