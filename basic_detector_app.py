import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from deepfake_detector import DeepfakeDetector

# Create the detector with the updated threshold
detector = DeepfakeDetector(threshold=0.085)

def analyze_image(image_path, threshold=0.085):
    """Analyze a single image for deepfake detection"""
    if image_path is None:
        return "Please upload an image file.", None
        
    # Set threshold
    detector.threshold = threshold
    
    # Detect deepfake
    is_deepfake, distance, observed_freq = detector.detect_image(image_path)
    
    # Generate result message
    result = f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n"
    result += f"File: {os.path.basename(image_path)}\n\n"
    
    # Add digit distribution info
    result += "Leading Digit Distribution:\n"
    result += "Digit | Observed (%) | Expected (%)\n"
    result += "----------------------------------------\n"
    
    for i in range(9):
        digit = i + 1
        result += f"  {digit}   |  {observed_freq[i]*100:8.2f}%  |  {detector.benford_freq[i]*100:8.2f}%\n"
    
    return result

def analyze_folder(folder_path, threshold=0.085):
    """Analyze all images in a folder for deepfake detection"""
    if not folder_path:
        return "Please enter a valid folder path."
        
    folder_path = folder_path.strip().strip('"\'')
    if not os.path.exists(folder_path):
        return f"Folder not found: {folder_path}"
    
    if not os.path.isdir(folder_path):
        return f"Not a directory: {folder_path}"
    
    # Set threshold
    detector.threshold = threshold
    
    # Get all image files in the folder
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    if not image_files:
        return f"No image files found in {folder_path}"
    
    # Create results
    results = []
    
    # Process each image
    for img_path in image_files:
        try:
            # Detect deepfake
            is_deepfake, distance, observed_freq = detector.detect_image(img_path)
            
            # Add to results
            results.append({
                "file": os.path.basename(img_path),
                "result": "Deepfake" if is_deepfake else "Authentic",
                "distance": distance,
                "threshold": threshold
            })
        except Exception as e:
            results.append({
                "file": os.path.basename(img_path),
                "result": "Error",
                "distance": 0,
                "threshold": threshold,
                "error": str(e)
            })
    
    # Create summary
    total = len(results)
    deepfakes = sum(1 for r in results if r["result"] == "Deepfake")
    authentic = sum(1 for r in results if r["result"] == "Authentic")
    errors = sum(1 for r in results if r["result"] == "Error")
    
    summary = f"Analysis Complete\n\n"
    summary += f"Total Files: {total}\n"
    summary += f"Deepfakes Detected: {deepfakes}\n"
    summary += f"Authentic: {authentic}\n"
    
    if errors > 0:
        summary += f"Errors: {errors}\n"
    
    # Add result table
    summary += "\nDetailed Results:\n"
    summary += "File | Result | Distance | Threshold\n"
    summary += "----------------------------------------\n"
    
    for r in results:
        if r["result"] == "Error":
            summary += f"{r['file']} | {r['result']} | N/A | {r['threshold']:.6f}\n"
        else:
            summary += f"{r['file']} | {r['result']} | {r['distance']:.6f} | {r['threshold']:.6f}\n"
    
    return summary

# Define the interface functions
def image_interface(image, threshold):
    """Handle the image upload interface"""
    if image is None:
        return "Please upload an image file."
    return analyze_image(image.name, threshold)

def folder_interface(folder_path, threshold):
    """Handle the folder path interface"""
    return analyze_folder(folder_path, threshold)

# Create the Gradio interface
with gr.Blocks(title="Deepfake Detector") as app:
    gr.Markdown("# Deepfake Detector using Benford's Law")
    
    with gr.Tab("Single Image Analysis"):
        with gr.Row():
            with gr.Column():
                image_input = gr.File(label="Upload Image")
                image_threshold = gr.Slider(
                    minimum=0.01, 
                    maximum=0.15, 
                    value=0.085, 
                    step=0.005, 
                    label="Detection Threshold"
                )
                image_button = gr.Button("Analyze Image")
            
            with gr.Column():
                image_output = gr.Textbox(label="Analysis Result", lines=20)
        
        image_button.click(
            image_interface,
            inputs=[image_input, image_threshold],
            outputs=image_output
        )
    
    with gr.Tab("Folder Analysis"):
        with gr.Row():
            with gr.Column():
                folder_input = gr.Textbox(
                    label="Folder Path", 
                    placeholder="/path/to/images"
                )
                folder_threshold = gr.Slider(
                    minimum=0.01, 
                    maximum=0.15, 
                    value=0.085, 
                    step=0.005, 
                    label="Detection Threshold"
                )
                folder_button = gr.Button("Analyze Folder")
            
            with gr.Column():
                folder_output = gr.Textbox(label="Analysis Results", lines=20)
        
        folder_button.click(
            folder_interface,
            inputs=[folder_input, folder_threshold],
            outputs=folder_output
        )
    
    gr.Markdown("""
    ## About This Detector
    
    This tool uses Benford's Law to analyze image DCT coefficients for detecting potential deepfakes.
    The threshold value determines the sensitivity of detection - higher values mean fewer false positives.
    
    Based on our testing, the optimal threshold is around 0.085.
    """)

if __name__ == "__main__":
    # Launch without sharing to avoid network issues
    app.launch(share=False) 