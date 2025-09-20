import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from deepfake_detector import DeepfakeDetector

# Create the detector with the updated threshold
detector = DeepfakeDetector(threshold=0.085)

def plot_benford_comparison(observed_freq, benford_freq):
    """
    Create a plot comparing observed frequency distribution with Benford's Law.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    digits = np.arange(1, 10)
    
    bar_width = 0.35
    ax.bar(digits - bar_width/2, observed_freq, bar_width, label='Observed')
    ax.bar(digits + bar_width/2, benford_freq, bar_width, label='Expected (Benford\'s Law)')
    
    ax.set_xlabel('Leading Digit')
    ax.set_ylabel('Frequency')
    ax.set_title('Leading Digit Distribution Comparison')
    ax.set_xticks(digits)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def analyze_image(image_path, threshold=0.085):
    """
    Analyze a single image.
    
    Args:
        image_path: Path to the image file
        threshold: Detection threshold
        
    Returns:
        tuple: (result text, detection result, comparison plot)
    """
    # Set threshold
    detector.threshold = threshold
    
    # Detect deepfake
    is_deepfake, distance, observed_freq = detector.detect_image(image_path)
    
    # Create comparison plot
    fig = plot_benford_comparison(observed_freq, detector.benford_freq)
    
    # Generate result message
    result = f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n"
    result += f"File: {os.path.basename(image_path)}\n"
    
    return result, "Deepfake" if is_deepfake else "Authentic", fig

def analyze_uploaded_image(image_file, threshold):
    """
    Process image file upload and detect if it's a deepfake.
    """
    if image_file is None:
        return "Please upload an image file.", "Not analyzed", None
        
    return analyze_image(image_file.name, threshold)

def analyze_folder(folder_path, threshold):
    """
    Analyze all images in a folder.
    
    Args:
        folder_path: Path to the folder
        threshold: Detection threshold
        
    Returns:
        tuple: (result summary, html table of results, latest plot)
    """
    if not os.path.isdir(folder_path):
        return "Invalid folder path.", None, None
    
    # Set threshold
    detector.threshold = threshold
    
    # Get all image files in the folder
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    if not image_files:
        return f"No image files found in {folder_path}", None, None
    
    # Create results list
    results = []
    latest_plot = None
    
    # Process each image
    for img_path in image_files:
        try:
            # Detect deepfake
            is_deepfake, distance, observed_freq = detector.detect_image(img_path)
            
            # Create comparison plot for the last image
            latest_plot = plot_benford_comparison(observed_freq, detector.benford_freq)
            
            # Add to results
            results.append({
                "File": os.path.basename(img_path),
                "Result": "Deepfake" if is_deepfake else "Authentic",
                "Distance": f"{distance:.6f}",
                "Threshold": f"{threshold:.6f}"
            })
        except Exception as e:
            results.append({
                "File": os.path.basename(img_path),
                "Result": "Error",
                "Distance": "N/A",
                "Threshold": f"{threshold:.6f}",
                "Error": str(e)
            })
    
    # Create summary
    total = len(results)
    deepfakes = sum(1 for r in results if r["Result"] == "Deepfake")
    authentic = sum(1 for r in results if r["Result"] == "Authentic")
    errors = sum(1 for r in results if r["Result"] == "Error")
    
    summary = f"Analysis Complete:\n"
    summary += f"Total Files: {total}\n"
    summary += f"Deepfakes Detected: {deepfakes}\n"
    summary += f"Authentic: {authentic}\n"
    
    if errors > 0:
        summary += f"Errors: {errors}\n"
    
    # Create HTML table instead of DataFrame
    table_html = "<table><tr><th>File</th><th>Result</th><th>Distance</th><th>Threshold</th></tr>"
    for r in results:
        table_html += f"<tr><td>{r['File']}</td><td>{r['Result']}</td><td>{r['Distance']}</td><td>{r['Threshold']}</td></tr>"
    table_html += "</table>"
    
    return summary, table_html, latest_plot

def process_folder_path(folder_path, threshold):
    """
    Process the folder path string and run analysis.
    """
    # Handle potential quotes in the path
    folder_path = folder_path.strip().strip('"\'')
    
    if not folder_path:
        return "Please enter a valid folder path.", None, None
    
    if not os.path.exists(folder_path):
        return f"Folder not found: {folder_path}", None, None
    
    return analyze_folder(folder_path, threshold)

# Create Gradio interface with tabs for single image and folder analysis
with gr.Blocks(title="Deepfake Detector - Image & Folder Analysis") as app:
    gr.Markdown("""
    # Deepfake Detector using Benford's Law
    
    This application analyzes images to detect potential deepfakes using Benford's Law.
    You can analyze a single image or an entire folder of images.
    """)
    
    with gr.Tabs():
        with gr.TabItem("Single Image Analysis"):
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
                    image_analyze_btn = gr.Button("Analyze Image")
                
                with gr.Column():
                    image_result = gr.Textbox(label="Analysis Result", lines=6)
                    image_classification = gr.Label(label="Classification")
                    image_plot = gr.Plot(label="Benford's Law Comparison")
        
        with gr.TabItem("Folder Analysis"):
            with gr.Row():
                with gr.Column():
                    folder_path = gr.Textbox(label="Folder Path (absolute path to folder containing images)", 
                                            placeholder="/path/to/images")
                    folder_threshold = gr.Slider(
                        minimum=0.01, 
                        maximum=0.15, 
                        value=0.085, 
                        step=0.005, 
                        label="Detection Threshold"
                    )
                    folder_analyze_btn = gr.Button("Analyze Folder")
                
                with gr.Column():
                    folder_summary = gr.Textbox(label="Analysis Summary", lines=6)
                    folder_results = gr.HTML(label="Detailed Results")
                    folder_plot = gr.Plot(label="Last Image Benford's Law Comparison")
    
    # Set up button click events
    image_analyze_btn.click(
        analyze_uploaded_image, 
        inputs=[image_input, image_threshold], 
        outputs=[image_result, image_classification, image_plot]
    )
    
    folder_analyze_btn.click(
        process_folder_path, 
        inputs=[folder_path, folder_threshold], 
        outputs=[folder_summary, folder_results, folder_plot]
    )
    
    # Add information tab with explanation
    with gr.Accordion("About This Detector", open=False):
        gr.Markdown("""
        ## How It Works
        
        This detector applies Benford's Law to analyze the statistical properties of images. Benford's Law describes
        the expected frequency distribution of leading digits in many natural datasets:
        
        - Digit 1 should appear about 30.1% of the time
        - Digit 2 should appear about 17.6% of the time
        - And so on, with higher digits appearing less frequently
        
        For image analysis, we:
        1. Transform the image using DCT (Discrete Cosine Transform)
        2. Extract leading digits from the DCT coefficients
        3. Compare the observed distribution to Benford's expected distribution
        4. Calculate the Euclidean distance between these distributions
        5. If the distance exceeds the threshold, the image is flagged as a potential deepfake
        
        ## Usage
        
        - **Single Image Analysis**: Upload an individual image to check if it's authentic or a deepfake
        - **Folder Analysis**: Enter the path to a folder containing multiple images to batch analyze all of them
        
        ## Limitations
        
        - The effectiveness varies depending on the deepfake generation technique
        - The optimal threshold may vary for different types of images
        - Heavily compressed or previously processed images may show deviations even if authentic
        - This is a statistical approach and should be combined with other methods for higher accuracy
        
        ## Default Threshold
        
        The default threshold is set to 0.085 based on testing. You may need to adjust this value for your specific images.
        """)

if __name__ == "__main__":
    app.launch() 