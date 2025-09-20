import gradio as gr
import os
from deepfake_detector import DeepfakeDetector

# Create the detector with the updated threshold
detector = DeepfakeDetector(threshold=0.085)

def analyze_image(image_path, threshold=0.085):
    """Analyze a single image for deepfake detection"""
    if image_path is None:
        return "Please upload an image file."
        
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
    import glob
    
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

# Create image analysis interface
image_iface = gr.Interface(
    fn=image_interface,
    inputs=[
        gr.File(label="Upload Image"),
        gr.Slider(minimum=0.01, maximum=0.15, value=0.085, step=0.005, label="Detection Threshold")
    ],
    outputs="text",
    title="Deepfake Detector - Single Image Analysis",
    description="Upload an image to analyze it for potential deepfake manipulation using Benford's Law",
    examples=[
        ["test_images/real_image.jpg", 0.085],
        ["test_images/synthetic_fake.jpg", 0.085],
        ["test_images/filtered_real.jpg", 0.085]
    ],
    article="""
    ## How It Works
    
    This detector applies Benford's Law to analyze image DCT coefficients. Benford's Law describes
    the expected frequency distribution of leading digits in many natural datasets, where digit 1
    appears about 30.1% of the time, digit 2 about 17.6%, and so on.
    """
)

# Create folder analysis interface
folder_iface = gr.Interface(
    fn=folder_interface,
    inputs=[
        gr.Textbox(label="Folder Path", placeholder="/path/to/images"),
        gr.Slider(minimum=0.01, maximum=0.15, value=0.085, step=0.005, label="Detection Threshold")
    ],
    outputs="text",
    title="Deepfake Detector - Folder Analysis",
    description="Enter a folder path to analyze all images in the folder",
    article="""
    ## Limitations
    
    - The effectiveness varies depending on the deepfake generation technique
    - The optimal threshold may vary for different types of images
    - Heavily compressed or previously processed images may show deviations even if authentic
    - This is a statistical approach and should be combined with other methods for higher accuracy
    """
)

# Create the demo with tabbed interface
demo = gr.TabbedInterface(
    [image_iface, folder_iface],
    ["Image Analysis", "Folder Analysis"],
    title="Deepfake Detector using Benford's Law"
)

if __name__ == "__main__":
    demo.launch(share=True) 