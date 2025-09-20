import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import os
import tempfile
from deepfake_detector import DeepfakeDetector, MOVIEPY_AVAILABLE

# Create the detector with default threshold
detector = DeepfakeDetector(threshold=0.085)

def plot_benford_comparison(observed_freq, benford_freq):
    """
    Create a plot comparing observed frequency distribution with Benford's Law.
    
    Args:
        observed_freq (numpy.ndarray): Observed frequency distribution.
        benford_freq (numpy.ndarray): Expected Benford's Law distribution.
        
    Returns:
        matplotlib.figure.Figure: Figure with the comparison plot.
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

def detect_image(image_file, threshold):
    """
    Process image file upload and detect if it's a deepfake.
    
    Args:
        image_file (tempfile.NamedTemporaryFile): Uploaded image file.
        threshold (float): Detection threshold.
        
    Returns:
        tuple: (result message, comparison plot)
    """
    if image_file is None:
        return "Please upload an image file.", None
        
    # Set threshold
    detector.threshold = threshold
    
    # Detect deepfake
    is_deepfake, distance, observed_freq = detector.detect_image(image_file.name)
    
    # Create comparison plot
    fig = plot_benford_comparison(observed_freq, detector.benford_freq)
    
    # Generate result message
    result = f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n\n"
    result += "Note: This is a preliminary assessment based on Benford's Law analysis of DCT coefficients."
    
    return result, fig

def detect_audio(audio_file, threshold):
    """
    Process audio file upload and detect if it's a deepfake.
    
    Args:
        audio_file (tempfile.NamedTemporaryFile): Uploaded audio file.
        threshold (float): Detection threshold.
        
    Returns:
        tuple: (result message, comparison plot)
    """
    if audio_file is None:
        return "Please upload an audio file.", None
        
    # Set threshold
    detector.threshold = threshold
    
    # Detect deepfake
    is_deepfake, distance, observed_freq = detector.detect_audio(audio_file.name)
    
    # Create comparison plot
    fig = plot_benford_comparison(observed_freq, detector.benford_freq)
    
    # Generate result message
    result = f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n\n"
    result += "Note: This is a preliminary assessment based on Benford's Law analysis of DCT coefficients."
    
    return result, fig

def detect_video(video_file, threshold, num_frames, include_audio):
    """
    Process video file upload and detect if it's a deepfake.
    
    Args:
        video_file (tempfile.NamedTemporaryFile): Uploaded video file.
        threshold (float): Detection threshold.
        num_frames (int): Number of frames to analyze.
        include_audio (bool): Whether to include audio analysis.
        
    Returns:
        tuple: (result message, comparison plot)
    """
    if video_file is None:
        return "Please upload a video file.", None
        
    # Set threshold
    detector.threshold = threshold
    
    # Check if audio analysis is possible
    if include_audio and not MOVIEPY_AVAILABLE:
        include_audio = False
        warning_msg = "Warning: Audio analysis is disabled because moviepy is not available.\n\n"
    else:
        warning_msg = ""
    
    # Detect deepfake
    is_deepfake, distance, observed_freq = detector.detect_video(
        video_file.name, 
        num_frames=num_frames, 
        include_audio=include_audio
    )
    
    # Create comparison plot
    fig = plot_benford_comparison(observed_freq, detector.benford_freq)
    
    # Generate result message
    result = warning_msg
    result += f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n"
    result += f"Frames Analyzed: {num_frames}\n"
    result += f"Audio Analysis: {'Included' if include_audio else 'Not Included'}\n\n"
    result += "Note: This is a preliminary assessment based on Benford's Law analysis of DCT coefficients."
    
    return result, fig

# Create Gradio interface with tabs for different media types
with gr.Blocks(title="Deepfake Detector using Benford's Law") as app:
    gr.Markdown("""
    # Deepfake Detector using Benford's Law
    
    This application analyzes images, audio, and video to detect potential deepfakes using Benford's Law.
    The detection is based on the principle that natural media tends to follow Benford's Law distribution
    in their DCT coefficients, while artificially manipulated media often shows deviations from this distribution.
    
    **Note:** The accuracy of detection depends on the threshold setting. The default value (0.085) is preliminary
    and may need adjustment for different types of media and deepfake generation techniques.
    """)
    
    # Display warning if moviepy is not available
    if not MOVIEPY_AVAILABLE:
        gr.Markdown("""
        ⚠️ **Warning:** The moviepy module is not available. Video audio analysis functionality is disabled.
        Only video frame analysis will be performed.
        """)
    
    with gr.Tabs():
        with gr.TabItem("Image Analysis"):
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
                    image_result = gr.Textbox(label="Analysis Result")
                    image_plot = gr.Plot(label="Benford's Law Comparison")
        
        with gr.TabItem("Audio Analysis"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.File(label="Upload Audio")
                    audio_threshold = gr.Slider(
                        minimum=0.01, 
                        maximum=0.15, 
                        value=0.085, 
                        step=0.005, 
                        label="Detection Threshold"
                    )
                    audio_analyze_btn = gr.Button("Analyze Audio")
                
                with gr.Column():
                    audio_result = gr.Textbox(label="Analysis Result")
                    audio_plot = gr.Plot(label="Benford's Law Comparison")
        
        with gr.TabItem("Video Analysis"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.File(label="Upload Video")
                    video_threshold = gr.Slider(
                        minimum=0.01, 
                        maximum=0.15, 
                        value=0.085, 
                        step=0.005, 
                        label="Detection Threshold"
                    )
                    video_frames = gr.Slider(
                        minimum=5, 
                        maximum=50, 
                        value=10, 
                        step=1, 
                        label="Number of Frames to Analyze"
                    )
                    include_audio = gr.Checkbox(
                        label="Include Audio Analysis", 
                        value=False,
                        interactive=MOVIEPY_AVAILABLE
                    )
                    if not MOVIEPY_AVAILABLE:
                        gr.Markdown("⚠️ Audio analysis is disabled because moviepy is not available.")
                    video_analyze_btn = gr.Button("Analyze Video")
                
                with gr.Column():
                    video_result = gr.Textbox(label="Analysis Result")
                    video_plot = gr.Plot(label="Benford's Law Comparison")
    
    # Set up button click events
    image_analyze_btn.click(
        detect_image, 
        inputs=[image_input, image_threshold], 
        outputs=[image_result, image_plot]
    )
    
    audio_analyze_btn.click(
        detect_audio, 
        inputs=[audio_input, audio_threshold], 
        outputs=[audio_result, audio_plot]
    )
    
    video_analyze_btn.click(
        detect_video, 
        inputs=[video_input, video_threshold, video_frames, include_audio], 
        outputs=[video_result, video_plot]
    )
    
    # Add information tab with explanation
    with gr.Accordion("About This Detector", open=False):
        gr.Markdown("""
        ## How It Works
        
        This detector applies Benford's Law to analyze the statistical properties of digital media. Benford's Law describes
        the expected frequency distribution of leading digits in many natural datasets:
        
        - Digit 1 should appear about 30.1% of the time
        - Digit 2 should appear about 17.6% of the time
        - And so on, with higher digits appearing less frequently
        
        For media analysis, we:
        1. Transform the media using DCT (Discrete Cosine Transform)
        2. Extract leading digits from the DCT coefficients
        3. Compare the observed distribution to Benford's expected distribution
        4. Calculate the Euclidean distance between these distributions
        5. If the distance exceeds the threshold, the media is flagged as a potential deepfake
        
        ## Limitations
        
        - The effectiveness varies depending on the deepfake generation technique
        - The optimal threshold may vary for different types of media
        - Heavily compressed or previously processed media may show deviations even if authentic
        - This is a statistical approach and should be combined with other methods for higher accuracy
        
        ## References
        
        - "Deepfake Detection using Benford's Law and Distribution Variance Statistic" (IRJET Vol 08 Issue 10, Oct 2021)
        """)

if __name__ == "__main__":
    app.launch(share=True) 