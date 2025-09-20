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

def analyze_media(file, media_type, threshold, num_frames=10, include_audio=False):
    """
    Analyze media file for deepfake detection.
    
    Args:
        file: File object (image, audio, or video)
        media_type: Type of media ("image", "audio", or "video")
        threshold: Detection threshold
        num_frames: Number of frames to analyze (for video)
        include_audio: Whether to include audio analysis (for video)
        
    Returns:
        tuple: (result text, comparison plot)
    """
    if file is None:
        return f"Please upload a {media_type} file.", None
    
    # Set threshold
    detector.threshold = threshold
    
    # Check if audio analysis is possible for video
    if media_type == "video" and include_audio and not MOVIEPY_AVAILABLE:
        include_audio = False
        warning_msg = "Warning: Audio analysis is disabled because moviepy is not available.\n\n"
    else:
        warning_msg = ""
    
    # Detect deepfake based on media type
    if media_type == "image":
        is_deepfake, distance, observed_freq = detector.detect_image(file.name)
    elif media_type == "audio":
        is_deepfake, distance, observed_freq = detector.detect_audio(file.name)
    elif media_type == "video":
        is_deepfake, distance, observed_freq = detector.detect_video(
            file.name, 
            num_frames=num_frames, 
            include_audio=include_audio
        )
    else:
        return "Invalid media type. Must be 'image', 'audio', or 'video'.", None
    
    # Create comparison plot
    fig = plot_benford_comparison(observed_freq, detector.benford_freq)
    
    # Generate result message
    result = warning_msg
    result += f"Result: {'DEEPFAKE DETECTED' if is_deepfake else 'LIKELY AUTHENTIC'}\n"
    result += f"Euclidean Distance: {distance:.6f}\n"
    result += f"Threshold: {threshold:.6f}\n"
    
    if media_type == "video":
        result += f"Frames Analyzed: {num_frames}\n"
        result += f"Audio Analysis: {'Included' if include_audio else 'Not Included'}\n"
    
    result += "\nNote: This is a preliminary assessment based on Benford's Law analysis of DCT coefficients."
    
    return result, fig

# Create a simpler Gradio interface
with gr.Blocks(title="Deepfake Detector using Benford's Law") as app:
    gr.Markdown("""
    # Deepfake Detector using Benford's Law
    
    This application analyzes images, audio, and video to detect potential deepfakes using Benford's Law.
    The detection is based on the principle that natural media follows Benford's Law distribution
    in DCT coefficients, while manipulated media often shows deviations.
    
    **Note:** The default threshold (0.085) is preliminary and may need adjustment based on testing.
    """)
    
    # Display warning if moviepy is not available
    if not MOVIEPY_AVAILABLE:
        gr.Markdown("""
        ⚠️ **Warning:** The moviepy module is not available. Video audio analysis functionality is disabled.
        """)
    
    # Common inputs
    with gr.Row():
        with gr.Column():
            media_file = gr.File(label="Upload Media File")
            media_type = gr.Dropdown(
                choices=["image", "audio", "video"],
                value="image",
                label="Media Type"
            )
            threshold = gr.Slider(
                minimum=0.01, 
                maximum=0.15, 
                value=0.085, 
                step=0.005, 
                label="Detection Threshold"
            )
            
            # Video-specific inputs (only shown when video is selected)
            video_frames = gr.Slider(
                minimum=5, 
                maximum=50, 
                value=10, 
                step=1, 
                label="Number of Frames to Analyze",
                visible=False
            )
            include_audio = gr.Checkbox(
                label="Include Audio Analysis", 
                value=False,
                interactive=MOVIEPY_AVAILABLE,
                visible=False
            )
            
            analyze_btn = gr.Button("Analyze")
        
        with gr.Column():
            result_text = gr.Textbox(label="Analysis Result")
            result_plot = gr.Plot(label="Benford's Law Comparison")
    
    # Show/hide video-specific inputs based on media type
    def update_visibility(media_type):
        return {
            video_frames: media_type == "video",
            include_audio: media_type == "video"
        }
    
    media_type.change(update_visibility, inputs=[media_type], outputs=[video_frames, include_audio])
    
    # Set up analyze button click event
    analyze_btn.click(
        analyze_media, 
        inputs=[media_file, media_type, threshold, video_frames, include_audio], 
        outputs=[result_text, result_plot]
    )
    
    # Add information about the detector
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