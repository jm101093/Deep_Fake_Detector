import os
import glob
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from deepfake_detector import DeepfakeDetector
import cv2
import imghdr
import threading
from PIL import Image, ImageTk

class DeepfakeDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Deepfake Detector")
        self.root.geometry("900x800")
        
        # Create the detector with all thresholds
        self.detector = DeepfakeDetector(threshold=0.048, dct_threshold=0.16, png_threshold=0.155, ai_threshold=0.25)
        
        # Create main frame
        main_frame = ttk.Frame(root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create tabs
        tab_control = ttk.Notebook(main_frame)
        
        # Tab 1: Image Analysis
        self.image_tab = ttk.Frame(tab_control)
        tab_control.add(self.image_tab, text="Image Analysis")
        
        # Tab 2: Video Analysis
        self.video_tab = ttk.Frame(tab_control)
        tab_control.add(self.video_tab, text="Video Analysis")
        
        # Tab 3: Folder Analysis
        self.folder_tab = ttk.Frame(tab_control)
        tab_control.add(self.folder_tab, text="Folder Analysis")
        
        tab_control.pack(expand=True, fill=tk.BOTH)
        
        # Set up the image analysis tab
        self.setup_image_tab()
        
        # Set up the video analysis tab
        self.setup_video_tab()
        
        # Set up the folder analysis tab
        self.setup_folder_tab()
        
        # For video playback
        self.video_capture = None
        self.is_playing = False
        self.current_frame = None
        self.current_video_image = None
    
    def setup_image_tab(self):
        # File selection
        file_frame = ttk.Frame(self.image_tab, padding="10")
        file_frame.pack(fill=tk.X)
        
        ttk.Label(file_frame, text="Image File:").grid(row=0, column=0, sticky=tk.W)
        
        self.image_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.image_path_var, width=50).grid(row=0, column=1, padx=5)
        
        ttk.Button(file_frame, text="Browse...", command=self.browse_image).grid(row=0, column=2)
        
        # Thresholds frame
        thresholds_frame = ttk.LabelFrame(self.image_tab, text="Detection Thresholds", padding="10")
        thresholds_frame.pack(fill=tk.X)
        
        # Benford's Law threshold setting
        benford_frame = ttk.Frame(thresholds_frame, padding="5")
        benford_frame.pack(fill=tk.X)
        
        ttk.Label(benford_frame, text="Benford's Law Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.image_threshold_var = tk.DoubleVar(value=0.048)
        threshold_scale = ttk.Scale(
            benford_frame, 
            from_=0.01, 
            to=0.15, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.image_threshold_var,
            command=self.update_image_threshold_label
        )
        threshold_scale.grid(row=0, column=1, padx=5)
        
        self.threshold_label = ttk.Label(benford_frame, text="0.048")
        self.threshold_label.grid(row=0, column=2)
        
        # DCT Spectrum threshold setting
        dct_frame = ttk.Frame(thresholds_frame, padding="5")
        dct_frame.pack(fill=tk.X)
        
        ttk.Label(dct_frame, text="DCT Spectrum Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.image_dct_threshold_var = tk.DoubleVar(value=0.16)
        dct_threshold_scale = ttk.Scale(
            dct_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.image_dct_threshold_var,
            command=self.update_image_dct_threshold_label
        )
        dct_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.dct_threshold_label = ttk.Label(dct_frame, text="0.16")
        self.dct_threshold_label.grid(row=0, column=2)
        
        # PNG Spectrum threshold setting
        png_frame = ttk.Frame(thresholds_frame, padding="5")
        png_frame.pack(fill=tk.X)
        
        ttk.Label(png_frame, text="PNG Analysis Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.image_png_threshold_var = tk.DoubleVar(value=0.155)
        png_threshold_scale = ttk.Scale(
            png_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.image_png_threshold_var,
            command=self.update_image_png_threshold_label
        )
        png_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.png_threshold_label = ttk.Label(png_frame, text="0.155")
        self.png_threshold_label.grid(row=0, column=2)
        
        # AI Detection threshold setting
        ai_frame = ttk.Frame(thresholds_frame, padding="5")
        ai_frame.pack(fill=tk.X)
        
        ttk.Label(ai_frame, text="AI Detection Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.image_ai_threshold_var = tk.DoubleVar(value=0.25)
        ai_threshold_scale = ttk.Scale(
            ai_frame, 
            from_=0.05, 
            to=0.40, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.image_ai_threshold_var,
            command=self.update_image_ai_threshold_label
        )
        ai_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.ai_threshold_label = ttk.Label(ai_frame, text="0.25")
        self.ai_threshold_label.grid(row=0, column=2)
        
        # Analyze button
        ttk.Button(
            self.image_tab, 
            text="Analyze Image", 
            command=self.analyze_image
        ).pack(pady=10)
        
        # Prominent result display
        result_frame = ttk.Frame(self.image_tab, padding="10")
        result_frame.pack(fill=tk.X)
        
        self.result_label = ttk.Label(
            result_frame, 
            text="", 
            font=("Arial", 16, "bold")
        )
        self.result_label.pack(pady=5)
        
        # Results area
        results_notebook = ttk.Notebook(self.image_tab)
        results_notebook.pack(fill=tk.X, expand=False, padx=10, pady=5)
        
        # Tab for Benford's Law results
        benford_tab = ttk.Frame(results_notebook)
        results_notebook.add(benford_tab, text="Benford's Law Analysis")
        
        self.benford_result_text = scrolledtext.ScrolledText(benford_tab, height=8)
        self.benford_result_text.pack(fill=tk.X, expand=True)
        
        # Tab for DCT Spectrum results
        dct_tab = ttk.Frame(results_notebook)
        results_notebook.add(dct_tab, text="DCT Spectrum Analysis")
        
        self.dct_result_text = scrolledtext.ScrolledText(dct_tab, height=8)
        self.dct_result_text.pack(fill=tk.X, expand=True)
        
        # Tab for AI Detection results
        ai_tab = ttk.Frame(results_notebook)
        results_notebook.add(ai_tab, text="AI Generation Detection")
        
        self.ai_result_text = scrolledtext.ScrolledText(ai_tab, height=8)
        self.ai_result_text.pack(fill=tk.X, expand=True)
        
        # Graphs area
        self.graphs_notebook = ttk.Notebook(self.image_tab)
        self.graphs_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Tab for Benford's Law graph
        self.benford_graph_frame = ttk.Frame(self.graphs_notebook)
        self.graphs_notebook.add(self.benford_graph_frame, text="Benford's Law Distribution")
        
        # Tab for DCT Spectrum graph
        self.dct_graph_frame = ttk.Frame(self.graphs_notebook)
        self.graphs_notebook.add(self.dct_graph_frame, text="DCT Coefficient Distribution")
        
        # Figures will be placed in their frames when we have results
        self.benford_figure_canvas = None
        self.dct_figure_canvas = None
    
    def setup_video_tab(self):
        # File selection
        file_frame = ttk.Frame(self.video_tab, padding="10")
        file_frame.pack(fill=tk.X)
        
        ttk.Label(file_frame, text="Video File:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.video_path_var, width=50).grid(row=0, column=1, padx=5)
        
        ttk.Button(file_frame, text="Browse...", command=self.browse_video).grid(row=0, column=2)
        
        # Video analysis options frame
        options_frame = ttk.LabelFrame(self.video_tab, text="Analysis Options", padding="10")
        options_frame.pack(fill=tk.X)
        
        # Number of frames to analyze
        frames_frame = ttk.Frame(options_frame, padding="5")
        frames_frame.pack(fill=tk.X)
        
        ttk.Label(frames_frame, text="Frames to Analyze:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_frames_var = tk.IntVar(value=10)
        frames_spinbox = ttk.Spinbox(
            frames_frame,
            from_=5,
            to=100,
            textvariable=self.video_frames_var,
            width=5
        )
        frames_spinbox.grid(row=0, column=1, padx=5)
        
        # Include audio analysis option
        self.include_audio_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frames_frame, 
            text="Include Audio Analysis", 
            variable=self.include_audio_var
        ).grid(row=0, column=2, padx=20)
        
        # Thresholds frame
        thresholds_frame = ttk.LabelFrame(self.video_tab, text="Detection Thresholds", padding="10")
        thresholds_frame.pack(fill=tk.X)
        
        # Benford's Law threshold setting
        benford_frame = ttk.Frame(thresholds_frame, padding="5")
        benford_frame.pack(fill=tk.X)
        
        ttk.Label(benford_frame, text="Benford's Law Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_threshold_var = tk.DoubleVar(value=0.048)
        threshold_scale = ttk.Scale(
            benford_frame, 
            from_=0.01, 
            to=0.15, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.video_threshold_var,
            command=self.update_video_threshold_label
        )
        threshold_scale.grid(row=0, column=1, padx=5)
        
        self.video_threshold_label = ttk.Label(benford_frame, text="0.048")
        self.video_threshold_label.grid(row=0, column=2)
        
        # DCT Spectrum threshold setting
        dct_frame = ttk.Frame(thresholds_frame, padding="5")
        dct_frame.pack(fill=tk.X)
        
        ttk.Label(dct_frame, text="DCT Spectrum Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_dct_threshold_var = tk.DoubleVar(value=0.16)
        dct_threshold_scale = ttk.Scale(
            dct_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.video_dct_threshold_var,
            command=self.update_video_dct_threshold_label
        )
        dct_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.video_dct_threshold_label = ttk.Label(dct_frame, text="0.16")
        self.video_dct_threshold_label.grid(row=0, column=2)
        
        # PNG Spectrum threshold setting
        png_frame = ttk.Frame(thresholds_frame, padding="5")
        png_frame.pack(fill=tk.X)
        
        ttk.Label(png_frame, text="PNG Analysis Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_png_threshold_var = tk.DoubleVar(value=0.155)
        png_threshold_scale = ttk.Scale(
            png_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.video_png_threshold_var,
            command=self.update_video_png_threshold_label
        )
        png_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.video_png_threshold_label = ttk.Label(png_frame, text="0.155")
        self.video_png_threshold_label.grid(row=0, column=2)
        
        # AI Detection threshold setting
        ai_frame = ttk.Frame(thresholds_frame, padding="5")
        ai_frame.pack(fill=tk.X)
        
        ttk.Label(ai_frame, text="AI Detection Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.video_ai_threshold_var = tk.DoubleVar(value=0.25)
        ai_threshold_scale = ttk.Scale(
            ai_frame, 
            from_=0.05, 
            to=0.40, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.video_ai_threshold_var,
            command=self.update_video_ai_threshold_label
        )
        ai_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.video_ai_threshold_label = ttk.Label(ai_frame, text="0.25")
        self.video_ai_threshold_label.grid(row=0, column=2)
        
        # Frame percentage threshold setting
        frame_pct_frame = ttk.Frame(thresholds_frame, padding="5")
        frame_pct_frame.pack(fill=tk.X)
        
        ttk.Label(frame_pct_frame, text="Minimum Frame Percentage:").grid(row=0, column=0, sticky=tk.W)
        
        self.frame_pct_threshold_var = tk.DoubleVar(value=40)
        frame_pct_scale = ttk.Scale(
            frame_pct_frame, 
            from_=10, 
            to=80, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.frame_pct_threshold_var,
            command=self.update_frame_pct_threshold_label
        )
        frame_pct_scale.grid(row=0, column=1, padx=5)
        
        self.frame_pct_threshold_label = ttk.Label(frame_pct_frame, text="40%")
        self.frame_pct_threshold_label.grid(row=0, column=2)
        
        # Analyze button
        button_frame = ttk.Frame(self.video_tab, padding="10")
        button_frame.pack(fill=tk.X)
        
        ttk.Button(
            button_frame, 
            text="Analyze Video", 
            command=self.analyze_video
        ).pack(side=tk.LEFT, padx=5)
        
        # Progress bar
        self.video_progress_var = tk.DoubleVar()
        self.video_progress_bar = ttk.Progressbar(
            button_frame, 
            orient="horizontal", 
            length=500, 
            mode="determinate",
            variable=self.video_progress_var
        )
        self.video_progress_bar.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # Main result display
        result_frame = ttk.Frame(self.video_tab, padding="10")
        result_frame.pack(fill=tk.X)
        
        self.video_result_label = ttk.Label(
            result_frame, 
            text="", 
            font=("Arial", 16, "bold")
        )
        self.video_result_label.pack(pady=5)
        
        # Results notebook
        results_notebook = ttk.Notebook(self.video_tab)
        results_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Summary tab
        summary_tab = ttk.Frame(results_notebook)
        results_notebook.add(summary_tab, text="Summary")
        
        self.video_summary_text = scrolledtext.ScrolledText(summary_tab)
        self.video_summary_text.pack(fill=tk.BOTH, expand=True)
        
        # Frame details tab
        frames_tab = ttk.Frame(results_notebook)
        results_notebook.add(frames_tab, text="Frame Details")
        
        self.frames_result_text = scrolledtext.ScrolledText(frames_tab)
        self.frames_result_text.pack(fill=tk.BOTH, expand=True)
        
        # Audio analysis tab
        audio_tab = ttk.Frame(results_notebook)
        results_notebook.add(audio_tab, text="Audio Analysis")
        
        self.audio_result_text = scrolledtext.ScrolledText(audio_tab)
        self.audio_result_text.pack(fill=tk.BOTH, expand=True)
        
        # Video preview frame
        preview_frame = ttk.LabelFrame(self.video_tab, text="Video Preview", padding="10")
        preview_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.video_canvas = tk.Canvas(preview_frame, width=400, height=225, bg="black")
        self.video_canvas.pack(pady=10)
        
        # Frame navigation controls
        controls_frame = ttk.Frame(preview_frame, padding="5")
        controls_frame.pack(fill=tk.X)
        
        ttk.Button(controls_frame, text="◀◀", width=3, command=self.prev_keyframe).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame, text="◀", width=3, command=self.prev_frame).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame, text="▶", width=3, command=self.next_frame).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame, text="▶▶", width=3, command=self.next_keyframe).pack(side=tk.LEFT, padx=2)
        
        self.frame_position_label = ttk.Label(controls_frame, text="Frame: 0/0")
        self.frame_position_label.pack(side=tk.LEFT, padx=10)
        
        self.frame_time_label = ttk.Label(controls_frame, text="Time: 0:00.000")
        self.frame_time_label.pack(side=tk.LEFT, padx=10)
        
        # Frame analysis results
        self.frame_result_label = ttk.Label(controls_frame, text="")
        self.frame_result_label.pack(side=tk.RIGHT, padx=10)
    
    def setup_folder_tab(self):
        # Folder selection
        folder_frame = ttk.Frame(self.folder_tab, padding="10")
        folder_frame.pack(fill=tk.X)
        
        ttk.Label(folder_frame, text="Folder Path:").grid(row=0, column=0, sticky=tk.W)
        
        self.folder_path_var = tk.StringVar()
        ttk.Entry(folder_frame, textvariable=self.folder_path_var, width=50).grid(row=0, column=1, padx=5)
        
        ttk.Button(folder_frame, text="Browse...", command=self.browse_folder).grid(row=0, column=2)
        
        # Thresholds frame
        thresholds_frame = ttk.LabelFrame(self.folder_tab, text="Detection Thresholds", padding="10")
        thresholds_frame.pack(fill=tk.X)
        
        # Benford's Law threshold setting
        benford_frame = ttk.Frame(thresholds_frame, padding="5")
        benford_frame.pack(fill=tk.X)
        
        ttk.Label(benford_frame, text="Benford's Law Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.folder_threshold_var = tk.DoubleVar(value=0.048)
        threshold_scale = ttk.Scale(
            benford_frame, 
            from_=0.01, 
            to=0.15, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.folder_threshold_var,
            command=self.update_folder_threshold_label
        )
        threshold_scale.grid(row=0, column=1, padx=5)
        
        self.folder_threshold_label = ttk.Label(benford_frame, text="0.048")
        self.folder_threshold_label.grid(row=0, column=2)
        
        # DCT Spectrum threshold setting
        dct_frame = ttk.Frame(thresholds_frame, padding="5")
        dct_frame.pack(fill=tk.X)
        
        ttk.Label(dct_frame, text="DCT Spectrum Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.folder_dct_threshold_var = tk.DoubleVar(value=0.16)
        dct_threshold_scale = ttk.Scale(
            dct_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.folder_dct_threshold_var,
            command=self.update_folder_dct_threshold_label
        )
        dct_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.folder_dct_threshold_label = ttk.Label(dct_frame, text="0.16")
        self.folder_dct_threshold_label.grid(row=0, column=2)
        
        # PNG Spectrum threshold setting
        png_frame = ttk.Frame(thresholds_frame, padding="5")
        png_frame.pack(fill=tk.X)
        
        ttk.Label(png_frame, text="PNG Analysis Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.folder_png_threshold_var = tk.DoubleVar(value=0.155)
        png_threshold_scale = ttk.Scale(
            png_frame, 
            from_=0.05, 
            to=0.30, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.folder_png_threshold_var,
            command=self.update_folder_png_threshold_label
        )
        png_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.folder_png_threshold_label = ttk.Label(png_frame, text="0.155")
        self.folder_png_threshold_label.grid(row=0, column=2)
        
        # AI Detection threshold setting
        ai_frame = ttk.Frame(thresholds_frame, padding="5")
        ai_frame.pack(fill=tk.X)
        
        ttk.Label(ai_frame, text="AI Detection Threshold:").grid(row=0, column=0, sticky=tk.W)
        
        self.folder_ai_threshold_var = tk.DoubleVar(value=0.25)
        ai_threshold_scale = ttk.Scale(
            ai_frame, 
            from_=0.05, 
            to=0.40, 
            orient=tk.HORIZONTAL, 
            length=300,
            variable=self.folder_ai_threshold_var,
            command=self.update_folder_ai_threshold_label
        )
        ai_threshold_scale.grid(row=0, column=1, padx=5)
        
        self.folder_ai_threshold_label = ttk.Label(ai_frame, text="0.25")
        self.folder_ai_threshold_label.grid(row=0, column=2)
        
        # Analyze button
        ttk.Button(
            self.folder_tab, 
            text="Analyze Folder", 
            command=self.analyze_folder
        ).pack(pady=10)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            self.folder_tab, 
            orient="horizontal", 
            length=600, 
            mode="determinate",
            variable=self.progress_var
        )
        self.progress_bar.pack(fill=tk.X, padx=20, pady=10)
        
        # Results Text
        results_frame = ttk.LabelFrame(self.folder_tab, text="Analysis Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.folder_results_text = scrolledtext.ScrolledText(results_frame)
        self.folder_results_text.pack(fill=tk.BOTH, expand=True)
        
        # Summary frame
        summary_frame = ttk.Frame(self.folder_tab, padding="10")
        summary_frame.pack(fill=tk.X)
        
        self.summary_label = ttk.Label(summary_frame, text="")
        self.summary_label.pack()
    
    def update_image_threshold_label(self, value):
        self.threshold_label.config(text=f"{float(value):.3f}")
        self.detector.threshold = float(value)
    
    def update_image_dct_threshold_label(self, value):
        self.dct_threshold_label.config(text=f"{float(value):.3f}")
        self.detector.dct_threshold = float(value)
        
    def update_image_png_threshold_label(self, value):
        self.png_threshold_label.config(text=f"{float(value):.3f}")
        self.detector.png_threshold = float(value)
    
    def update_image_ai_threshold_label(self, value):
        self.ai_threshold_label.config(text=f"{float(value):.3f}")
        self.detector.ai_threshold = float(value)
    
    def update_folder_threshold_label(self, value):
        self.folder_threshold_label.config(text=f"{float(value):.3f}")
    
    def update_folder_dct_threshold_label(self, value):
        self.folder_dct_threshold_label.config(text=f"{float(value):.3f}")
        
    def update_folder_png_threshold_label(self, value):
        self.folder_png_threshold_label.config(text=f"{float(value):.3f}")
    
    def update_folder_ai_threshold_label(self, value):
        self.folder_ai_threshold_label.config(text=f"{float(value):.3f}")
    
    def browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            self.image_path_var.set(file_path)
    
    def browse_folder(self):
        folder_path = filedialog.askdirectory(title="Select Folder")
        if folder_path:
            self.folder_path_var.set(folder_path)
    
    def analyze_image(self):
        image_path = self.image_path_var.get()
        if not image_path or not os.path.isfile(image_path):
            self.result_label.config(text="Error: Invalid image file path.", foreground="red")
            return
        
        # Clear previous results
        self.benford_result_text.delete(1.0, tk.END)
        self.dct_result_text.delete(1.0, tk.END)
        self.ai_result_text.delete(1.0, tk.END)
        
        # Show analyzing status
        self.result_label.config(text="Analyzing...", foreground="blue")
        self.root.update()
        
        # Update detector thresholds
        self.detector.threshold = self.image_threshold_var.get()
        self.detector.dct_threshold = self.image_dct_threshold_var.get()
        self.detector.png_threshold = self.image_png_threshold_var.get()
        self.detector.ai_threshold = self.image_ai_threshold_var.get()
        
        # Detect if it's a PNG file
        is_png = imghdr.what(image_path) == 'png'
        dct_threshold_to_use = self.detector.png_threshold if is_png else self.detector.dct_threshold
        
        # Run detection
        try:
            result = self.detector.detect_image(image_path)
            
            # Handle error result
            if result["result"] == "ERROR":
                self.result_label.config(text=f"Error: {result['message']}", foreground="red")
                
                # Still display what data we have
                self.benford_result_text.insert(tk.END, "Error during analysis.\n\n")
                self.dct_result_text.insert(tk.END, "Error during analysis.\n\n")
                self.ai_result_text.insert(tk.END, "Error during analysis.\n\n")
                return
            
            # Update result label
            if result["result"] == "DEEPFAKE DETECTED":
                self.result_label.config(text="⚠️ DEEPFAKE DETECTED ⚠️", foreground="red")
            else:
                self.result_label.config(text="✓ LIKELY AUTHENTIC", foreground="green")
            
            # Update Benford's Law results
            try:
                benford_result = result["benford_analysis"]
                benford_text = f"Euclidean Distance: {benford_result['distance']:.6f}\n"
                benford_text += f"Threshold: {benford_result['threshold']:.6f}\n"
                benford_text += f"Result: {benford_result['result']}\n\n"
                
                benford_text += "Leading Digit Distribution:\n"
                benford_text += "Digit | Observed (%) | Expected (%)\n"
                benford_text += "----------------------------------------\n"
                
                for i in range(9):
                    benford_text += f"  {i+1}   |     {benford_result['observed_frequencies'][i]*100:5.2f}%  |     {benford_result['expected_frequencies'][i]*100:5.2f}%\n"
                
                self.benford_result_text.insert(tk.END, benford_text)
                
                # Plot Benford's Law comparison if we have valid data
                self.plot_benford_comparison(
                    np.array(benford_result['observed_frequencies']),
                    np.array(benford_result['expected_frequencies'])
                )
            except Exception as e:
                self.benford_result_text.insert(tk.END, f"Error displaying Benford's Law results: {str(e)}\n")
                print(f"Error in Benford's Law display: {e}")
            
            # Update DCT results
            try:
                dct_result = result["dct_analysis"]
                dct_text = f"Combined DCT Score: {dct_result['score']:.6f}\n"
                dct_text += f"Threshold: {dct_result['threshold']:.6f}\n"
                dct_text += f"Result: {dct_result['result']}\n\n"
                
                dct_text += "Detailed method scores:\n"
                dct_text += f"1. High-frequency Weighted Analysis: {dct_result['hf_score']:.6f}\n"
                dct_text += f"2. Block-based Analysis:            {dct_result['block_score']:.6f}\n"
                dct_text += f"3. Multi-scale DCT Analysis:        {dct_result['multi_scale_score']:.6f}\n\n"
                
                dct_text += "Method weights:\n"
                dct_text += "- High-frequency Analysis: 40%\n"
                dct_text += "- Block-based Analysis:    30%\n"
                dct_text += "- Multi-scale Analysis:    30%\n"
                
                self.dct_result_text.insert(tk.END, dct_text)
            except Exception as e:
                self.dct_result_text.insert(tk.END, f"Error displaying DCT results: {str(e)}\n")
                print(f"Error in DCT display: {e}")
            
            # Update AI Detection results
            try:
                if "ai_detection" in result:
                    ai_result = result["ai_detection"]
                    ai_text = f"AI Detection Score: {ai_result['score']:.6f}\n"
                    ai_text += f"Result: {ai_result['result']}\n\n"
                    
                    if ai_result["is_png"]:
                        ai_text += "File Format: PNG (using specialized PNG analysis)\n\n"
                    else:
                        ai_text += "File Format: JPEG/Other\n\n"
                    
                    ai_text += "AI Detection Components:\n"
                    ai_text += f"- Color Bias Analysis:     {ai_result['color_bias_score']:.6f}\n"
                    ai_text += f"- Noise Pattern Analysis:  {ai_result['noise_pattern_score']:.6f}\n"
                    ai_text += f"- Format-specific Score:   {ai_result['png_specific_score']:.6f}\n"
                    
                    self.ai_result_text.insert(tk.END, ai_text)
                else:
                    self.ai_result_text.insert(tk.END, "AI detection data not available.\n")
            except Exception as e:
                self.ai_result_text.insert(tk.END, f"Error displaying AI detection results: {str(e)}\n")
                print(f"Error in AI detection display: {e}")
            
            # Load and display the image
            try:
                self.display_image(image_path)
            except Exception as e:
                print(f"Error displaying image: {e}")
                # Clear DCT graph frame
                for widget in self.dct_graph_frame.winfo_children():
                    widget.destroy()
                # Add text message
                message_label = ttk.Label(self.dct_graph_frame, text=f"Could not display image: {str(e)}")
                message_label.pack(pady=50)
                
        except Exception as e:
            self.result_label.config(text=f"Error: {str(e)}", foreground="red")
            self.benford_result_text.insert(tk.END, f"Analysis error: {str(e)}\n")
            self.dct_result_text.insert(tk.END, f"Analysis error: {str(e)}\n")
            self.ai_result_text.insert(tk.END, f"Analysis error: {str(e)}\n")
            import traceback
            traceback.print_exc()
    
    def analyze_folder(self):
        folder_path = self.folder_path_var.get()
        if not folder_path or not os.path.isdir(folder_path):
            self.summary_label.config(text="Error: Invalid folder path.")
            return
        
        # Update detector thresholds
        threshold = self.folder_threshold_var.get()
        dct_threshold = self.folder_dct_threshold_var.get()
        png_threshold = self.folder_png_threshold_var.get()
        ai_threshold = self.folder_ai_threshold_var.get()
        
        # Create detector with specified thresholds
        detector = DeepfakeDetector(
            threshold=threshold,
            dct_threshold=dct_threshold,
            png_threshold=png_threshold,
            ai_threshold=ai_threshold
        )
        
        # Get list of image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        
        for root, _, files in os.walk(folder_path):
            for file in files:
                _, ext = os.path.splitext(file)
                if ext.lower() in image_extensions:
                    image_files.append(os.path.join(root, file))
        
        if not image_files:
            self.summary_label.config(text="No image files found in the folder.")
            return
        
        # Clear results area
        self.folder_results_text.delete(1.0, tk.END)
        self.folder_results_text.insert(tk.END, f"Analyzing {len(image_files)} images in folder: {folder_path}\n\n")
        self.folder_results_text.update()
        
        # Initialize counters
        total_files = len(image_files)
        deepfakes_combined = 0
        deepfakes_benford = 0
        deepfakes_dct = 0
        deepfakes_ai = 0
        authentic = 0
        errors = 0
        
        # Reset progress bar
        self.progress_var.set(0)
        self.progress_bar["maximum"] = total_files
        
        # Process each file
        for i, file_path in enumerate(image_files):
            try:
                # Update progress
                self.progress_var.set(i + 1)
                self.root.update()
                
                # Detect if file is a PNG
                is_png = imghdr.what(file_path) == 'png'
                
                # Run detection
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
                    
                if "ai_detection" in result and result["ai_detection"]["result"] == "AI GENERATED":
                    deepfakes_ai += 1
                
                # Display result for this file
                file_name = os.path.basename(file_path)
                benford_result = "Deepfake" if result["benford_analysis"]["result"] == "DEEPFAKE DETECTED" else "Authentic"
                dct_result = "Deepfake" if result["dct_analysis"]["result"] == "DEEPFAKE DETECTED" else "Authentic"
                ai_result = "AI Generated" if "ai_detection" in result and result["ai_detection"]["result"] == "AI GENERATED" else "Natural"
                combined_result = "Deepfake" if result["result"] == "DEEPFAKE DETECTED" else "Authentic"
                
                result_line = f"{file_name} | {benford_result} ({result['benford_analysis']['distance']:.6f}) | "
                result_line += f"{dct_result} ({result['dct_analysis']['score']:.6f}) | "
                if "ai_detection" in result:
                    result_line += f"{ai_result} ({result['ai_detection']['score']:.6f}) | "
                result_line += f"{combined_result}\n"
                
                self.folder_results_text.insert(tk.END, result_line)
                self.folder_results_text.see(tk.END)
                self.root.update()
                
            except Exception as e:
                errors += 1
                self.folder_results_text.insert(tk.END, f"Error analyzing {os.path.basename(file_path)}: {str(e)}\n")
                self.folder_results_text.see(tk.END)
                self.root.update()
        
        # Display summary
        summary = f"\nAnalysis Complete\n\n"
        summary += f"Total Files: {total_files}\n"
        summary += f"Deepfakes Detected (Combined): {deepfakes_combined}\n"
        summary += f"Deepfakes Detected (Benford's Law): {deepfakes_benford}\n"
        summary += f"Deepfakes Detected (DCT Spectrum): {deepfakes_dct}\n"
        summary += f"AI Generated Images Detected: {deepfakes_ai}\n"
        summary += f"Authentic Images: {authentic}\n"
        
        if errors > 0:
            summary += f"Errors: {errors}\n"
        
        self.folder_results_text.insert(tk.END, summary)
        self.folder_results_text.see(tk.END)
        
        self.summary_label.config(
            text=f"Summary: {deepfakes_combined} deepfakes detected out of {total_files} images."
        )
    
    def plot_benford_comparison(self, observed_freq, expected_freq):
        # Clear previous figure if it exists
        for widget in self.benford_graph_frame.winfo_children():
            widget.destroy()
        
        # Create a new figure
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Plot bar chart
        digits = np.arange(1, 10)
        width = 0.35
        
        ax.bar(digits - width/2, observed_freq * 100, width, label='Observed (%)', color='#4472C4')
        ax.bar(digits + width/2, expected_freq * 100, width, label='Expected (Benford\'s Law) (%)', color='#ED7D31')
        
        # Add labels and legend
        ax.set_xlabel('Leading Digit')
        ax.set_ylabel('Frequency (%)')
        ax.set_title('Leading Digit Distribution')
        ax.set_xticks(digits)
        ax.legend()
        
        # Add grid lines
        ax.grid(True, alpha=0.3)
        
        # Create canvas for tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.benford_graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Store reference to prevent garbage collection
        self.benford_figure_canvas = canvas
    
    def display_image(self, image_path):
        # Clear DCT graph frame
        for widget in self.dct_graph_frame.winfo_children():
            widget.destroy()
        
        # Load image and resize
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create figure with the image
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Determine aspect ratio and adjust figure
        height, width, _ = img.shape
        aspect_ratio = width / height
        
        # Resize the image to fit the display while maintaining aspect ratio
        max_display_width = 600
        max_display_height = 400
        display_width = min(width, max_display_width)
        display_height = min(height, int(display_width / aspect_ratio))
        
        # Adjust if the height is too large
        if display_height > max_display_height:
            display_height = max_display_height
            display_width = int(display_height * aspect_ratio)
        
        # Show image
        ax.imshow(img)
        ax.axis('off')
        
        # Create canvas
        canvas = FigureCanvasTkAgg(fig, master=self.dct_graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Store reference
        self.dct_figure_canvas = canvas

    def update_video_threshold_label(self, value):
        self.video_threshold_label.config(text=f"{float(value):.3f}")
    
    def update_video_dct_threshold_label(self, value):
        self.video_dct_threshold_label.config(text=f"{float(value):.3f}")
        
    def update_video_png_threshold_label(self, value):
        self.video_png_threshold_label.config(text=f"{float(value):.3f}")
    
    def update_video_ai_threshold_label(self, value):
        self.video_ai_threshold_label.config(text=f"{float(value):.3f}")
        
    def update_frame_pct_threshold_label(self, value):
        self.frame_pct_threshold_label.config(text=f"{float(value):.0f}%")
    
    def browse_video(self):
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            self.video_path_var.set(file_path)
            self.load_video_preview(file_path)
    
    def load_video_preview(self, video_path):
        # Close any existing video capture
        if self.video_capture is not None:
            self.video_capture.release()
        
        # Open the video file
        self.video_capture = cv2.VideoCapture(video_path)
        
        if not self.video_capture.isOpened():
            self.video_result_label.config(text="Error: Could not open video file", foreground="red")
            return
        
        # Get video properties
        self.total_frames = int(self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.video_capture.get(cv2.CAP_PROP_FPS)
        
        # Display first frame
        self.current_frame_idx = 0
        self.show_frame(self.current_frame_idx)
        
    def show_frame(self, frame_idx):
        if self.video_capture is None or not self.video_capture.isOpened():
            return
        
        # Set frame position
        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = self.video_capture.read()
        
        if not success:
            return
        
        # Convert frame to RGB and resize for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        
        # Calculate size to fit canvas
        canvas_w = self.video_canvas.winfo_width()
        canvas_h = self.video_canvas.winfo_height()
        
        # Scale to fit
        scale = min(canvas_w/w, canvas_h/h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize frame
        frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
        
        # Convert to PIL format and create PhotoImage
        pil_img = Image.fromarray(frame_resized)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        
        # Update canvas with new image
        self.video_canvas.create_image(canvas_w//2, canvas_h//2, anchor=tk.CENTER, image=img_tk)
        self.current_video_image = img_tk  # Keep reference to prevent garbage collection
        
        # Update frame position and time labels
        self.current_frame_idx = frame_idx
        self.frame_position_label.config(text=f"Frame: {frame_idx+1}/{self.total_frames}")
        
        time_seconds = frame_idx / self.fps if self.fps > 0 else 0
        minutes = int(time_seconds // 60)
        seconds = time_seconds % 60
        self.frame_time_label.config(text=f"Time: {minutes}:{seconds:06.3f}")
        
        # Update frame result if available
        if hasattr(self, 'frame_results') and self.frame_results:
            # Find the closest analyzed frame
            closest_frame = min(self.frame_results, key=lambda x: abs(x.get('frame_position', 0) - frame_idx))
            if abs(closest_frame.get('frame_position', 0) - frame_idx) < 5:  # If within 5 frames
                result = closest_frame.get('result', 'Unknown')
                color = "red" if result == "DEEPFAKE DETECTED" else "green"
                self.frame_result_label.config(text=f"Analysis: {result}", foreground=color)
            else:
                self.frame_result_label.config(text="No analysis for this frame")
    
    def next_frame(self):
        if self.video_capture is not None and self.current_frame_idx < self.total_frames - 1:
            self.show_frame(self.current_frame_idx + 1)
    
    def prev_frame(self):
        if self.video_capture is not None and self.current_frame_idx > 0:
            self.show_frame(self.current_frame_idx - 1)
    
    def next_keyframe(self):
        if self.video_capture is not None and self.current_frame_idx < self.total_frames - 1:
            # Jump forward by ~1 second (or by fps frames)
            jump = max(1, int(self.fps))
            self.show_frame(min(self.current_frame_idx + jump, self.total_frames - 1))
    
    def prev_keyframe(self):
        if self.video_capture is not None and self.current_frame_idx > 0:
            # Jump backward by ~1 second (or by fps frames)
            jump = max(1, int(self.fps))
            self.show_frame(max(0, self.current_frame_idx - jump))
    
    def analyze_video(self):
        video_path = self.video_path_var.get()
        if not video_path or not os.path.isfile(video_path):
            self.video_result_label.config(text="Error: Invalid video file path.", foreground="red")
            return
        
        # Clear previous results
        self.video_summary_text.delete(1.0, tk.END)
        self.frames_result_text.delete(1.0, tk.END)
        self.audio_result_text.delete(1.0, tk.END)
        
        # Show analyzing status
        self.video_result_label.config(text="Analyzing video... This may take a while.", foreground="blue")
        self.root.update()
        
        # Reset progress bar
        self.video_progress_var.set(0)
        
        # Get analysis parameters
        num_frames = self.video_frames_var.get()
        include_audio = self.include_audio_var.get()
        
        # Start analysis in a separate thread to keep UI responsive
        analysis_thread = threading.Thread(
            target=self._run_video_analysis,
            args=(video_path, num_frames, include_audio)
        )
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def _run_video_analysis(self, video_path, num_frames, include_audio):
        try:
            # Update detector thresholds
            self.detector.threshold = self.video_threshold_var.get()
            self.detector.dct_threshold = self.video_dct_threshold_var.get()
            self.detector.png_threshold = self.video_png_threshold_var.get()
            self.detector.ai_threshold = self.video_ai_threshold_var.get()
            
            # Run detection
            result = self.detector.detect_video(video_path, num_frames=num_frames, include_audio=include_audio)
            
            # Store frame results for later display
            if "detailed_frames" in result:
                self.frame_results = result["detailed_frames"]
            else:
                self.frame_results = []
            
            # Update progress to 100%
            self.video_progress_var.set(100)
            
            # Process results on the main thread
            self.root.after(0, lambda: self._display_video_results(result))
            
        except Exception as e:
            # Handle error on the main thread
            import traceback
            traceback.print_exc()
            error_message = str(e)
            self.root.after(0, lambda: self.video_result_label.config(
                text=f"Error: {error_message}", foreground="red"
            ))
    
    def _display_video_results(self, result):
        # Handle error result
        if result.get("result") == "ERROR":
            self.video_result_label.config(text=f"Error: {result['message']}", foreground="red")
            self.video_summary_text.insert(tk.END, f"Analysis error: {result['message']}\n")
            return
        
        # Update result label
        if result["result"] == "DEEPFAKE DETECTED":
            self.video_result_label.config(text="⚠️ DEEPFAKE DETECTED ⚠️", foreground="red")
        else:
            self.video_result_label.config(text="✓ LIKELY AUTHENTIC", foreground="green")
        
        # Update summary text
        summary_text = f"Video Analysis Results for: {self.video_path_var.get()}\n\n"
        summary_text += f"Overall Result: {result['result']}\n\n"
        
        # Frame analysis summary
        frame_analysis = result["frame_analysis"]
        summary_text += f"Analyzed {frame_analysis['num_frames_analyzed']} frames\n\n"
        
        # Benford's Law analysis
        benford_analysis = frame_analysis["benford_analysis"]
        summary_text += "Benford's Law Analysis:\n"
        summary_text += f"- Average Distance: {benford_analysis['avg_distance']:.6f}\n"
        summary_text += f"- Threshold: {benford_analysis['threshold']:.6f}\n"
        summary_text += f"- Flagged Frames: {benford_analysis['flagged_percent']:.1f}%\n"
        summary_text += f"- Result: {benford_analysis['result']}\n\n"
        
        # DCT analysis
        dct_analysis = frame_analysis["dct_analysis"]
        summary_text += "DCT Coefficient Analysis:\n"
        summary_text += f"- Average Score: {dct_analysis['avg_score']:.6f}\n"
        summary_text += f"- Threshold: {dct_analysis['threshold']:.6f}\n"
        summary_text += f"- Flagged Frames: {dct_analysis['flagged_percent']:.1f}%\n"
        summary_text += f"- Result: {dct_analysis['result']}\n\n"
        
        # AI detection
        ai_analysis = frame_analysis["ai_detection"]
        summary_text += "AI Generation Detection:\n"
        summary_text += f"- Average Score: {ai_analysis['avg_score']:.6f}\n"
        summary_text += f"- Threshold: {ai_analysis['threshold']:.6f}\n"
        summary_text += f"- Flagged Frames: {ai_analysis['flagged_percent']:.1f}%\n"
        summary_text += f"- Result: {ai_analysis['result']}\n\n"
        
        # Audio analysis
        audio_result = result.get("audio_analysis")
        if audio_result:
            if isinstance(audio_result, dict) and audio_result.get("result") != "ERROR":
                summary_text += f"Audio Analysis: {audio_result['result']}\n"
            elif isinstance(audio_result, dict) and audio_result.get("result") == "ERROR":
                summary_text += f"Audio Analysis Error: {audio_result.get('message', 'Unknown error')}\n"
            else:
                summary_text += "Audio Analysis: Not available\n"
        else:
            summary_text += "Audio Analysis: Not performed\n"
        
        # Explanation
        summary_text += "\nNote: For videos, at least 40% of frames must be flagged to trigger an alert.\n"
        summary_text += "Use the video preview controls to examine individual analyzed frames.\n"
        
        # Update summary text
        self.video_summary_text.insert(tk.END, summary_text)
        
        # Update frames detail text
        if "detailed_frames" in result:
            frames_text = "Detailed Frame Analysis:\n\n"
            for i, frame in enumerate(result["detailed_frames"]):
                frames_text += f"Frame {i+1} (position: {frame['frame_position']}, "
                frames_text += f"time: {frame['timestamp']:.2f}s):\n"
                frames_text += f"Result: {frame['result']}\n"
                
                if "benford_analysis" in frame:
                    frames_text += f"Benford's Law: {frame['benford_analysis']['distance']:.6f} "
                    frames_text += f"({frame['benford_analysis']['result']})\n"
                
                if "dct_analysis" in frame:
                    frames_text += f"DCT Analysis: {frame['dct_analysis']['score']:.6f} "
                    frames_text += f"({frame['dct_analysis']['result']})\n"
                
                if "ai_detection" in frame:
                    frames_text += f"AI Detection: {frame['ai_detection']['score']:.6f} "
                    frames_text += f"({frame['ai_detection']['result']})\n"
                
                frames_text += "\n"
            
            self.frames_result_text.insert(tk.END, frames_text)
        
        # Update audio analysis text
        if audio_result and isinstance(audio_result, dict) and audio_result.get("result") != "ERROR":
            audio_text = "Audio Analysis Results:\n\n"
            audio_text += f"Overall Result: {audio_result['result']}\n\n"
            
            if "benford_analysis" in audio_result:
                benford = audio_result["benford_analysis"]
                audio_text += "Benford's Law Analysis:\n"
                audio_text += f"Distance: {benford['distance']:.6f}\n"
                audio_text += f"Threshold: {benford['threshold']:.6f}\n"
                audio_text += f"Result: {benford['result']}\n\n"
            
            if "spectral_analysis" in audio_result:
                spectral = audio_result["spectral_analysis"]
                audio_text += "Spectral Analysis:\n"
                audio_text += f"Score: {spectral['score']:.6f}\n"
                audio_text += f"Contrast Uniformity: {spectral['contrast_uniformity']:.6f}\n"
                audio_text += f"Bandwidth Uniformity: {spectral['bandwidth_uniformity']:.6f}\n\n"
                
                audio_text += "Note: Higher uniformity values may indicate synthetic or manipulated audio\n"
            
            self.audio_result_text.insert(tk.END, audio_text)
        elif audio_result and isinstance(audio_result, dict) and audio_result.get("result") == "ERROR":
            self.audio_result_text.insert(tk.END, f"Audio Analysis Error: {audio_result.get('message', 'Unknown error')}\n")
        else:
            self.audio_result_text.insert(tk.END, "Audio analysis was not performed or no results available.\n")
            
        # Update video preview to show a flagged frame if any
        if "detailed_frames" in result and result["detailed_frames"]:
            # Try to find a suspicious frame
            suspicious_frames = [f for f in result["detailed_frames"] if f["result"] == "DEEPFAKE DETECTED"]
            if suspicious_frames:
                # Show the first suspicious frame
                self.show_frame(suspicious_frames[0]["frame_position"])
            else:
                # Show the first analyzed frame
                self.show_frame(result["detailed_frames"][0]["frame_position"])

def main():
    root = tk.Tk()
    app = DeepfakeDetectorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main() 