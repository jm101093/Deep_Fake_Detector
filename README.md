# DeepFake Detector

An advanced tool for detecting deepfakes in images and videos using multiple analysis methods based on statistical and machine learning approaches. This detector employs Benford's Law analysis, DCT coefficient spectrum analysis, and AI-specific detection techniques to identify potentially manipulated media.

##  Key Features

- **Multi-Modal Detection**: Supports images, videos, and audio files
- **Multiple Detection Methods**: Combines statistical analysis with AI-specific pattern recognition
- **Multiple Interfaces**: Command-line, GUI (Tkinter), and web interface (Gradio)
- **Batch Processing**: Analyze entire folders of media files
- **Threshold Optimization**: Built-in tools for calibrating detection thresholds
- **Comprehensive Analysis**: Detailed breakdown of detection metrics and confidence scores

##  Detection Methods

### 1. Benford's Law Analysis
Benford's Law describes the expected frequency distribution of leading digits in many natural datasets:
- Digit 1 appears about 30.1% of the time
- Digit 2 appears about 17.6% of the time  
- Digit 3 appears about 12.5% of the time
- And so on, with higher digits appearing less frequently

**Process:**
1. Transform image data using Discrete Cosine Transform (DCT)
2. Extract leading digits from non-zero DCT coefficients
3. Compare observed distribution to Benford's expected distribution
4. Calculate Euclidean distance between distributions
5. Flag as deepfake if distance exceeds threshold (0.048)

### 2. Enhanced DCT Coefficient Analysis
Analyzes DCT coefficient distribution patterns using three complementary techniques:

- **High-frequency Weighted Analysis** (40% weight) - Emphasizes high-frequency components where deepfake artifacts often appear
- **Block-based Analysis** (30% weight) - Examines 8x8 blocks for local inconsistencies in coefficient distribution  
- **Multi-scale DCT Analysis** (30% weight) - Analyzes coefficients at multiple scales to capture different artifact types

*Thresholds: 0.16 for JPEG, 0.155 for PNG*

### 3. AI-Generation Detection
Targets specific artifacts and patterns unique to AI-generated content:

- **Color Bias Analysis** (30% weight) - Detects unusual color channel relationships
- **Noise Pattern Analysis** (15% weight) - Analyzes frequency characteristics and entropy of image noise
- **Format-specific Analysis** (10% weight) - Specialized techniques for PNG images
- **DCT Patterns** (45% weight) - Enhanced DCT analysis with optimized weighting

*Threshold: 0.25*

### 4. Video Analysis
Frame-by-frame analysis with temporal consistency checks:
- Samples frames evenly throughout video
- Applies all image detection methods to each frame
- Analyzes temporal consistency between frames
- Optional audio analysis for comprehensive detection
- Flags video if ≥40% of frames show manipulation signs

### 5. Audio Analysis
Spectral analysis techniques for audio deepfake detection:
- Benford's Law applied to spectral coefficients
- Spectral contrast uniformity analysis
- Bandwidth distribution pattern analysis

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.7 or higher
- Git (for cloning the repository)

### Option 1: Using Python venv (Recommended)

1. **Clone the repository:**
```bash
git clone https://github.com/jm101093/Deep_Fake_Detector
cd DeepFarkeDetector
```

2. **Create a virtual environment:**
```bash
# On Windows:
python -m venv venv
venv\Scripts\activate

# On macOS/Linux:
python3 -m venv venv
source venv/bin/activate
```

3. **Upgrade pip and install dependencies:**
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Using Conda

1. **Clone the repository:**
```bash
git clone https://github.com/jm101093/Deep_Fake_Detector
cd DeepFarkeDetector
```

2. **Create and activate conda environment:**
```bash
conda create -n deepfake-detector python=3.8
conda activate deepfake-detector
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Verify Installation

Test your installation by running:
```bash
python test_detector.py
```

## 📁 Project Structure

```
DeepFarkeDetector/
├── deepfake_detector.py      # Core detection algorithms
├── cli_detector.py           # Command-line interface
├── tkinter_app.py           # Desktop GUI application
├── app.py                   # Gradio web interface
├── simple_interface.py      # Simplified Gradio interface
├── 
├── # Threshold Optimization Tools
├── threshold_tuner.py       # Advanced threshold calibration
├── simple_tuner.py         # Basic threshold optimization
├── run_large_dataset.py    # Large-scale dataset processing
├── 
├── # Additional Applications
├── basic_detector_app.py   # Basic detection app
├── folder_detector_app.py  # Folder batch processing
├── simple_app.py          # Simple detection interface
├── 
├── # Test Data & Results
├── test_images/           # Sample test images
├── dataset/              # Training/testing datasets
├── test_detector.py      # Unit tests
├── 
├── # Documentation & Results
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── deepfake_detector.md  # Technical documentation
└── *.png, *.csv         # Analysis results and plots
```

## 🚀 Usage

### Command Line Interface (CLI)

The CLI detector is the most versatile interface for batch processing and automation.

#### Basic Usage

**Analyze a single image:**
```bash
python cli_detector.py path/to/image.jpg
```

**Analyze a video:**
```bash
python cli_detector.py path/to/video.mp4 --frames 20 --audio
```

**Analyze all images in a folder:**
```bash
python cli_detector.py path/to/folder/
```

**Analyze an audio file:**
```bash
python cli_detector.py path/to/audio.wav --type audio
```

#### CLI Options

| Option | Description | Default |
|--------|-------------|---------|
| `--threshold` | Benford's Law analysis threshold | 0.048 |
| `--dct-threshold` | DCT coefficient analysis threshold | 0.16 |
| `--png-threshold` | PNG-specific analysis threshold | 0.155 |
| `--ai-threshold` | AI-specific detection threshold | 0.25 |
| `--type` | Media type: `image`, `audio`, `video`, `folder` | Auto-detect |
| `--frames` | Number of video frames to sample | 10 |
| `--audio` | Include audio analysis for videos | False |
| `--verbose` | Show detailed analysis information | False |
| `--output` | Save results to JSON file | None |

#### Example Commands

```bash
# High-sensitivity analysis
python cli_detector.py suspicious_video.mp4 --threshold 0.035 --frames 30 --audio --verbose

# Batch process with custom thresholds
python cli_detector.py ./test_images/ --dct-threshold 0.14 --ai-threshold 0.22 --output results.json

# Quick image check
python cli_detector.py image.png --verbose
```

### Desktop GUI Application

Launch the comprehensive Tkinter interface:
```bash
python tkinter_app.py
```

**Features:**
- **Image Analysis Tab**: Upload and analyze individual images with real-time threshold adjustment
- **Folder Analysis Tab**: Batch process entire directories with progress tracking
- **Threshold Customization**: Adjust all detection thresholds with sliders
- **Visualization**: View Benford's Law distributions and detection score plots
- **Detailed Results**: Comprehensive breakdown of all detection metrics
- **Export Results**: Save analysis results to CSV or JSON

### Web Interface (Gradio)

#### Full-Featured Web Interface
```bash
python app.py
```
Access at `http://localhost:7860` - Supports images, videos, and audio with interactive plots.

#### Simple Web Interface
```bash
python simple_interface.py
```
Streamlined interface for quick image analysis.

### Threshold Optimization Tools

Fine-tune detection thresholds for your specific use case:

#### Basic Threshold Tuning
```bash
python simple_tuner.py
```
- Uses a folder of labeled test images
- Optimizes thresholds to minimize false positives/negatives
- Outputs optimal threshold values

#### Advanced Threshold Tuning
```bash
python threshold_tuner.py
```
- Works with parquet datasets containing labeled images
- Supports large-scale threshold optimization
- Generates ROC curves and precision-recall plots
- Saves results to CSV for further analysis

#### Large Dataset Processing
```bash
python run_large_dataset.py
```
Process and analyze large datasets efficiently with progress tracking and batch results.

## 📊 Performance & Accuracy

### Current Calibration
The detector thresholds have been optimized through testing with diverse datasets:

| Method | Threshold | Optimized For |
|--------|-----------|---------------|
| Benford's Law | 0.048 | Statistical deviation from natural patterns |
| DCT Analysis (JPEG) | 0.16 | Compression artifacts and frequency anomalies |
| DCT Analysis (PNG) | 0.155 | Lossless format-specific patterns |
| AI Detection | 0.25 | AI-generated content characteristics |

### Performance Metrics
- **Balanced Approach**: Optimized to minimize both false positives and false negatives
- **Multi-Method Validation**: Uses consensus across multiple detection methods
- **Format-Aware**: Different thresholds for different image formats
- **Confidence Scoring**: Provides detailed confidence metrics for each detection method

### Speed Benchmarks
- **Single Image**: ~1-3 seconds (depending on resolution)
- **Video (10 frames)**: ~10-30 seconds
- **Batch Processing**: ~0.5-1 second per image
- **Audio Analysis**: ~5-15 seconds (depending on length)

## ⚠️ Limitations & Considerations

### Detection Limitations
- **Generation Technique Variability**: Effectiveness varies by deepfake creation method
- **Post-Processing Impact**: Heavily edited or compressed media may show false positives
- **Evolving AI**: New AI generation techniques may require threshold recalibration
- **Format Sensitivity**: Some file formats may be more prone to false detections

### Best Practices
- **Multi-Method Analysis**: Use all detection methods in combination for best results
- **Context Consideration**: Consider source, context, and metadata when evaluating results
- **Threshold Tuning**: Calibrate thresholds for your specific use case if needed
- **Regular Updates**: Keep detection methods updated as new techniques emerge

### Computational Requirements
- **Memory**: Minimum 4GB RAM, 8GB+ recommended for video analysis
- **Processing**: Video analysis is computationally intensive for high-resolution files
- **Storage**: Temporary files created during video/audio processing

## 🛠️ Dependencies

### Core Requirements
```
opencv-python>=4.5.0    # Computer vision and image processing
numpy>=1.20.0          # Numerical computing
scipy>=1.6.0           # Scientific computing and statistics
matplotlib>=3.4.0      # Plotting and visualization
pillow>=8.0.0          # Image processing
scikit-learn>=1.0.0    # Machine learning utilities
tqdm>=4.60.0           # Progress bars
```

### Optional Dependencies
```
librosa>=0.8.0         # Audio analysis (required for audio/video audio processing)
moviepy>=1.0.3         # Video processing (required for video audio extraction)
pandas>=1.3.0          # Data manipulation (required for threshold tuning)
pyarrow>=5.0.0         # Parquet file support (required for dataset processing)
gradio                 # Web interface (required for app.py)
```

### GUI Requirements
- **Tkinter**: Usually included with Python installation
- **System**: GUI requires display server (not available in headless environments)

## 🔧 Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# Error: No module named 'cv2'
pip install opencv-python

# Error: No module named 'librosa'
pip install librosa

# Error: No module named 'moviepy'
pip install moviepy
```

#### 2. Video Processing Issues
```bash
# If video analysis fails, try:
pip install moviepy[optional]

# For audio codec issues:
# Install FFmpeg on your system
# Windows: Download from https://ffmpeg.org/
# macOS: brew install ffmpeg
# Linux: sudo apt-get install ffmpeg
```

#### 3. Memory Issues
- Reduce video frame count: `--frames 5`
- Process smaller image batches
- Close other memory-intensive applications

#### 4. Slow Processing
- Use fewer video frames for faster analysis
- Disable audio analysis if not needed
- Consider using the CLI instead of GUI for batch processing

#### 5. GUI Issues
```bash
# On Linux, if Tkinter is missing:
sudo apt-get install python3-tk

# On macOS with brew Python:
brew install tcl-tk
```

### Performance Optimization
```bash
# For faster processing, disable verbose output:
python cli_detector.py image.jpg

# Use minimal video analysis:
python cli_detector.py video.mp4 --frames 5

# Skip audio analysis for faster video processing:
python cli_detector.py video.mp4 --frames 10
```

## 🧪 Examples & Test Data

### Using Test Images
The project includes sample test images in the `test_images/` directory:

```bash
# Analyze all test images
python cli_detector.py test_images/ --verbose

# Test specific image types
python cli_detector.py test_images/ai_image.jpg --verbose
python cli_detector.py test_images/real_image.jpg --verbose
```

### Sample Results Interpretation

#### Authentic Image Result:
```
Result: LIKELY AUTHENTIC
Benford Distance: 0.032 (< 0.048 threshold)
DCT Score: 0.142 (< 0.16 threshold)
AI Score: 0.180 (< 0.25 threshold)
```

#### Deepfake Detection Result:
```
Result: DEEPFAKE DETECTED
Benford Distance: 0.067 (> 0.048 threshold)
DCT Score: 0.189 (> 0.16 threshold)
AI Score: 0.310 (> 0.25 threshold)
```

### Custom Threshold Testing
```bash
# Test with more sensitive settings
python cli_detector.py suspicious_image.jpg --threshold 0.035 --dct-threshold 0.14

# Test with less sensitive settings
python cli_detector.py questionable_image.jpg --threshold 0.055 --dct-threshold 0.18
```

##  Additional Resources

### Documentation
- **Technical Documentation**: See `deepfake_detector.md` for implementation details
- **Requirements Specification**: See `idea/requirments.md` for detailed technical requirements
- **Threshold Tuning Results**: Check `threshold_tuning_results.csv` for optimization data
- **Performance Plots**: View `roc_curves.png`, `precision_recall_curves.png`, and `score_distributions.png`

### Research Papers
This implementation is based on the following research:

1. **Vishnu, U.** (2021). "Deepfake Detection using Benford's Law and Distribution Variance Statistic." *International Research Journal of Engineering and Technology (IRJET)*, 8(10), 1077-1081. [Available in `idea/IRJET-V8I10113.pdf`]

2. **Research Paper on Digital Image Forensics** - "A Comprehensive Review of Digital Image Forensics Techniques for Deepfake Detection." *Journal of Imaging*, 7(12), 128. [Available in `idea/jimaging-07-00128-v2.pdf`]

##  Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

##  License

MIT License - see LICENSE file for details

## Citation

If you use this detector in research, please cite the following papers that form the theoretical foundation:

### Primary Research Foundation
```bibtex
@article{vishnu2021deepfake,
    title={Deepfake Detection using Benford's Law and Distribution Variance Statistic},
    author={Vishnu, U.},
    journal={International Research Journal of Engineering and Technology (IRJET)},
    volume={8},
    number={10},
    pages={1077--1081},
    year={2021},
    month={October},
    publisher={IRJET},
    url={https://www.irjet.net/}
}
```

### Supporting Research
```bibtex
@article{imaging2021comprehensive,
    title={A Comprehensive Review of Digital Image Forensics Techniques for Deepfake Detection},
    journal={Journal of Imaging},
    volume={7},
    number={12},
    pages={128},
    year={2021},
    publisher={MDPI},
    note={Available in idea/jimaging-07-00128-v2.pdf}
}
```

### This Implementation
```bibtex
@software{deepfake_detector,
    title={DeepFake Detector using Benford's Law and DCT Analysis},
    author={[Jeremy McLaurin]},
    year={2025},
    url={[[Repository URL](https://github.com/jm101093/Deep_Fake_Detecto)]},
    note={Implementation based on Vishnu (2021) with enhanced multi-modal detection capabilities}
}
``` 
