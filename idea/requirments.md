# Technical Requirements Document: Deepfake Detector using Benford's Law

**Reference:** [Ref 1] "Deepfake Detection using Benford's Law and Distribution Variance Statistic" by Vishnu U, IRJET Vol 08 Issue 10, Oct 2021

## 1. Introduction

### 1.1 Purpose
This document outlines the technical requirements for developing a Deepfake Detector capable of analyzing images, audio, and video files. The detection mechanism relies on applying Benford's Law to the frequency distribution of leading digits derived from Discrete Cosine Transform (DCT) coefficients of the media data. As highlighted in [Ref 1], natural data tends to conform to Benford's Law, while artificial manipulation (like deepfakes) often introduces statistically significant deviations. These deviations are used to classify media as potentially deepfaked.

### 1.2 Scope
The project scope includes:
- Development of Python functions to analyze individual image, audio, and video files.
- Implementation of Benford's Law analysis on DCT coefficients for each media type, identified as a suitable transform domain [Ref 1].
- Calculation of the Euclidean distance between observed and expected leading digit frequencies, chosen for its sensitivity to distribution variance [Ref 1].
- Classification of media based on a configurable threshold applied to the Euclidean distance.
- An integrated function to select the appropriate analysis based on media type.

**Out of Scope:**
- Real-time detection capabilities.
- A graphical user interface (GUI).
- Training machine learning models (though the output could be used as a feature).
- Detection methods beyond Benford's Law applied to DCT coefficients. As noted in [Ref 1], combining this method with others (qualitative, visual, ML) is recommended for robust detection.
- Robustness against all possible deepfake generation techniques or adversarial attacks specifically designed to mimic Benford's Law.

## 2. Functional Requirements

### 2.1 General Requirements
- **FR-GEN-01:** The system shall accept a file path to a media file (image, audio, or video) as input.
- **FR-GEN-02:** The system shall provide a function to specify the media type ('image', 'audio', 'video').
- **FR-GEN-03:** The system shall allow configuration of a Euclidean distance threshold for classification. Default: 0.02 (based on preliminary observations, e.g., [Ref 1] notes 0.02 as significant for a StyleGAN image, but requires empirical validation).
- **FR-GEN-04:** The system shall output a boolean value: `True` if the calculated distance exceeds the threshold (indicating potential deepfake), `False` otherwise.
- **FR-GEN-05:** The system shall handle potential errors during file loading or processing gracefully (e.g., file not found, corrupted file, insufficient data for analysis).

### 2.2 Image Analysis Requirements
- **FR-IMG-01:** The system shall load images in grayscale format.
- **FR-IMG-02:** The system shall divide the image into non-overlapping 8x8 pixel blocks (a standard approach also mentioned in [Ref 1]'s description of DCT).
- **FR-IMG-03:** The system shall apply the 2D Discrete Cosine Transform (DCT) to each 8x8 block. (Chosen based on its demonstrated suitability for Benford's Law analysis and better computational performance compared to DFT, as discussed in [Ref 1]).
- **FR-IMG-04:** The system shall extract the absolute values of AC DCT coefficients (excluding the DC component at index [0,0]) from all blocks.
- **FR-IMG-05:** The system shall extract the leading digit (1-9) from each non-zero AC DCT coefficient.
- **FR-IMG-06:** The system shall compute the frequency distribution of these leading digits.
- **FR-IMG-07:** The system shall calculate the Euclidean distance between the observed frequency distribution and the theoretical Benford's Law distribution. (Chosen as the metric due to its higher sensitivity in displaying deviations compared to Chi-Squared or KS tests [Ref 1]).
- **FR-IMG-08:** The system shall compare the calculated distance to the configured threshold to classify the image.

### 2.3 Audio Analysis Requirements
- **FR-AUD-01:** The system shall load audio files.
- **FR-AUD-02:** The system shall segment the audio signal into overlapping frames (e.g., frame length 2048, hop length 512).
- **FR-AUD-03:** The system shall apply a window function (e.g., Hamming) to each frame.
- **FR-AUD-04:** The system shall apply the 1D Discrete Cosine Transform (DCT) (type II, ortho-normalized) to each windowed frame. (Extending the principle from image analysis).
- **FR-AUD-05:** The system shall extract the absolute values of DCT coefficients, optionally excluding initial low-frequency coefficients (e.g., skip first 10).
- **FR-AUD-06:** The system shall extract the leading digit (1-9) from each selected non-zero DCT coefficient.
- **FR-AUD-07:** The system shall compute the frequency distribution of these leading digits across all frames.
- **FR-AUD-08:** The system shall calculate the Euclidean distance between the observed frequency distribution and the theoretical Benford's Law distribution.
- **FR-AUD-09:** The system shall compare the calculated distance to the configured threshold to classify the audio.

### 2.4 Video Analysis Requirements
- **FR-VID-01:** The system shall load video files.
- **FR-VID-02:** The system shall allow configuration of the number of frames to sample (`num_frames`).
- **FR-VID-03:** The system shall extract a specified number of frames, sampled evenly throughout the video's duration.
- **FR-VID-04:** For each sampled frame, the system shall perform the image analysis process (FR-IMG-01 to FR-IMG-07) to calculate a Benford distance for that frame.
- **FR-VID-05:** The system shall calculate the average Benford distance across all successfully analyzed frames.
- **FR-VID-06:** (Optional) The system shall provide an option (`include_audio`) to extract the audio track from the video.
- **FR-VID-07:** (Optional) If audio analysis is included, the system shall perform the audio analysis process (FR-AUD-01 to FR-AUD-08) on the extracted audio track.
- **FR-VID-08:** (Optional) If audio analysis is included, the final classification shall be based on whether the *maximum* of the average video frame distance and the audio distance exceeds the threshold.
- **FR-VID-09:** If audio analysis is not included or fails, the classification shall be based solely on the average video frame distance compared to the threshold.
- **FR-VID-10:** Temporary files created during audio extraction shall be handled appropriately (e.g., deleted after use).

## 3. Non-Functional Requirements

### 3.1 Performance
- **NFR-PERF-01:** Video analysis performance will depend on video length, resolution, and the number of frames sampled. Frame sampling should be used to keep analysis time reasonable.
- **NFR-PERF-02:** Audio analysis performance will depend on audio duration and sample rate.
- **NFR-PERF-03:** Resource usage (CPU, Memory) should be monitored, especially for large media files or long videos. DCT is noted to be computationally less complex than DFT/FFT [Ref 1].

### 3.2 Accuracy & Reliability
- **NFR-ACC-01:** The accuracy of the detector is dependent on the chosen threshold and the degree to which deepfake generation methods disrupt Benford's Law distribution in DCT coefficients. GAN-generated images are expected to show significant deviation [Ref 1].
- **NFR-ACC-02:** The default threshold (0.02) is preliminary, supported by observations like those in [Ref 1], but *requires tuning and validation* using a diverse, labeled dataset of genuine and deepfake media. As stated in [Ref 1], establishing a definitive threshold is a key challenge and area for future work.
- **NFR-REL-01:** The system should reliably process supported media formats handled by the underlying libraries (OpenCV, Librosa, MoviePy).
- **NFR-REL-02:** The system should return a deterministic result for the same input file and configuration.

### 3.3 Maintainability
- **NFR-MAIN-01:** The code shall be written in Python 3.x.
- **NFR-MAIN-02:** The code should be modular, with separate functions for image, audio, and video processing, as well as helper functions (e.g., for distance calculation).
- **NFR-MAIN-03:** Code should be documented with comments explaining key steps, especially the mathematical transformations, Benford's Law application, and justifications for choices (e.g., DCT, Euclidean distance).

### 3.4 Usability
- **NFR-USE-01:** The system will be used programmatically via Python function calls. No graphical user interface is required.

## 4. Technical Requirements

### 4.1 Software Requirements
- **TR-SW-01:** Programming Language: Python (Version 3.7 or higher recommended).
- **TR-SW-02:** Core Libraries:
    - `opencv-python`: For image loading, processing (grayscale conversion, `cv2.dct`), and video frame extraction.
    - `numpy`: For numerical operations (arrays, math functions, logarithms, distance calculation).
    - `librosa`: For audio loading, framing, and utility functions.
    - `scipy`: For potential use of `scipy.fftpack.dct` (especially if needed for audio variant) or other statistical functions.
    - `moviepy`: For video file handling, specifically audio extraction.
- **TR-SW-03:** Package Management: `pip` for installing dependencies.

### 4.2 Hardware Requirements
- **TR-HW-01:** Standard desktop or server hardware capable of running Python and the specified libraries. Requirements will scale with the size and complexity of media files being processed.

### 4.3 Data Requirements
- **TR-DATA-01:** Input data consists of file paths to image, audio, or video files in formats supported by OpenCV, Librosa, and MoviePy (e.g., JPG, PNG, WAV, MP3, MP4).
- **TR-DATA-02:** A labeled dataset containing both genuine and known deepfake examples (images, audio, video) is *essential* for threshold tuning and validation, as highlighted by the limitations discussed in [Ref 1].

## 5. Assumptions and Constraints

- **A-01:** DCT coefficients of natural/genuine media tend to follow Benford's Law distribution more closely than those of artificially generated/manipulated media (deepfakes). This is supported by the findings in [Ref 1].
- **A-02:** The Discrete Cosine Transform is an effective domain for revealing Benford-like distributions or deviations thereof in multimedia signals, chosen for its properties and performance over DFT [Ref 1].
- **A-03:** Euclidean distance is a suitable metric for quantifying the deviation between observed and expected Benford distributions, chosen for its sensitivity [Ref 1].
- **C-01:** The effectiveness of this method may vary significantly depending on the specific deepfake generation technique used. Some techniques might preserve or even mimic natural statistical properties.
- **C-02:** Media files that have undergone heavy compression or multiple processing steps might exhibit deviations from Benford's Law even if genuine, potentially leading to false positives.
- **C-03:** The detector relies solely on the statistical analysis described; it does not incorporate visual artifact detection, semantic analysis, or other deepfake detection methods. [Ref 1] recommends combining methods for better results.
- **C-04:** Performance for very large video files might be a constraint; frame sampling is necessary.
- **C-05:** **Threshold Limitation:** There is no universally validated threshold value. The chosen default requires empirical tuning, and achieving high accuracy relies heavily on this calibration step, as identified in [Ref 1].

## 6. Future Considerations / Enhancements

- Develop a systematic method for threshold tuning using a diverse and representative labeled dataset.
- Integrate this Benford's Law feature with other detection techniques (e.g., visual inconsistencies, AI/ML models using this distance as a feature) for improved robustness and accuracy, as suggested in [Ref 1].
- Optimize performance, particularly for video processing.
- Develop a user interface (command-line or graphical) for easier use.
- Investigate the application of Benford's Law to other transforms or data representations (e.g., wavelet transforms).
- Evaluate robustness against different types of compression and file formats more thoroughly.
- Explore possibilities for devising alternative or modified transform functions that might enhance the conformity of natural media to Benford's Law, as suggested as future work in [Ref 1].