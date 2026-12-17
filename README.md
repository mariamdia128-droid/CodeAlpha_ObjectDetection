# AI Object Detection and Tracking

## Project Overview

A computer vision desktop application developed for the CodeAlpha AI Internship (Task 4).

The application uses a pre-trained YOLO11 model and ByteTrack to detect, classify, count, and track objects in real time using a webcam or uploaded video.

## Features

- Real-time object detection
- Multi-object tracking with unique tracking IDs
- Bounding boxes and confidence scores
- Motion trail visualization
- Real-time object counting and classification statistics
- Live webcam support
- Video file upload and analysis
- Start and Stop controls
- Customizable display settings
- Dark, Light, and System themes
- Responsive desktop graphical user interface
- About Developer section

## Technologies Used

- Python
- OpenCV
- Ultralytics YOLO11
- ByteTrack
- PyTorch
- CustomTkinter
- Pillow
- Multithreading

## Project Structure

- main.py - Graphical user interface
- vision.py - Video processing, detection and tracking
- detection.py - Basic object detection
- tracking.py - Object tracking and counting prototype
- about.py - Developer information
- requirements.txt - Required libraries
- .gitignore - Excluded files

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

An internet connection may be required on the first run to download the pre-trained YOLO11n model weights.

## How to Use

1. Launch the application.
2. Select Live Webcam or Upload Video.
3. Click Start to begin analysis.
4. Customize the display settings.
5. View the live object statistics.
6. Click Stop to end the analysis.

## Model Limitations

Detection accuracy depends on lighting, object visibility, image resolution, and model capabilities. Tracking IDs may change when objects are temporarily lost.

## Privacy

Video processing is performed locally on the user's device. Personal recordings are not included in this repository.

## Developer

**Mariam Dia**

Communication Engineering Student

CodeAlpha Artificial Intelligence Internship

## Acknowledgments

Developed as Task 4 of the CodeAlpha AI Internship using the Ultralytics YOLO11 model, ByteTrack, and OpenCV.
