# People Counting System

## Overview
A computer vision system that counts people passing through a specific point in a corridor using YOLOv4-tiny for person detection and custom tracking logic.

## Prerequisites
- Python 3.8+
- Linux system (Ubuntu/Debian recommended)

## Installation

### 1. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

#### For Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install Python dependencies
```bash
pip install opencv-python numpy
```

### 3. Download YOLO files
```bash
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights
wget https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg
```

## Project Structure
```
people-counting/
├── people_counter.py      # Main counting script
├── input_video.mp4       # input video 
├── yolov4-tiny.weights   # YOLO weights file
└── yolov4-tiny.cfg      # YOLO configuration file
```

## Configuration
The following parameters in `people_counter.py` can be modified to match your scenario:

```python
# Counting point coordinates
count_point_x = 768
count_point_y = 712

# Detection settings
detection_radius = 30        # Detection area radius in pixels
min_frames_before_counting = 5   # Minimum frames to track before counting
max_matching_distance = 150      # Maximum pixel distance for tracking
```

## Usage
1. Place your input video in the project directory as `input_video.mp4`
2. Run the counter:
```bash
python people_counter.py
```

## Visual Indicators
- Green circle: Detection area
- Red dot: Counting point
- Green text: Person IDs and count
- Red dots: Tracked person positions

## Controls
- Press 'q' to quit the application
- Count is displayed in the top-left corner

## Output
The processed video will be saved as `output_video.mp4` in the project directory.

## How It Works
1. Uses YOLOv4-tiny to detect people in each frame
2. Tracks detected people using position-based matching
3. Counts people when they enter the detection radius
4. Prevents double counting using unique IDs and tracking

## Limitations
- Best suited for side-view corridor scenarios
- Requires consistent lighting
- May need parameter adjustment for different camera angles
- Designed for single-direction counting
- Face detection is unreliable due to various viewing angles
- Multiple IDs may be created for the same person if tracking is lost
- Small objects (like garbage bins) may be misidentified as people without proper height thresholds
- Performance depends on the camera's perspective and placement
- Tracking can be inconsistent when people walk close together
- System may need recalibration for different corridor layouts
- Initial position of people in frame can affect counting accuracy
