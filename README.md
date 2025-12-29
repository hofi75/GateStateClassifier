# Gate State Classifier

A machine learning-based system for classifying gate states (open/closed) using computer vision and logistic regression.

## Overview

This project provides two interfaces for gate state classification:

1. **Command-line Interface (CLI)**: Process single images or batch test directories
2. **Graphical User Interface (GUI)**: Interactive image classifier with manual labeling

## Features

- **Machine Learning Model**: Histogram of Oriented Gradients (HOG) feature extraction with logistic regression
- **Model Persistence**: Trained models saved as pickle files for reuse
- **Batch Testing**: Recursively process directories with automated validation
- **GUI Classification Tool**: User-friendly interface for manual image labeling
- **Docker Support**: Containerized application for easy deployment
- **Verbose Logging**: Optional detailed output for debugging

## Project Structure

```
gate_checker/
├── gate_checker_ml_learn.py      # Main ML classifier script
├── GateStateClassifierGui.py      # GUI application
├── gate_checker.py                # Additional utilities
├── Dockerfile                     # Docker configuration
├── requirements.txt               # Python dependencies
├── assets/                        # Training and test images
└── README.md                      # This file
```

## Installation

### Requirements

- Python 3.12+
- Virtual environment (recommended)

### Setup

```bash
# Clone the repository
cd gate_checker

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Command-Line Interface

#### Classify a single image:
```bash
python gate_checker_ml_learn.py /path/to/image.jpg
```

#### Test a directory recursively:
```bash
python gate_checker_ml_learn.py /path/to/test/directory
```

#### Default test (assets directory):
```bash
python gate_checker_ml_learn.py
```

#### Verbose output:
```bash
python gate_checker_ml_learn.py /path/to/image.jpg -v
```

### Graphical User Interface

```bash
python GateStateClassifierGui.py
```

This opens an interactive GUI where you can:
- Select an assets folder
- View images one by one
- Classify images as "Open Gate" or "Close Gate"
- Navigate through images with Previous/Next buttons
- Automatically rename files with classification suffixes

## Model Training

The model automatically trains on the first run if no trained model exists. Training data should be placed in the `assets` directory with filenames indicating the state:
- Images ending in `_open.jpg` are labeled as open gates
- Images ending in `_closed.jpg` are labeled as closed gates
- Other `.jpg` files are considered unclassified

Training creates `gate_state_pipeline.pkl` which is reused for subsequent predictions.

## Docker

### Build the image:
```bash
docker build -t gabor/gate_checker -f Dockerfile .
```

### Run the container:
```bash
docker run -v $(pwd)/assets/test:/assets/test gabor/gate_checker
```

## Configuration

The classifier uses the following default parameters (configurable in code):
- **Probability Threshold**: 0.8
- **Crop Region**: 81-94% horizontally, 0-10% vertically
- **Rotation Angle**: 34 degrees
- **HOG Orientations**: 9
- **Cell Size**: 8×8 pixels
- **Block Size**: 2×2 cells

## Output

### CLI Output Format
```
filename.jpg: OPEN
another_file.jpg: CLOSED
```

### Verbose Output Includes
- Image loading messages
- Raw prediction probabilities
- Classification reports during training
- Detailed feature extraction information

## .gitignore

The following files are automatically excluded from version control:
- `assets/` directory (training/test images)
- `*.pkl` files (trained models)
- `__pycache__/` and Python cache files
- Virtual environment directories

## Requirements

See `requirements.txt` for a complete list of dependencies:
- OpenCV (cv2)
- scikit-image
- scikit-learn
- NumPy
- joblib
- PyQt6 (for GUI)

## License

[Add your license information here]

## Contributing

[Add contribution guidelines if applicable]
