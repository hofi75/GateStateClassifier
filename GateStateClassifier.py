from numpy import array, allclose
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
import os
import argparse


class GateStateClassifier:
    """A machine learning-based gate state classifier."""
    
    def __init__(self, model_path: str = 'gate_state_pipeline.pkl', 
                 prob_threshold: float = 0.8,
                 verbose: bool = False):
        """
        Initialize the GateStateClassifier.
        
        :param model_path: Path to the trained model file
        :param prob_threshold: Probability threshold for classification
        """
        self.model_path = model_path
        self.prob_threshold = prob_threshold
        self.model = None
        self.training_directory = 'assets'
        self.crop_left_top = (81, 0)
        self.crop_right_bottom = (94, 10)
        self.crop_angle = 34.0
        self.crop_scale = 1.0
        self.verbose = verbose

    def _log(self, message):
        """Print message to stdout if verbose mode is enabled."""
        if self.verbose:
            print(message)

    @staticmethod
    def extract_features(img):
        """
        Extract features using Histogram of Oriented Gradients (HOG).
        
        :param img: Input image
        :return: Feature vector
        """
        features = hog(
            img,
            orientations=9,  # Number of orientation bins
            pixels_per_cell=(8, 8),  # Size of each cell in pixels
            cells_per_block=(2, 2),  # Number of cells per block
            block_norm="L2-Hys"  # Normalization method for blocks
        )
        return features

    def get_image(self, image_path, 
                  left_top=None, right_bottom=None,
                  angle=None, scale=None):
        """
        Load and preprocess an image.
        
        :param image_path: Path to the image file
        :param left_top: Tuple (x, y) representing the top-left corner of the crop region as a percentage of the image size
        :param right_bottom: Tuple (x, y) representing the bottom-right corner of the crop region as a percentage of the image size
        :param angle: Rotation angle in degrees
        :param scale: Scaling factor
        :return: Preprocessed image
        """
        left_top = left_top or self.crop_left_top
        right_bottom = right_bottom or self.crop_right_bottom
        angle = angle if angle is not None else self.crop_angle
        scale = scale if scale is not None else self.crop_scale

        self._log(f"Loading image: {image_path}")
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")

        if angle != 0.0:
            height, width = img.shape[:2]
            M = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (width, height))

        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.normalize(
            img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        ret, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        height, width = img.shape[:2]
        x_start = int(float(width) * left_top[0] / 100)
        y_start = int(float(height) * left_top[1] / 100)
        x_end = int(float(width) * right_bottom[0] / 100)
        y_end = int(float(height) * right_bottom[1] / 100)

        # Clamp coordinates to image bounds
        x_start = max(0, x_start)
        y_start = max(0, y_start)
        x_end = min(width, x_end)
        y_end = min(height, y_end)

        if x_start >= x_end or y_start >= y_end:
            raise ValueError(f"Invalid crop coordinates: {x_start},{y_start},{x_end},{y_end}")

        img = img[y_start:y_end, x_start:x_end]
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        img = cv2.filter2D(img, -1, kernel)
        # cv2.imshow('Template', img)
        # cv2.waitKey(0)

        return img

    def train_classifier(self, directory, X, y):
        """
        Train a classifier using images in the specified directory.
        
        :param directory: Directory containing training images
        :param X: List to store feature vectors
        :param y: List to store labels
        """
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.endswith(".jpg"):
                    img = self.get_image(entry.path)
                    features = self.extract_features(img)
                    X.append(features)
                    label = "closed" if entry.name.endswith("_closed.jpg") else "open"
                    y.append(1 if label == "closed" else 0)

    def learn(self) -> Pipeline:
        """
        Learn a machine learning pipeline for gate state classification.
        
        :return: Trained pipeline
        """
        X = []   # Feature vectors
        y = []   # Labels

        self.train_classifier(self.training_directory, X, y)

        if len(X) == 0:
            raise RuntimeError(f"No training images found in '{self.training_directory}' directory")

        X = np.array(X)
        y = np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            stratify=y,
            random_state=42
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=2000, class_weight='balanced'))
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        self._log(classification_report(y_test, y_pred))

        joblib.dump(pipeline, self.model_path)
        self.model = pipeline

        return pipeline

    def predict_gate_state(self, image_path, model=None, prob_threshold: float = None):
        """
        Predict the gate state for a given image.
        
        :param image_path: Path to the image file
        :param model: Trained machine learning model (optional)
        :param prob_threshold: Probability threshold for classification
        :return: Predicted gate state (0 for closed, 1 for open, -1 if undecidable)
        """
        prob_threshold = prob_threshold or self.prob_threshold
        
        img = self.get_image(image_path)
        features = self.extract_features(img)

        if model is None:
            model = self.model
            if model is None:
                if os.path.exists(self.model_path):
                    model = joblib.load(self.model_path)
                    self.model = model
                else:
                    raise RuntimeError("Model not found. Run training first (learn()).")

        probs = model.predict_proba([features])[0]
        self._log(f"Raw prediction (probabilities): {probs}")
        # by training labels: 0=open, 1=closed
        prob_open, prob_closed = probs[0], probs[1]

        if prob_closed >= prob_threshold:
            state = "CLOSED"
        elif prob_open >= prob_threshold:
            state = "OPEN"
        else:
            pred = model.predict([features])[0]
            state = "CLOSED" if pred == 1 else "OPEN"

        self._log(f"Predicted gate state for {image_path}: {state}")
        return state

    def test_in_folder(self, directory, model=None):
        """
        Test the machine learning pipeline on images in a directory recursively.
        
        :param directory: Directory containing test images
        :param model: Trained machine learning model (optional)
        """
        for root, dirs, files in os.walk(directory):
            for filename in files:
                if filename.endswith(".jpg"):
                    filepath = os.path.join(root, filename)
                    state = self.predict_gate_state(filepath, model=model)
                    print(f"{filename}: {state}")
                    if filename.endswith("_closed.jpg"):
                        assert state == "CLOSED", f"Expected CLOSED for {filename}, got {state}"
                    else:
                        assert state == "OPEN", f"Expected OPEN for {filename}, got {state}"



def main():
    parser = argparse.ArgumentParser(description="Gate State Classification")
    parser.add_argument('file', nargs='?', default='/assets', help='Path to image file to check for gate state')
    parser.add_argument('-v', '--verbose', action='store_true', help='Print verbose output')
    
    args = parser.parse_args()

    # Check if the specified file or directory exists
    if not os.path.exists(args.file):
        print(f"Error: File or directory '{args.file}' does not exist.")
        return

    # Initialize the GateStateClassifier
    gate_checker = GateStateClassifier(verbose=args.verbose)

    # Load or train the model
    if not os.path.exists(gate_checker.model_path):
        gate_checker.learn()
    else:
        gate_checker.model = joblib.load(gate_checker.model_path)

    # If a file is specified, check that file or directory
    if args.file:
        if os.path.isdir(args.file):
            gate_checker.test_in_folder(args.file, model=gate_checker.model)
        else:
            state = gate_checker.predict_gate_state(args.file, model=gate_checker.model)
            print(f"{state}")
    else:
        print("No file specified. Use -h for help.")

if __name__ == "__main__":
    main()