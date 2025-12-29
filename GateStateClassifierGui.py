#!/usr/bin/env python3
"""
Gate Classifier GUI Application
Displays images from assets folder and allows classification as open/closed gate
"""

import sys
import os
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QPixmap, QImage


class GateStateClassifierGui(QMainWindow):
    def __init__(self, folder_path=None):
        super().__init__()
        self.assets_folder = Path(folder_path) if folder_path else Path("assets")
        self.image_files = []
        self.current_index = 0
        self.classifications = {}  # Store classifications: {image_path: "open"/"close"}
        
        self.init_ui()
        self.load_images()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Gate Classifier")
        self.setMinimumSize(800, 600)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Image display label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.image_label.setText("No images found")
        main_layout.addWidget(self.image_label)
        
        # Status label
        self.status_label = QLabel("No images loaded")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(self.status_label)
        
        # Button layout
        button_layout = QHBoxLayout()
        
        # Previous button
        self.prev_button = QPushButton("◀ Previous")
        self.prev_button.clicked.connect(self.previous_image)
        self.prev_button.setEnabled(False)
        button_layout.addWidget(self.prev_button)
        
        # Open gate button
        self.open_button = QPushButton("Open Gate")
        self.open_button.clicked.connect(lambda: self.classify_image("open"))
        self.open_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.open_button.setEnabled(False)
        button_layout.addWidget(self.open_button)
        
        # Close gate button
        self.close_button = QPushButton("Close Gate")
        self.close_button.clicked.connect(lambda: self.classify_image("close"))
        self.close_button.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
        self.close_button.setEnabled(False)
        button_layout.addWidget(self.close_button)
        
        # Next button
        self.next_button = QPushButton("Next ▶")
        self.next_button.clicked.connect(self.next_image)
        self.next_button.setEnabled(False)
        button_layout.addWidget(self.next_button)
        
        main_layout.addLayout(button_layout)
        
        # Folder selection button
        folder_layout = QHBoxLayout()
        self.folder_button = QPushButton("Select Assets Folder")
        self.folder_button.clicked.connect(self.select_folder)
        folder_layout.addWidget(self.folder_button)
        folder_layout.addStretch()
        main_layout.addLayout(folder_layout)
        
    def select_folder(self):
        """Allow user to select a different assets folder"""
        folder = QFileDialog.getExistingDirectory(self, "Select Assets Folder")
        if folder:
            self.assets_folder = Path(folder)
            self.load_images()
    
    def load_images(self):
        """Load all unclassified image files from the assets folder recursively"""
        if not self.assets_folder.exists():
            QMessageBox.warning(self, "Folder Not Found", 
                              f"Assets folder not found: {self.assets_folder}\nPlease select a folder.")
            return
        
        # Supported image formats
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        
        # Recursively find all image files, but filter out already classified ones
        self.image_files = [
            str(p) for p in self.assets_folder.rglob('*')
            if p.suffix.lower() in image_extensions
            and not p.stem.endswith("_open")
            and not p.stem.endswith("_closed")
        ]
        
        # Sort for consistent ordering
        self.image_files.sort()
        
        if not self.image_files:
            self.image_label.setText("No unclassified images found")
            self.status_label.setText("All images have been classified or no images found in assets folder")
            self.open_button.setEnabled(False)
            self.close_button.setEnabled(False)
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return
        
        self.current_index = 0
        self.update_ui()
        
    def update_ui(self):
        """Update the UI to show the current image"""
        if not self.image_files:
            return
        
        image_path = self.image_files[self.current_index]
        
        # Load and display image
        pixmap = QPixmap(image_path)
        
        if pixmap.isNull():
            self.image_label.setText(f"Failed to load image:\n{os.path.basename(image_path)}")
            return
        
        # Scale image to fit label while maintaining aspect ratio
        label_size = self.image_label.size()
        scaled_pixmap = pixmap.scaled(
            label_size.width() - 20,
            label_size.height() - 20,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
        
        # Update status
        filename = os.path.basename(image_path)
        # Check filename for existing classification suffix
        path_obj = Path(image_path)
        stem = path_obj.stem
        if stem.endswith("_open"):
            current_class = "open"
        elif stem.endswith("_closed"):
            current_class = "close"
        else:
            current_class = self.classifications.get(image_path, "Not classified")
        
        self.status_label.setText(
            f"Image {self.current_index + 1} of {len(self.image_files)}: {filename} | "
            f"Classification: {current_class if current_class != 'Not classified' else 'Not classified'}"
        )
        
        # Update button states
        self.prev_button.setEnabled(self.current_index > 0)
        self.next_button.setEnabled(self.current_index < len(self.image_files) - 1)
        self.open_button.setEnabled(True)
        self.close_button.setEnabled(True)
        
        # Highlight button if already classified
        if current_class == "open":
            self.open_button.setStyleSheet("background-color: #2E7D32; color: white; font-weight: bold; padding: 10px;")
            self.close_button.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
        elif current_class == "close":
            self.open_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
            self.close_button.setStyleSheet("background-color: #C62828; color: white; font-weight: bold; padding: 10px;")
        else:
            self.open_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
            self.close_button.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
    
    def classify_image(self, classification):
        """Classify the current image as open or close and rename the file"""
        if not self.image_files:
            return
        
        image_path = Path(self.image_files[self.current_index])
        
        # Check if file already has a suffix
        stem = image_path.stem
        suffix_to_add = "_open" if classification == "open" else "_closed"
        
        # Remove existing suffix if present
        if stem.endswith("_open"):
            stem = stem[:-5]  # Remove "_open"
        elif stem.endswith("_closed"):
            stem = stem[:-7]  # Remove "_closed"
        
        # Create new filename with suffix
        new_stem = stem + suffix_to_add
        new_path = image_path.parent / f"{new_stem}{image_path.suffix}"
        
        # Rename the file
        try:
            if image_path.exists():
                image_path.rename(new_path)
                # Remove the classified image from the list (since it's now classified)
                self.image_files.pop(self.current_index)
                self.classifications[str(new_path)] = classification
                
                # Adjust current_index if we removed the last item
                if self.current_index >= len(self.image_files):
                    self.current_index = max(0, len(self.image_files) - 1)
            else:
                QMessageBox.warning(self, "File Not Found", 
                                  f"Could not find file: {image_path}")
                return
        except Exception as e:
            QMessageBox.critical(self, "Rename Error", 
                               f"Failed to rename file:\n{str(e)}")
            return
        
        # Update UI - if no more images, show message
        if not self.image_files:
            self.image_label.setText("All images have been classified!")
            self.status_label.setText("No unclassified images remaining")
            self.open_button.setEnabled(False)
            self.close_button.setEnabled(False)
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
        else:
            # After removing the current image, we're already at the next one (or at the end)
            # Just update the UI to show the current image
            self.update_ui()
    
    def next_image(self):
        """Move to the next image"""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.update_ui()
    
    def previous_image(self):
        """Move to the previous image"""
        if self.current_index > 0:
            self.current_index -= 1
            self.update_ui()
    
    def resizeEvent(self, event):
        """Handle window resize to update image scaling"""
        super().resizeEvent(event)
        if self.image_files:
            self.update_ui()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Gate State Classifier GUI")
    parser.add_argument('folder', nargs='?', default='assets', help='Path to folder containing images to classify')
    args = parser.parse_args()
    
    # Check if the folder exists
    folder_path = Path(args.folder)
    if not folder_path.exists():
        print(f"Error: Folder '{args.folder}' does not exist.")
        sys.exit(1)
    
    if not folder_path.is_dir():
        print(f"Error: '{args.folder}' is not a directory.")
        sys.exit(1)
    
    app = QApplication(sys.argv)
    window = GateStateClassifierGui(folder_path=args.folder)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

