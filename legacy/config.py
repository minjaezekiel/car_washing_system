"""
Configuration settings for the Car Wash Monitoring System
"""

import os
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    """Configuration class for the car wash system"""
    
    # Camera settings
    CAMERA_ID: int = 0  # Default camera (0 for built-in webcam)
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    FRAME_RATE: int = 30
    
    # Detection settings
    CONFIDENCE_THRESHOLD: float = 0.5
    NMS_THRESHOLD: float = 0.4
    DETECTION_INTERVAL: int = 30  # Frames between detections
    MIN_CAR_AREA: int = 5000  # Minimum area to consider as a car
    PARKING_TIMEOUT: int = 10  # Seconds before considering car parked
    
    # File paths
    BASE_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"
    SNAPSHOTS_DIR: Path = DATA_DIR / "snapshots"
    DATABASE_PATH: Path = DATA_DIR / "car_wash.db"
    CSV_PATH: Path = DATA_DIR / "car_records.csv"
    
    # YOLO model paths (using COCO pre-trained model)
    MODEL_WEIGHTS: str = str(MODELS_DIR / "yolov3.weights")
    MODEL_CONFIG: str = str(MODELS_DIR / "yolov3.cfg")
    CLASS_NAMES: str = str(MODELS_DIR / "coco.names")
    
    # Car wash pricing
    BASE_CHARGE: float = 10.00  # Base charge per car
    MINUTE_RATE: float = 2.50  # Per minute after first 5 minutes
    
    def __post_init__(self):
        """Create necessary directories"""
        self.DATA_DIR.mkdir(exist_ok=True)
        self.MODELS_DIR.mkdir(exist_ok=True)
        self.SNAPSHOTS_DIR.mkdir(exist_ok=True)
        
        # Download model files if they don't exist
        self._download_model_files()
    
    def _download_model_files(self):
        """Download YOLO model files if not present"""
        import urllib.request
        
        model_files = {
            self.MODEL_WEIGHTS: "https://pjreddie.com/media/files/yolov3.weights",
            self.MODEL_CONFIG: "https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg?raw=true",
            self.CLASS_NAMES: "https://github.com/pjreddie/darknet/blob/master/data/coco.names?raw=true"
        }
        
        for file_path, url in model_files.items():
            if not os.path.exists(file_path):
                print(f"Downloading {file_path}...")
                try:
                    urllib.request.urlretrieve(url, file_path)
                except Exception as e:
                    print(f"Error downloading {url}: {e}")
                    print("Please download manually and place in models/ directory")

# Global configuration instance
config = Config()