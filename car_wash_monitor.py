"""
Car Wash Monitoring System - macOS Compatible Version
"""

import cv2
import numpy as np
from datetime import datetime, timedelta
import time
import threading
import queue
import warnings
import sqlite3
import csv
from pathlib import Path
import os

warnings.filterwarnings('ignore')

class CarWashMonitorMac:
    """Mac-compatible car wash monitoring system"""
    
    def __init__(self):
        # Setup paths
        self.base_dir = Path(__file__).parent
        self.data_dir = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"
        self.snapshots_dir = self.data_dir / "snapshots"
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.snapshots_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        
        # Database paths
        self.db_path = self.data_dir / "car_wash.db"
        self.csv_path = self.data_dir / "car_records.csv"
        
        # Initialize
        self.camera = None
        self.is_running = False
        self.parking_sessions = {}
        self.car_counter = 0
        self.frame_queue = queue.Queue(maxsize=1)
        
        # Setup database
        self.setup_database()
        
        # Load detection model
        self.load_detection_model()
        
        # Tracking
        self.detection_counter = 0
        self.last_summary_time = time.time()
        self.previous_frame = None
        
        # Settings
        self.camera_id = 0
        self.camera_width = 1280
        self.camera_height = 720
        self.detection_interval = 30
        self.min_car_area = 5000
        self.parking_timeout = 10
        self.base_charge = 10.00
        self.minute_rate = 2.50
    
    def setup_database(self):
        """Setup SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS car_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                total_time_minutes REAL,
                charge_amount REAL,
                snapshot_path TEXT,
                car_detected INTEGER DEFAULT 1,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        print(f"Database initialized: {self.db_path}")
    
    def load_detection_model(self):
        """Load car detection model - using Haar cascade for macOS compatibility"""
        print("Loading car detection model...")
        
        # Try to load YOLO first
        yolo_weights = self.models_dir / "yolov3.weights"
        yolo_config = self.models_dir / "yolov3.cfg"
        yolo_names = self.models_dir / "coco.names"
        
        if yolo_weights.exists() and yolo_config.exists():
            try:
                self.net = cv2.dnn.readNet(str(yolo_weights), str(yolo_config))
                # Force CPU usage on macOS
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                
                # Load class names
                with open(yolo_names, 'r') as f:
                    self.classes = [line.strip() for line in f.readlines()]
                
                self.detection_method = "yolo"
                print("✓ YOLO model loaded (using CPU)")
                
            except Exception as e:
                print(f"YOLO failed: {e}, using Haar cascade instead")
                self.detection_method = "haar"
        else:
            print("YOLO model files not found, using Haar cascade")
            self.detection_method = "haar"
        
        # Load Haar cascade as fallback
        if self.detection_method == "haar":
            cascade_path = cv2.data.haarcascades + 'haarcascade_car.xml'
            if os.path.exists(cascade_path):
                self.car_cascade = cv2.CascadeClassifier(cascade_path)
                print("✓ Haar cascade loaded for car detection")
            else:
                # Try to download or use alternative
                print("⚠ Haar cascade not found, using motion detection")
                self.detection_method = "motion"
    
    def detect_cars(self, frame):
        """Detect cars using available method"""
        if self.detection_method == "yolo":
            return self.detect_cars_yolo(frame)
        elif self.detection_method == "haar":
            return self.detect_cars_haar(frame)
        else:
            return self.detect_cars_motion(frame)
    
    def detect_cars_yolo(self, frame):
        """Detect cars using YOLO"""
        height, width = frame.shape[:2]
        
        # Prepare image
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        
        # Get output layer names
        layer_names = self.net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        outputs = self.net.forward(output_layers)
        
        boxes = []
        confidences = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Only detect cars (class_id=2 for COCO dataset)
                if confidence > 0.5 and class_id == 2:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
        
        # Apply Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        detected_cars = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                detected_cars.append({
                    'bbox': (x, y, w, h),
                    'confidence': confidences[i],
                    'area': w * h
                })
        
        return detected_cars
    
    def detect_cars_haar(self, frame):
        """Detect cars using Haar cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cars = self.car_cascade.detectMultiScale(gray, 1.1, 3, minSize=(100, 100))
        
        detected_cars = []
        for (x, y, w, h) in cars:
            detected_cars.append({
                'bbox': (x, y, w, h),
                'confidence': 0.8,  # Haar doesn't provide confidence
                'area': w * h
            })
        
        return detected_cars
    
    def detect_cars_motion(self, frame):
        """Detect cars using motion detection"""
        if self.previous_frame is None:
            self.previous_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return []
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        
        # Dilate to fill gaps
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_cars = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_car_area:
                x, y, w, h = cv2.boundingRect(contour)
                detected_cars.append({
                    'bbox': (x, y, w, h),
                    'confidence': 0.7,
                    'area': area
                })
        
        self.previous_frame = gray
        return detected_cars
    
    def capture_snapshot(self, frame, car_id):
        """Capture and save a snapshot"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"car_{car_id}_{timestamp}.jpg"
        filepath = self.snapshots_dir / filename
        
        cv2.imwrite(str(filepath), frame)
        return str(filepath)
    
    def add_car_record(self, snapshot_path=None):
        """Add car record to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        entry_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute(
            'INSERT INTO car_records (entry_time, snapshot_path) VALUES (?, ?)',
            (entry_time, snapshot_path)
        )
        
        car_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return car_id
    
    def update_car_exit(self, car_id):
        """Update exit time and calculate charge"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get entry time
        cursor.execute('SELECT entry_time FROM car_records WHERE id = ?', (car_id,))
        result = cursor.fetchone()
        
        if result:
            entry_time_str = result[0]
            exit_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # Parse times
            entry_time = datetime.strptime(entry_time_str, '%Y-%m-%d %H:%M:%S')
            exit_time_dt = datetime.strptime(exit_time, '%Y-%m-%d %H:%M:%S')
            
            # Calculate duration
            duration = (exit_time_dt - entry_time).total_seconds() / 60
            
            # Calculate charge
            if duration <= 5:
                charge = self.base_charge
            else:
                charge = self.base_charge + ((duration - 5) * self.minute_rate)
            
            # Update record
            cursor.execute(
                '''UPDATE car_records 
                   SET exit_time = ?, total_time_minutes = ?, charge_amount = ?
                   WHERE id = ?''',
                (exit_time, duration, charge, car_id)
            )
            
            conn.commit()
            conn.close()
            return duration, charge
        
        conn.close()
        return None, None
    
    def save_to_csv(self):
        """Export to CSV"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, plate_number, entry_time, exit_time, 
                   total_time_minutes, charge_amount, snapshot_path
            FROM car_records
            ORDER BY entry_time DESC
        ''')
        
        records = cursor.fetchall()
        conn.close()
        
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['ID', 'Plate Number', 'Entry Time', 'Exit Time', 
                           'Duration (min)', 'Charge ($)', 'Snapshot Path'])
            
            for record in records:
                writer.writerow(record)
        
        print(f"Records saved to {self.csv_path}")
    
    def get_daily_summary(self):
        """Get today's summary"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        today = datetime.now().strftime('%Y-%m-%d')
        
        cursor.execute('''
            SELECT COUNT(*) as total_cars, 
                   COALESCE(SUM(charge_amount), 0) as total_revenue,
                   COALESCE(AVG(total_time_minutes), 0) as avg_time
            FROM car_records 
            WHERE DATE(entry_time) = ? AND exit_time IS NOT NULL
        ''', (today,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'total_cars': result[0],
                'total_revenue': result[1] or 0,
                'average_time': result[2] or 0
            }
        
        return {'total_cars': 0, 'total_revenue': 0, 'average_time': 0}
    
    def process_frame(self, frame):
        """Process frame for car detection"""
        detected_cars = self.detect_cars(frame)
        current_time = datetime.now()
        
        # Check each detected car
        car_positions = []
        for car in detected_cars:
            x, y, w, h = car['bbox']
            
            # Check if this is a new car or existing one
            is_new_car = True
            for session_id, session in self.parking_sessions.items():
                if 'exit_time' not in session or session['exit_time'] is None:
                    # Simple position matching
                    session_x, session_y, session_w, session_h = session['bbox']
                    
                    # Check if centers are close
                    center_x = x + w//2
                    center_y = y + h//2
                    session_center_x = session_x + session_w//2
                    session_center_y = session_y + session_h//2
                    
                    if (abs(center_x - session_center_x) < 100 and 
                        abs(center_y - session_center_y) < 100):
                        # Update existing session
                        session['bbox'] = (x, y, w, h)
                        session['last_seen'] = current_time
                        session['detection_count'] += 1
                        is_new_car = False
                        car_positions.append(session_id)
                        break
            
            if is_new_car and car['area'] > self.min_car_area:
                # New car detected
                self.car_counter += 1
                car_id = self.car_counter
                
                # Capture snapshot
                snapshot_path = self.capture_snapshot(frame, car_id)
                
                # Create parking session
                self.parking_sessions[car_id] = {
                    'bbox': (x, y, w, h),
                    'entry_time': current_time,
                    'last_seen': current_time,
                    'detection_count': 1,
                    'snapshot_path': snapshot_path,
                    'db_id': None
                }
                
                # Save to database
                db_id = self.add_car_record(snapshot_path)
                self.parking_sessions[car_id]['db_id'] = db_id
                
                print(f"🚗 New car detected! Car ID: {car_id}, DB Record: {db_id}")
                print(f"   Time: {current_time.strftime('%H:%M:%S')}")
                print(f"   Method: {self.detection_method.upper()}")
                
                car_positions.append(car_id)
        
        # Check for cars that have left
        current_time = datetime.now()
        for car_id in list(self.parking_sessions.keys()):
            if car_id not in car_positions:
                session = self.parking_sessions[car_id]
                
                # Check if car has been gone for timeout period
                time_since_last_seen = (current_time - session['last_seen']).seconds
                if time_since_last_seen > self.parking_timeout:
                    # Car left
                    duration, charge = self.update_car_exit(session['db_id'])
                    
                    if duration is not None:
                        print(f"🚗 Car {car_id} has left!")
                        print(f"   Parked for: {duration:.1f} minutes")
                        print(f"   Charge: ${charge:.2f}")
                    
                    # Mark as exited
                    session['exit_time'] = current_time
        
        return frame, detected_cars
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes and information"""
        for car in detections:
            x, y, w, h = car['bbox']
            confidence = car['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"Car: {confidence:.0%}" if confidence < 1 else "Car"
            cv2.putText(frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display active sessions count
        active_count = sum(1 for s in self.parking_sessions.values() 
                          if 'exit_time' not in s or s['exit_time'] is None)
        
        cv2.putText(frame, f"Active Cars: {active_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display today's summary
        daily_summary = self.get_daily_summary()
        cv2.putText(frame, f"Today: {daily_summary['total_cars']} cars", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display detection method
        cv2.putText(frame, f"Detect: {self.detection_method.upper()}", (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return frame
    
    def camera_capture_thread(self):
        """Thread for capturing camera frames"""
        self.camera = cv2.VideoCapture(self.camera_id)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        
        if not self.camera.isOpened():
            print("Error: Could not open camera")
            # Try different camera indices
            for i in range(3):
                self.camera = cv2.VideoCapture(i)
                if self.camera.isOpened():
                    print(f"Found camera at index {i}")
                    break
        
        if not self.camera.isOpened():
            print("Error: No camera found. Using test pattern.")
            self.use_test_pattern = True
            return
        
        print(f"Camera started: {self.camera_width}x{self.camera_height}")
        
        while self.is_running:
            ret, frame = self.camera.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            if not self.frame_queue.full():
                self.frame_queue.put(frame)
        
        if self.camera.isOpened():
            self.camera.release()
    
    def display_stats(self):
        """Display system statistics"""
        active_count = sum(1 for s in self.parking_sessions.values() 
                          if 'exit_time' not in s or s['exit_time'] is None)
        
        daily_summary = self.get_daily_summary()
        
        print("\n" + "="*50)
        print("CAR WASH MONITORING SYSTEM - STATISTICS")
        print("="*50)
        print(f"Detection Method: {self.detection_method.upper()}")
        print(f"Active Cars: {active_count}")
        print(f"Total Cars Today: {daily_summary['total_cars']}")
        print(f"Today's Revenue: ${daily_summary['total_revenue']:.2f}")
        print(f"Average Time: {daily_summary['average_time']:.1f} minutes")
        
        if active_count > 0:
            print("\nActive Cars:")
            for car_id, session in self.parking_sessions.items():
                if 'exit_time' not in session or session['exit_time'] is None:
                    duration = (datetime.now() - session['entry_time']).total_seconds() / 60
                    print(f"  Car {car_id}: {duration:.1f} minutes")
        
        print("="*50 + "\n")
    
    def run(self):
        """Main application loop"""
        self.is_running = True
        
        # Start camera thread
        camera_thread = threading.Thread(target=self.camera_capture_thread)
        camera_thread.daemon = True
        camera_thread.start()
        
        # Allow camera to initialize
        time.sleep(2)
        
        print("\n🚗 Car Wash Monitoring System (macOS) 🚗")
        print("Press 'q' to quit")
        print("Press 's' to save records to CSV")
        print("Press 'd' to display statistics")
        print("-" * 50)
        
        try:
            while self.is_running:
                # Get frame from queue
                try:
                    frame = self.frame_queue.get(timeout=1)
                    
                    # Process every Nth frame for efficiency
                    if self.detection_counter % self.detection_interval == 0:
                        processed_frame, detections = self.process_frame(frame)
                        processed_frame = self.draw_detections(processed_frame, detections)
                    else:
                        processed_frame = frame
                    
                    # Display frame
                    cv2.imshow('Car Wash Monitor - macOS', processed_frame)
                    
                    self.detection_counter += 1
                    
                    # Display summary every 30 seconds
                    if time.time() - self.last_summary_time > 30:
                        self.display_stats()
                        self.last_summary_time = time.time()
                    
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        self.save_to_csv()
                        print("Records saved to CSV!")
                    elif key == ord('d'):
                        self.display_stats()
                    
                except queue.Empty:
                    # No frame available
                    if hasattr(self, 'use_test_pattern') and self.use_test_pattern:
                        # Create test pattern
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(frame, "NO CAMERA DETECTED", (50, 200),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, "Press 'q' to quit", (50, 250),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.imshow('Car Wash Monitor - macOS', frame)
                    
                    continue
                    
        except KeyboardInterrupt:
            print("\nShutting down...")
        
        finally:
            self.is_running = False
            
            # Mark all active cars as exited
            for car_id, session in self.parking_sessions.items():
                if 'exit_time' not in session or session['exit_time'] is None:
                    if 'db_id' in session and session['db_id']:
                        self.update_car_exit(session['db_id'])
            
            # Save final records
            self.save_to_csv()
            
            # Display final statistics
            self.display_stats()
            
            # Close all windows
            cv2.destroyAllWindows()
            
            if hasattr(self, 'camera') and self.camera and self.camera.isOpened():
                self.camera.release()
            
            print("\n✅ Car Wash Monitoring System Stopped")
            print(f"Database: {self.db_path}")
            print(f"CSV export: {self.csv_path}")
            print(f"Snapshots: {self.snapshots_dir}")

def main():
    """Main entry point"""
    print("Initializing Car Wash Monitoring System for macOS...")
    
    try:
        monitor = CarWashMonitorMac()
        monitor.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nTroubleshooting:")
        print("1. Make sure camera is connected and not in use by another app")
        print("2. Check if OpenCV is installed: pip show opencv-python")
        print("3. Try different camera index (0, 1, or 2)")

if __name__ == "__main__":
    main()