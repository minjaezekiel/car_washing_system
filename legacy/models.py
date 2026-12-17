"""
Data models for the Car Wash Monitoring System
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime
import pandas as pd
from config import config

Base = declarative_base()

class CarRecord(Base):
    """Database model for car records"""
    
    __tablename__ = 'car_records'
    
    id = Column(Integer, primary_key=True)
    plate_number = Column(String(20), nullable=True)  # Can be null if plate not detected
    entry_time = Column(DateTime, nullable=False)
    exit_time = Column(DateTime, nullable=True)
    total_time_minutes = Column(Float, nullable=True)
    charge_amount = Column(Float, nullable=True)
    snapshot_path = Column(String(500), nullable=True)
    car_detected = Column(Boolean, default=True)
    created_at = Column(DateTime, server_default=func.now())
    
    def calculate_charge(self):
        """Calculate charge based on time spent"""
        if not self.exit_time:
            return None
        
        duration = (self.exit_time - self.entry_time).total_seconds() / 60
        
        # First 5 minutes included in base charge
        if duration <= 5:
            return config.BASE_CHARGE
        else:
            extra_minutes = duration - 5
            return config.BASE_CHARGE + (extra_minutes * config.MINUTE_RATE)

class ParkingSession:
    """Tracks an individual car's parking session"""
    
    def __init__(self, car_id, entry_time, snapshot_path=None):
        self.car_id = car_id
        self.entry_time = entry_time
        self.exit_time = None
        self.snapshot_path = snapshot_path
        self.plate_number = None
        self.last_seen = entry_time
        self.detection_count = 1
        
    def update_last_seen(self):
        """Update the last seen timestamp"""
        self.last_seen = datetime.now()
        self.detection_count += 1
    
    def close_session(self, exit_time):
        """Close the parking session"""
        self.exit_time = exit_time
    
    def to_dict(self):
        """Convert to dictionary for CSV/database"""
        return {
            'car_id': self.car_id,
            'entry_time': self.entry_time,
            'exit_time': self.exit_time,
            'snapshot_path': self.snapshot_path,
            'plate_number': self.plate_number
        }