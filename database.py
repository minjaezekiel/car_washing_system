"""
Database operations for Car Wash Monitoring System
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func
import pandas as pd
import csv
import os
from datetime import datetime
from models import Base, CarRecord
from config import config

class DatabaseManager:
    """Manages database operations"""
    
    def __init__(self):
        self.engine = create_engine(f'sqlite:///{config.DATABASE_PATH}')
        self.Session = sessionmaker(bind=self.engine)
        self.create_tables()
    
    def create_tables(self):
        """Create database tables"""
        Base.metadata.create_all(self.engine)
    
    def add_car_record(self, plate_number=None, snapshot_path=None):
        """Add a new car record to database"""
        session = self.Session()
        try:
            record = CarRecord(
                plate_number=plate_number,
                entry_time=datetime.now(),
                snapshot_path=snapshot_path
            )
            session.add(record)
            session.commit()
            return record.id
        except Exception as e:
            session.rollback()
            print(f"Error adding car record: {e}")
            return None
        finally:
            session.close()
    
    def update_car_exit(self, record_id):
        """Update car exit time and calculate charge"""
        session = self.Session()
        try:
            record = session.query(CarRecord).filter(CarRecord.id == record_id).first()
            if record:
                record.exit_time = datetime.now()
                record.total_time_minutes = (record.exit_time - record.entry_time).total_seconds() / 60
                record.charge_amount = record.calculate_charge()
                session.commit()
                return True
        except Exception as e:
            session.rollback()
            print(f"Error updating car exit: {e}")
            return False
        finally:
            session.close()
    
    def save_to_csv(self):
        """Export all records to CSV file"""
        try:
            session = self.Session()
            records = session.query(CarRecord).all()
            
            data = []
            for record in records:
                data.append({
                    'ID': record.id,
                    'Plate Number': record.plate_number or 'Not Detected',
                    'Entry Time': record.entry_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'Exit Time': record.exit_time.strftime('%Y-%m-%d %H:%M:%S') if record.exit_time else 'Still Parked',
                    'Total Time (minutes)': f"{record.total_time_minutes:.2f}" if record.total_time_minutes else 'N/A',
                    'Charge Amount': f"${record.charge_amount:.2f}" if record.charge_amount else 'N/A',
                    'Snapshot Path': record.snapshot_path or 'N/A'
                })
            
            df = pd.DataFrame(data)
            df.to_csv(config.CSV_PATH, index=False)
            print(f"Records saved to {config.CSV_PATH}")
            
        except Exception as e:
            print(f"Error saving to CSV: {e}")
    
    def get_active_sessions(self):
        """Get all active parking sessions"""
        session = self.Session()
        try:
            active_records = session.query(CarRecord).filter(
                CarRecord.exit_time.is_(None)
            ).all()
            return active_records
        finally:
            session.close()
    
    def get_daily_summary(self):
        """Get summary for the current day"""
        session = self.Session()
        try:
            today = datetime.now().date()
            
            # Count cars washed today
            today_records = session.query(CarRecord).filter(
                func.date(CarRecord.entry_time) == today,
                CarRecord.exit_time.isnot(None)
            ).all()
            
            total_revenue = sum(r.charge_amount for r in today_records if r.charge_amount)
            avg_time = sum(r.total_time_minutes for r in today_records if r.total_time_minutes) / len(today_records) if today_records else 0
            
            return {
                'total_cars': len(today_records),
                'total_revenue': total_revenue,
                'average_time': avg_time
            }
        finally:
            session.close()