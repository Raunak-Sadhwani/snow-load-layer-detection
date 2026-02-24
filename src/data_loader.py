# SnowEx17 GPR data loader

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

class SNEXDataLoader:
    """Load SnowEx17 GPR processed CSV data (Week 1-3) for validation."""
    
    def __init__(self, processed_data_path: str):
        self.processed_path = Path(processed_data_path)
        
        # Radar constants for SNEX17 GPR
        self.radar_frequency = 1.5e9  # Hz (1.5 GHz FMCW radar)
        self.speed_of_light = 3e8  # m/s
        
        # Approximate wave velocity in snow (varies by density)
        self.wave_velocity_snow = 1.6e8  # m/s (roughly 0.53c for wet snow)
        
    def load_processed_csv(self, week: int = 1) -> pd.DataFrame:
        """Load processed SnowEx17 GPR CSV for the given week (1-3)."""
        filename = f'SnowEx17_GPR_Version2_Week{week}.csv'
        filepath = self.processed_path / filename
        
        try:
            # SnowEx17 GPR Version 2 files are tab-separated
            df = pd.read_csv(filepath, sep='\t', on_bad_lines='skip')
            
            # Validate parsing — if too few columns, try comma
            if df.shape[1] < 5:
                df = pd.read_csv(filepath, on_bad_lines='skip')
            
            print(f"Loaded processed data: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Validate required columns exist
            required_cols = ['collection', 'trace']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"Warning: Missing required columns: {missing_cols}")
                return None
            
            # Ensure 'trace' column is numeric
            df['trace'] = pd.to_numeric(df['trace'], errors='coerce')
            # Drop rows with invalid trace numbers
            df = df.dropna(subset=['trace'])
            
            # Thickness column is in METERS in the SnowEx17 dataset
            if 'Thickness' in df.columns:
                df['Thickness'] = pd.to_numeric(df['Thickness'], errors='coerce')
                df['snow_depth_m'] = df['Thickness']  # Already in meters
            
            # Convert SWE from mm to m
            if 'SWE' in df.columns:
                df['swe_m'] = df['SWE'] / 1000.0
                
            return df
                    
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            # Try alternative loading method
            try:
                df = pd.read_csv(filepath, sep='\\t', on_bad_lines='skip')
                print(f"Loaded with alternative method: {df.shape}")
                return df
            except:
                print(f"Failed to load {filename}")
                return None
    
    def convert_twt_to_depth(self, twt_ns: np.ndarray, 
                            wave_velocity: float = None) -> np.ndarray:
        """Convert two-way travel time (ns) to depth (m): depth = (TWT * v) / 2."""
        if wave_velocity is None:
            wave_velocity = self.wave_velocity_snow
        
        # Convert ns to seconds
        twt_s = twt_ns * 1e-9
        
        # Calculate depth
        depth = (twt_s * wave_velocity) / 2
        
        return depth


if __name__ == '__main__':
    loader = SNEXDataLoader(processed_data_path='./data/processed')
    df = loader.load_processed_csv(week=1)
    if df is not None:
        print(df.head())
        if 'Thickness' in df.columns:
            print(f"\nThickness range: {df['Thickness'].min():.3f} - {df['Thickness'].max():.3f} m")
