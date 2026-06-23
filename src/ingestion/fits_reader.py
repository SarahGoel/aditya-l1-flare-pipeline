import numpy as np
import pandas as pd
from astropy.io import fits
from pathlib import Path
from typing import Any
from src.utils.system_logger import setup_logger

logger = setup_logger()

class AdityaFitsReader:
    def __init__(self, instrument_config: Any):
        self.config = instrument_config
        self.ext_name = self.config["primary_extension"]

    def extract_dataframe(self, fits_file_path: str or Path) -> pd.DataFrame:
        file_path = Path(fits_file_path)
        if not file_path.exists():
            logger.error(f"FITS file target path does not exist: {file_path}")
            raise FileNotFoundError(f"Missing telemetry source: {file_path}")

        logger.info(f"Opening Level-1 HDU matrix: {file_path.name}")
        
        with fits.open(file_path, mode='readonly', memmap=True) as hdul:
            if self.ext_name not in hdul:
                available = [h.name for h in hdul]
                raise KeyError(f"Extension '{self.ext_name}' not found. Available: {available}")
                
            header = hdul[self.ext_name].header
            data_table = hdul[self.ext_name].data
            df = pd.DataFrame(np.array(data_table))
            
        # Clean byte-order flags to prevent Parquet write faults
        for col in df.columns:
            if df[col].dtype.byteorder in ('>', '<'):
                df[col] = df[col].astype(df[col].dtype.newbyteorder('='))

        if 'TIME' in df.columns:
            # Anchor baseline epoch offset
            epoch_offset = pd.to_datetime("2026-01-01 00:00:00", utc=True)
            df['timestamp'] = epoch_offset + pd.to_timedelta(df['TIME'], unit='s')
            df['timestamp'] = df['timestamp'].dt.tz_localize(None)
            df.drop(columns=['TIME'], inplace=True, errors='ignore')
        else:
            raise KeyError("FITS binary array missing structural column 'TIME'.")
            
        logger.info(f"Extracted {len(df)} rows from FITS frame.")
        return df