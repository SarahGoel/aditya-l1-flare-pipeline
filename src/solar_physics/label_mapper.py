import pandas as pd
from pathlib import Path
from typing import Any
from src.utils.system_logger import setup_logger

logger = setup_logger()

class SolarPhysicsLabelMapper:
    """
    Automated target label generator that matches continuous Aditya-L1 timestamps 
    against known active historical event records from the NOAA GOES catalog.
    """
    def __init__(self, catalog_config: Any):
        self.config = catalog_config
        self.catalog_path = Path(self.config["local_path"])

    def apply_ground_truth_labels(self, synced_df: pd.DataFrame, output_processed_parquet: str or Path) -> pd.DataFrame:
        logger.info(f"Reading solar physics ground-truth reference database catalog.")
        if not self.catalog_path.exists():
            raise FileNotFoundError(f"Missing mandatory NOAA ground truth flare catalog: {self.catalog_path}")

        catalog = pd.read_csv(self.catalog_path)
        catalog['start_time'] = pd.to_datetime(catalog['start_time'])
        catalog['end_time'] = pd.to_datetime(catalog['end_time'])

        # Initialize default, background states
        synced_df['is_flaring'] = 0
        synced_df['flare_class'] = "None"

        logger.info("Mapping event temporal windows across features space.")
        # Cross-reference window matches
        for _, event in catalog.iterrows():
            mask = (synced_df['timestamp'] >= event['start_time']) & (synced_df['timestamp'] <= event['end_time'])
            if mask.any():
                synced_df.loc[mask, 'is_flaring'] = 1
                synced_df.loc[mask, 'flare_class'] = event['flare_class']

        # Save out the complete, ML-ready Parquet dataset
        out_path = Path(output_processed_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        synced_df.to_parquet(out_path, index=False, compression="snappy")
        
        logger.info(f"ML-ready dataset written successfully to processed directory: {out_path.name}")
        return synced_df