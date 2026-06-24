import pandas as pd
from pathlib import Path
from typing import Any
from src.utils.system_logger import setup_logger

logger = setup_logger()

class MultiInstrumentTimeSynchronizer:
    """
    Time-series alignment module that snaps multiple independent satellite sensor channels
    onto a fixed master time cadence grid.
    """
    def __init__(self, cadence_config: Any):
        self.config = cadence_config
        self.target_cadence = self.config["target_cadence"]
        self.interp_method = self.config["interpolation_method"]
        self.ffill_limit = int(self.config["forward_fill_limit_seconds"])

    def synchronize_streams(self, solexs_path: str or Path, hel1os_path: str or Path) -> pd.DataFrame:
        logger.info(f"Loading un-synchronized interim streams for alignment mapping.")
        
        df_solexs = pd.read_parquet(solexs_path)
        df_hel1os = pd.read_parquet(hel1os_path)

        # Enforce timestamp parsing and configure explicit temporal indexes
        df_solexs['timestamp'] = pd.to_datetime(df_solexs['timestamp'])
        df_hel1os['timestamp'] = pd.to_datetime(df_hel1os['timestamp'])

        # Rename columns to prevent spatial naming collision during feature join
        df_sol = df_solexs.rename(columns={'rate': 'solexs_rate'}).drop(columns=['energy_channel'], errors='ignore')
        df_hel = df_hel1os.rename(columns={'rate': 'hel1os_rate'}).drop(columns=['energy_channel'], errors='ignore')

        # Determine Global Bounding Envelope across both arrays
        min_time = min(df_sol['timestamp'].min(), df_hel['timestamp'].min())
        max_time = max(df_sol['timestamp'].max(), df_hel['timestamp'].max())
        
        # Create uniform Master Time Grid
        master_grid = pd.date_range(start=min_time, end=max_time, freq=self.target_cadence, name='timestamp')
        master_df = pd.DataFrame(index=master_grid).reset_index()

        logger.info(f"Executing backward tolerance alignment merges (merge_asof).")
        # Align SoLEXS stream using continuous close-match lookups
        df_sol = df_sol.sort_values('timestamp')
        df_hel = df_hel.sort_values('timestamp')

        aligned = pd.merge_asof(
            master_df, df_sol, on='timestamp', 
            direction='backward', tolerance=pd.Timedelta(seconds=self.ffill_limit)
        )
        aligned = pd.merge_asof(
            aligned, df_hel, on='timestamp', 
            direction='backward', tolerance=pd.Timedelta(seconds=self.ffill_limit)
        )

        # Apply fallback interpolation routines for remaining sub-cadence gaps
        if aligned[['solexs_rate', 'hel1os_rate']].isna().sum().sum() > 0:
            logger.info("Filling minor tracking gaps using bounded signal interpolation.")
            aligned['solexs_rate'] = aligned['solexs_rate'].interpolate(method=self.interp_method, limit=2)
            aligned['hel1os_rate'] = aligned['hel1os_rate'].interpolate(method=self.interp_method, limit=2)

        logger.info(f"Multi-instrument alignment completed. Total synced frames: {len(aligned)}")
        return aligned