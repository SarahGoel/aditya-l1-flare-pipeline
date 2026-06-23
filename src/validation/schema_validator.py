import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any
from src.utils.system_logger import setup_logger

logger = setup_logger()

class TelemetryValidator:
    def __init__(self, instrument_config: Any, validation_config: Any):
        self.inst_config = instrument_config
        self.val_config = validation_config
        self.sigma_limit = float(self.inst_config["sigma_spike_threshold"])
        self.max_gap_seconds = float(self.val_config["max_gap_allowed_seconds"])

    def validate_and_clean(self, df: pd.DataFrame, interim_export_path: str or Path) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        df_sorted = df.sort_values(by="timestamp").reset_index(drop=True)
        
        # 1. Telemetry Drop Detection
        time_deltas = df_sorted["timestamp"].diff().dt.total_seconds()
        large_gaps = time_deltas[time_deltas > self.max_gap_seconds]
        if not large_gaps.empty:
            logger.warning(f"Detected {len(large_gaps)} telemetry gaps > {self.max_gap_seconds}s (Occultation).")

        # 2. Cosmic Ray Burst Mitigation (Moving Robust Sigma Window)
        rate_diff = df_sorted["rate"].diff().fillna(0)
        rolling_median = rate_diff.rolling(window=15, center=True, min_periods=1).median()
        rolling_mad = (rate_diff - rolling_median).abs().rolling(window=15, center=True, min_periods=1).median()
        
        rolling_std = 1.4826 * rolling_mad
        rolling_std = rolling_std.replace(0.0, 1e-6)

        z_scores = (rate_diff - rolling_median).abs() / rolling_std
        spike_mask = z_scores > self.sigma_limit
        
        if spike_mask.sum() > 0:
            logger.warning(f"Flagged and filtered {spike_mask.sum()} cosmic ray spike bursts.")
            df_sorted.loc[spike_mask, "rate"] = np.nan
            df_sorted["rate"] = df_sorted["rate"].interpolate(method="linear").bfill().ffill()

        # 3. Save Clean Layer to Interim
        export_path = Path(interim_export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        df_sorted.to_parquet(export_path, index=False, compression="snappy")
        
        logger.info(f"Validated frame cached safely in interim storage: {export_path.name}")
        return df_sorted