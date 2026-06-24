"""
Module: src.processing.signal_processor
Author: Expert Space Weather Physicist / Senior MLOps Engineer
Description: High-fidelity adaptive signal processing pipeline for Aditya-L1 
             SoLEXS and HEL1OS instruments. Features an updated schema-aliasing
             layer to handle upstream telemetry name drift.
"""

import logging
import numpy as np
import pandas as pd
from scipy.signal import medfilt, find_peaks
from typing import Dict, List, Any

logger = logging.getLogger("aditya_l1_pipeline")


class SolarSignalProcessor:
    """
    Processes synchronized X-ray flux telemetry streams from Aditya-L1 to 
    isolate true solar flare events from background noise and solar cycle variations.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.processing_cfg = config.get("processing", {})
        
        self.solexs_window = self.processing_cfg.get("solexs_baseline_window", 180)
        self.helios_window = self.processing_cfg.get("helios_baseline_window", 60)
        
        self.solexs_peak_opts = self.processing_cfg.get("solexs_peak_options", {
            "prominence": 15.0, "width": 10, "distance": 20
        })
        self.helios_peak_opts = self.processing_cfg.get("helios_peak_options", {
            "prominence": 30.0, "width": 2, "distance": 5
        })
        
        self.start_sigma_thresh = self.processing_cfg.get("start_sigma_threshold", 3.0)
        self.end_sigma_thresh = self.processing_cfg.get("end_sigma_threshold", 1.0)
        
        logger.info("SolarSignalProcessor initialized with adaptive baseline windows.")

    def compute_dynamic_baseline(self, flux_series: pd.Series, window_mins: int) -> pd.Series:
        """
        Computes the time-varying background solar quiet-sun baseline.
        Dynamically adjusts window scales to match the available telemetry size.
        """
        # 1. Cap the window size at the absolute length of the available data
        data_len = len(flux_series)
        window_size = min(max(5, window_mins), data_len)
        
        rolling_min = flux_series.rolling(window=window_size, center=True, min_periods=1).min()
        
        # 2. Derive an odd kernel size that strictly fits within the data length
        kernel_size = int(window_size // 2) * 2 + 1
        if kernel_size > data_len:
            kernel_size = data_len if data_len % 2 != 0 else data_len - 1
            
        # Ensure kernel size never drops below a valid odd floor
        kernel_size = max(3, kernel_size)
        
        baseline_array = medfilt(rolling_min.ffill().bfill().values, kernel_size=kernel_size)
        return pd.Series(baseline_array, index=flux_series.index)

    def extract_pure_flux(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies dynamic baseline subtraction across both channels.
        Includes automated alias checking to absorb upstream schema mutations cleanly.
        """
        processed_df = df.copy()
        
        # Senior Dev Schema-Resolution Engine
        solexs_alias = next((c for c in df.columns if c in ["solexs_flux", "solexs_rate"]), None)
        helios_alias = next((c for c in df.columns if c in ["helios_flux", "helios_rate", "hel1os_flux", "hel1os_rate"]), None)
        
        if not solexs_alias or not helios_alias:
            raise ValueError(
                f"Telemetry resolution failed. Columns found: {list(df.columns)}. "
                "Expected variants: ['solexs_flux'/'solexs_rate'] AND ['helios_flux'/'hel1os_rate']."
            )
            
        # Log exact structural mappings resolved at runtime
        logger.info(f"Schema mapping resolved: Soft X-Ray -> '{solexs_alias}', Hard X-Ray -> '{helios_alias}'")
        
        # Normalize processing loop mapping original inputs to predictable target structures
        channel_mapping = [
            (solexs_alias, "solexs_flux", self.solexs_window),
            (helios_alias, "helios_flux", self.helios_window)
        ]
        
        for orig_col, normalized_name, window in channel_mapping:
            raw_flux = df[orig_col]
            baseline = self.compute_dynamic_baseline(raw_flux, window)
            
            pure_flux = raw_flux - baseline
            pure_flux = pure_flux.clip(lower=0.0)
            
            # Write normalized names so downstream logic works out-of-the-box
            processed_df[f"{normalized_name}_baseline"] = baseline
            processed_df[f"{normalized_name}_pure"] = pure_flux
            
        return processed_df

    def calculate_noise_floor_sigma(self, pure_flux: pd.Series) -> float:
        quiet_indices = pure_flux[pure_flux <= pure_flux.median()]
        if len(quiet_indices) == 0:
            return float(pure_flux.std()) if len(pure_flux) > 0 else 1.0
        return float(quiet_indices.std())

    def extract_event_boundaries(self, df: pd.DataFrame, peak_idx: int, channel: str) -> Dict[str, Any]:
        pure_signal = df[f"{channel}_pure"]
        timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df["timestamp"]
        
        peak_time = timestamps[peak_idx]
        peak_intensity = float(pure_signal.iloc[peak_idx])
        
        sigma = self.calculate_noise_floor_sigma(pure_signal)
        sigma = max(sigma, 1e-5)
        
        start_threshold = sigma * self.start_sigma_thresh
        end_threshold = sigma * self.end_sigma_thresh
        
        start_idx = peak_idx
        while start_idx > 0:
            if pure_signal.iloc[start_idx] <= start_threshold:
                break
            start_idx -= 1
            
        end_idx = peak_idx
        max_idx = len(pure_signal) - 1
        while end_idx < max_idx:
            if pure_signal.iloc[end_idx] <= end_threshold or pure_signal.iloc[end_idx] <= (0.10 * peak_intensity):
                break
            end_idx += 1
            
        return {
            "start_time": timestamps[start_idx],
            "peak_time": peak_time,
            "end_time": timestamps[end_idx],
            "peak_intensity": peak_intensity
        }

    def process_telemetry_stream(self, synced_df: pd.DataFrame) -> Dict[str, List[Dict[str, Any]]]:
        if synced_df.empty:
            logger.warning("Empty dataframe transferred to signal processor. Terminating cycle.")
            return {"solexs_candidates": [], "helios_candidates": []}
            
        if "timestamp" in synced_df.columns and not isinstance(synced_df.index, pd.DatetimeIndex):
            synced_df = synced_df.set_index("timestamp")
            
        flux_df = self.extract_pure_flux(synced_df)
        catalog_candidates = {"solexs_candidates": [], "helios_candidates": []}
        
        for channel, prefix, opts in [
            ("solexs_flux", "solexs_candidates", self.solexs_peak_opts),
            ("helios_flux", "helios_candidates", self.helios_peak_opts)
        ]:
            pure_signal = flux_df[f"{channel}_pure"].values
            peaks, _ = find_peaks(
                pure_signal, prominence=opts.get("prominence"),
                width=opts.get("width"), distance=opts.get("distance")
            )
            
            logger.info(f"Channel processed: {channel} | Flagged candidate events: {len(peaks)}")
            for p_idx in peaks:
                try:
                    event_props = self.extract_event_boundaries(flux_df, p_idx, channel)
                    catalog_candidates[prefix].append(event_props)
                except Exception as ex:
                    logger.error(f"Failed to extract event physics at index {p_idx} on {channel}: {str(ex)}")
                    continue
                    
        return catalog_candidates