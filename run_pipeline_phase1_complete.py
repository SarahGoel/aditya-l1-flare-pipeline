import pandas as pd
import numpy as np
from pathlib import Path
from astropy.io import fits
from src.utils.config_loader import PipelineConfig
from src.ingestion.fits_reader import AdityaFitsReader
from src.validation.schema_validator import TelemetryValidator
from src.processing.time_sync import MultiInstrumentTimeSynchronizer
from src.solar_physics.label_mapper import SolarPhysicsLabelMapper

def generate_mock_environment_assets(config):
    """Generates synthetic SoLEXS data, HEL1OS data, and a matching NOAA reference log."""
    raw_dir = Path(config["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    time_base = np.arange(0, 600, 2.0)  # 2-second cadences
    
    # Generate mock SoLEXS FITS
    s_rates = np.random.normal(50, 2, len(time_base))
    c1 = fits.Column(name='TIME', format='D', array=time_base)
    c2 = fits.Column(name='rate', format='E', array=s_rates)
    fits.BinTableHDU.from_columns([c1, c2], name='SCIENCE').writeto(raw_dir / "solexs_l1.fits", overwrite=True)
    
    # Generate mock HEL1OS FITS (simulating different temporal frequencies)
    h_time = np.arange(0, 600, 5.0)  # 5-second cadences
    h_rates = np.random.normal(20, 1, len(h_time))
    h1 = fits.Column(name='TIME', format='D', array=h_time)
    h2 = fits.Column(name='rate', format='E', array=h_rates)
    fits.BinTableHDU.from_columns([h1, h2], name='RATE_DATA').writeto(raw_dir / "hel1os_l1.fits", overwrite=True)
    
    # Generate mock NOAA csv catalog framework
    noaa_df = pd.DataFrame({
        "start_time": ["2026-01-01 00:02:00"],
        "end_time": ["2026-01-01 00:06:00"],
        "flare_class": ["M4.2"]
    })
    noaa_df.to_csv(config["noaa_catalog"]["local_path"], index=False)

def main():
    config = PipelineConfig("config/pipeline_config.yaml")
    generate_mock_environment_assets(config)
    
    # 1. Extraction & Cleaning (Ingestion Layer)
    solexs_reader = AdityaFitsReader(config["instruments"]["solexs"])
    hel1os_reader = AdityaFitsReader(config["instruments"]["hel1os"])
    
    solexs_validator = TelemetryValidator(config["instruments"]["solexs"], config["validation"])
    hel1os_validator = TelemetryValidator(config["instruments"]["hel1os"], config["validation"])
    
    sol_raw = solexs_reader.extract_dataframe("data/raw/solexs_l1.fits")
    hel_raw = hel1os_reader.extract_dataframe("data/raw/hel1os_l1.fits")
    
    solexs_validator.validate_and_clean(sol_raw, "data/interim/solexs.parquet")
    hel1os_validator.validate_and_clean(hel_raw, "data/interim/hel1os.parquet")
    
    # 2. Resampling & Synchronization (Processing Layer)
    synchronizer = MultiInstrumentTimeSynchronizer(config["cadence"])
    synced_df = synchronizer.synchronize_streams("data/interim/solexs.parquet", "data/interim/hel1os.parquet")
    
    # 3. Label Injection (Physics Layer)
    labeler = SolarPhysicsLabelMapper(config["noaa_catalog"])
    final_dataset = labeler.apply_ground_truth_labels(synced_df, "data/processed/aditya_l1_synced_flares.parquet")
    
    print("\n=======================================================")
    print("PHASE 1 COMPLETE: DATASET SUCCESSFULLY GENERATED")
    print("=======================================================")
    print(final_dataset.head(10))
    print(f"\nTotal flare entries flagged: {final_dataset['is_flaring'].sum()} rows")

if __name__ == "__main__":
    main()