"""
Script: run_pipeline_phase2.py
Description: Production entrypoint for the Phase 2 Solar Flare Nowcasting pipeline.
             Orchestrates SignalProcessor and CatalogCompiler.
"""

import pandas as pd
import logging
from src.utils.config_loader import load_config
from src.utils.system_logger import setup_logger
from src.processing.signal_processor import SolarSignalProcessor
from src.storage.catalog_compiler import CatalogCompiler

def execute_nowcasting_pipeline():
    # 1. Setup Logging & Config
    setup_logger()
    logger = logging.getLogger("aditya_l1_pipeline")
    config = load_config("config/pipeline_config.yaml")
    
    logger.info("Starting Phase 2 Production Execution...")

    # 2. Load Phase 1 Data
    input_path = "data/processed/aditya_l1_synced_flares.parquet"
    try:
        df = pd.read_parquet(input_path)
        logger.info(f"Loaded {len(df)} rows from {input_path}")
    except Exception as e:
        logger.error(f"Failed to load Parquet: {e}")
        return

    # 3. Initialize Engines
    processor = SolarSignalProcessor(config)
    compiler = CatalogCompiler(config)

    # 4. Processing Pipeline
    # Extract peaks and properties
    candidates = processor.process_telemetry_stream(df)
    
    # 5. Compile into Catalog
    matched_events = compiler.match_events(candidates)
    
    # 6. Commit to Database
    compiler.commit_to_catalog(matched_events)
    
    logger.info("Phase 2 pipeline execution complete. Master catalog updated.")

if __name__ == "__main__":
    execute_nowcasting_pipeline()