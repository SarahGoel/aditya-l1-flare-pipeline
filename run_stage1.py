from src.utils.config_loader import PipelineConfig
from src.ingestion.fits_reader import AdityaFitsReader
from src.validation.schema_validator import TelemetryValidator
from pathlib import Path

def execute_ingestion_pipeline():
    # 1. Load configuration trees
    config = PipelineConfig("config/pipeline_config.yaml")
    
    # 2. Extract specific sub-nodes
    solexs_cfg = config["instruments"]["solexs"]
    validation_cfg = config["validation"]
    
    # 3. Instantiate components
    reader = AdityaFitsReader(solexs_cfg)
    validator = TelemetryValidator(solexs_cfg, validation_cfg)
    
    # Define system targets
    raw_input_file = Path(config["paths"]["raw_dir"]) / "solexs_mock_l1.fits"
    interim_output_file = Path(config["paths"]["interim_dir"]) / "solexs_cleaned.parquet"
    
    # 4. Run execution pipeline
    raw_df = reader.extract_dataframe(raw_input_file)
    cleaned_df = validator.validate_and_clean(raw_df, interim_output_file)
    
    print(f"\n--- Ingestion Pipeline Output Verification ---")
    print(f"Original shape pulled from FITS: {raw_df.shape}")
    print(f"Final validated interim data shape: {cleaned_df.shape}")

if __name__ == "__main__":
    execute_ingestion_pipeline()