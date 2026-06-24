import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from src.validation.schema_validator import TelemetryValidator

def test_cosmic_ray_mitigation_logic():
    """Confirms that extreme unphysical bursts are suppressed by the sigma validator filter."""
    inst_config = {"sigma_spike_threshold": 5.0}
    val_config = {"max_gap_allowed_seconds": 300}
    
    validator = TelemetryValidator(inst_config, val_config)
    
    # Construct a synthetic data set containing a massive 1000-count spike event
    timestamps = pd.date_range(start="2026-01-01 12:00:00", periods=20, freq="1min")
    rates = [10.0] * 20
    rates[10] = 1000.0  # Simulated single-point anomaly
    
    mock_df = pd.DataFrame({"timestamp": timestamps, "rate": rates})
    
    # Process cleaning sequence
    cleaned_df = validator.validate_and_clean(mock_df, "data/interim/test_output.parquet")
    
    # Assert that the extreme value was handled safely
    assert cleaned_df.loc[10, "rate"] < 1000.0
    assert not np.isnan(cleaned_df["rate"].iloc[10])