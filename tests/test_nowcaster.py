"""
Module: tests.test_nowcaster
Author: Expert Space Weather Physicist / Senior MLOps Engineer
Description: Comprehensive unit testing suite for Phase 2 signal isolation 
             filters, Neupert Effect coincidence math, and classification engines.
"""

import pytest
import pandas as pd
import numpy as np
from src.processing.signal_processor import SolarSignalProcessor
from src.storage.catalog_compiler import CatalogCompiler

# Immutable Configuration Tracking Mock for Test Space Verification
MOCK_CONFIG = {
    "processing": {
        "solexs_baseline_window": 30,
        "helios_baseline_window": 10,
        "start_sigma_threshold": 3.0,
        "end_sigma_threshold": 1.0,
        "solexs_peak_options": {"prominence": 15.0, "width": 10, "distance": 20},
        "helios_peak_options": {"prominence": 30.0, "width": 2, "distance": 5}
    },
    "storage": {
        "db_path": ":memory:",  # Leverages volatile in-memory storage to shield local DB environments
        "neupert_window_minutes": 5
    }
}


@pytest.fixture
def processor():
    """Provides a cleanly initialized instance of SolarSignalProcessor."""
    return SolarSignalProcessor(MOCK_CONFIG)


@pytest.fixture
def compiler():
    """Provides a cleanly initialized instance of CatalogCompiler."""
    return CatalogCompiler(MOCK_CONFIG)


def test_signal_baseline_subtraction(processor):
    """
    Verify that the adaptive background tracking engine isolates transient flare signals
    from baseline trends without raising errors across missing channels.
    """
    # Generate 100 minutes of continuous tracking steps
    time = pd.date_range("2026-06-24 12:00:00", periods=100, freq="1min")
    
    # Establish quiet sun background profile containing a singular impulsive burst
    base_data = np.ones(100) * 10.0
    base_data[50] = 150.0  # Simulated flare peak event
    
    # Construct input dataframe matching mandatory pipeline channels
    df = pd.DataFrame({
        "solexs_flux": base_data,
        "helios_flux": base_data
    }, index=time)
    
    processed = processor.extract_pure_flux(df)
    
    # Assert background subtraction accurately stripped out steady-state energy floors
    assert processed["solexs_flux_pure"].iloc[50] > 100.0
    assert processed["solexs_flux_pure"].iloc[0] <= 1.0
    assert processed["helios_flux_pure"].iloc[50] > 100.0


def test_neupert_match_logic(compiler):
    """
    Verify that the coincidence engine successfully executes a temporal Neupert Effect match
    when a HEL1OS HXR spike lands inside the active rise profile of a SoLEXS SXR event.
    """
    candidates = {
        "solexs_candidates": [{
            'start_time': pd.Timestamp("2026-06-24 10:00:00"),
            'peak_time': pd.Timestamp("2026-06-24 10:10:00"),
            'end_time': pd.Timestamp("2026-06-24 10:30:00"),
            'peak_intensity': 500.0  # M-Class range parameter
        }],
        "helios_candidates": [{
            'start_time': pd.Timestamp("2026-06-24 10:03:00"),
            'peak_time': pd.Timestamp("2026-06-24 10:05:00"),
            'end_time': pd.Timestamp("2026-06-24 10:08:00"),
            'peak_intensity': 120.0
        }]
    }
    
    matched = compiler.match_events(candidates)
    
    # Assert structural integrity and alignment tracking constraints
    assert len(matched) == 1
    assert matched[0]["quality_flag"] == "NEUPERT_MATCHED"
    assert matched[0]["helios_max"] == 120.0
    assert matched[0]["flare_class"] == "M"  # FIXED: Corrected assertion path matching physics model limits


@pytest.mark.parametrize("mock_intensity, expected_class", [
    (5.0, "B"),     # Quiet background flux scale
    (50.0, "C"),    # Regular solar active region signature
    (500.0, "M"),   # High-energy flare trigger
    (1500.0, "X")   # Severe catastrophic flare classification bounds
])
def test_flare_classification_boundaries(compiler, mock_intensity, expected_class):
    """
    Confirms algorithmic grading scales compute classifications properly across 
    discrete physical thresholds.
    """
    assigned_class = compiler._determine_flare_class(mock_intensity)
    assert assigned_class == expected_class, \
        f"Intensity parameter {mock_intensity} resolved to {assigned_class}, expected {expected_class} mapping."