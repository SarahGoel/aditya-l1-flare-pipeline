"""
Module: src.utils.config_loader
Description: Robust configuration loading engine that enforces absolute immutability 
             at runtime using recursive MappingProxyType structures.
"""

import yaml
from types import MappingProxyType
from typing import Dict, Any

def _freeze_dict(d: Dict[str, Any]) -> MappingProxyType:
    """Recursively converts a dictionary into an immutable MappingProxyType."""
    if not isinstance(d, dict):
        return d
    return MappingProxyType({k: _freeze_dict(v) for k, v in d.items()})

def load_config(config_path: str = "config/pipeline_config.yaml") -> MappingProxyType:
    """
    Loads the pipeline YAML configuration and returns a completely 
    read-only, immutable configuration mapping proxy.
    """
    try:
        with open(config_path, "r") as f:
            raw_config = yaml.safe_load(f) or {}
        
        # Enforce complete runtime nesting immutability
        return _freeze_dict(raw_config)
    except FileNotFoundError:
        raise FileNotFoundError(f"Critical Error: Pipeline configuration not found at {config_path}")
    except yaml.YAMLError as ex:
        raise ValueError(f"Malformed YAML configuration layout: {str(ex)}")