import yaml
from pathlib import Path
from typing import Any
from types import MappingProxyType

def _freeze_config(data: Any) -> Any:
    """
    Recursively transforms mutable dictionary trees into nested read-only MappingProxyType structures.
    Transforms mutable list arrays into safe, unalterable tuples.
    """
    if isinstance(data, dict):
        return MappingProxyType({k: _freeze_config(v) for k, v in data.items()})
    elif isinstance(data, list):
        return tuple(_freeze_config(item) for item in data)
    return data

class PipelineConfig:
    """
    Safe, immutable entrypoint for loading runtime properties across the pipeline.
    Prevents downstream engineering layers from modifying critical parameters.
    """
    def __init__(self, config_path: str or Path = "config/pipeline_config.yaml"):
        self._raw_path = Path(config_path)
        if not self._raw_path.exists():
            raise FileNotFoundError(f"Missing pipeline configuration source: {self._raw_path}")
            
        with open(self._raw_path, 'r') as file_stream:
            try:
                parsed_yaml = yaml.safe_load(file_stream) or {}
            except yaml.YAMLError as yaml_error:
                raise ValueError(f"Failed to safely compile pipeline YAML architecture: {yaml_error}")
                
        # Inject immutable structure protection
        self._immutable_data = _freeze_config(parsed_yaml)

    @property
    def data(self) -> MappingProxyType:
        """Exposes the raw configuration data block."""
        return self._immutable_data

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieves root config key targets safely."""
        return self._immutable_data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        """Enables direct dictionary indexing lookups: config['paths']['raw_dir']"""
        return self._immutable_data[key]

    def __repr__(self) -> str:
        return f"PipelineConfig(source='{self._raw_path.name}', immutable=True)"
