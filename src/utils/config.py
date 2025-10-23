"""
Configuration management utility for the RAG evaluation project.
Handles loading configuration from YAML files with fallback to defaults.
"""
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

# Default configuration values
DEFAULT_CONFIG = {
    "paths": {"data_dir": "data", "output_dir": "output", "logs_dir": "logs"},
    "rag": {
        "default_chunk_size": 2048,
        "default_model": "mistral-medium",
        "embedding_model": "mistral-embed",
        "max_retrieved_chunks": 2,
    },
    "dataset": {
        "default_dataset": "paulgrahamQA",
        "supported_formats": [".txt", ".md", ".pdf"],
    },
    "naming": {
        "results_file": "results.json",
        "answers_file": "answers_{dataset_name}.json",
        "config_file": "config.yaml",
    },
    "output": {
        "create_timestamped_folders": True,
        "save_intermediate_results": True,
        "compress_results": False,
    },
    "display": {
        "max_content_length": 500,
        "show_progress_bars": True,
        "color_scheme": "default",
    },
    "api": {
        "timeout": 30,
        "max_retries": 3,
        "rate_limit_delay": 1.0,
        "embedding_batch_size": 32,
    },
    "validation": {
        "validate_loaded_data": True,
        "check_file_consistency": True,
        "strict_mode": False,
    },
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file with fallback to defaults.

    Args:
        config_path: Path to config file. If None, looks for config.yaml in project root.

    Returns:
        Dictionary containing the configuration.
    """
    if config_path is None:
        # Look for config.yaml in project root
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        return DEFAULT_CONFIG.copy()

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # Merge with defaults to ensure all required keys exist
        return _merge_configs(DEFAULT_CONFIG, config)

    except (yaml.YAMLError, Exception):
        return DEFAULT_CONFIG.copy()


def _merge_configs(default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge user configuration with defaults.

    Args:
        default: Default configuration dictionary
        user: User configuration dictionary

    Returns:
        Merged configuration dictionary
    """
    result = default.copy()

    for key, value in user.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_configs(result[key], value)
        else:
            result[key] = value

    return result


def get_config() -> Dict[str, Any]:
    """
    Convenience function to load configuration.

    Returns:
        Configuration dictionary
    """
    return load_config()


if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    print("Configuration loaded successfully")
    print(f"Data directory: {config['paths']['data_dir']}")
    print(f"Output directory: {config['paths']['output_dir']}")
    print(f"Default model: {config['rag']['default_model']}")
