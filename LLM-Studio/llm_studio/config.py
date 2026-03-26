"""Configuration management for LLM Studio."""

import os
import platform
import yaml
from pathlib import Path


def get_default_config_path() -> Path:
    return Path(__file__).parent.parent / "config.yaml"


def get_platform_info() -> dict:
    """Get current platform information."""
    import psutil
    import torch

    gpu_info = "N/A"
    gpu_memory = 0
    cuda_available = torch.cuda.is_available()

    if cuda_available:
        gpu_info = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)

    # Check for Apple MPS
    mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

    ram = psutil.virtual_memory()

    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_total_gb": round(ram.total / (1024 ** 3), 1),
        "ram_available_gb": round(ram.available / (1024 ** 3), 1),
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "gpu": gpu_info,
        "gpu_memory_gb": round(gpu_memory, 1),
    }


def get_device() -> str:
    """Get the best available compute device."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Config:
    """Application configuration loaded from YAML."""

    def __init__(self, config_path: str | Path | None = None):
        if config_path is None:
            config_path = get_default_config_path()
        self.config_path = Path(config_path)
        self._data = {}
        self.load()

    def load(self):
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}
        self._resolve_paths()

    def _resolve_paths(self):
        base = self.config_path.parent
        for key in ("models_dir", "finetune_output_dir", "datasets_dir"):
            val = self._data.get(key, f"./{key.replace('_dir', '')}")
            p = Path(val)
            if not p.is_absolute():
                p = base / p
            p.mkdir(parents=True, exist_ok=True)
            self._data[key] = str(p.resolve())

    @property
    def models_dir(self) -> Path:
        return Path(self._data["models_dir"])

    @property
    def finetune_output_dir(self) -> Path:
        return Path(self._data["finetune_output_dir"])

    @property
    def datasets_dir(self) -> Path:
        return Path(self._data["datasets_dir"])

    @property
    def inference(self) -> dict:
        return self._data.get("inference", {})

    @property
    def finetune(self) -> dict:
        return self._data.get("finetune", {})

    @property
    def model_registry(self) -> list:
        return self._data.get("model_registry", [])

    def get(self, key, default=None):
        return self._data.get(key, default)
