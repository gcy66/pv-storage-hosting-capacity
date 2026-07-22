"""分布式光伏模型。"""

from src.pv.model import PVInstallation, add_pv_installations, default_pv_installations
from src.pv.profiles import load_synthetic_profiles

__all__ = [
    "PVInstallation",
    "add_pv_installations",
    "default_pv_installations",
    "load_synthetic_profiles",
]

