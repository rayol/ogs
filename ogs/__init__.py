"""OGS: Outlier-based Gene Selection (Mendonca-Neto et al., TCBB 2022)."""
from .config import Config, load_config
from .errors import OGSError
from .model import OGSClassifier

__all__ = ["Config", "OGSClassifier", "OGSError", "load_config"]
