__version__ = '0.1.0.dev0'
from .core import fit, IdentificationError
from .prepared import prepare_estimator

__all__ = ["fit", "IdentificationError", "prepare_estimator"]
