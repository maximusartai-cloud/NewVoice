"""VocalFolds: a physical vocal-fold + formant voice engine for AI agents."""

from .synth import Voice
from .voices import EMOTIONS, VOICES

__version__ = "0.1.0"
__all__ = ["Voice", "VOICES", "EMOTIONS", "__version__"]
