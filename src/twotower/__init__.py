"""Two-Tower Self-Supervised Vision Transformer Package."""

import os

# PyTorch reads this flag when it starts, so set it before torch is first imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.1.0"
