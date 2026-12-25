"""batchresize - GPU batch image resizer (nvJPEG + CUDA resampling)."""

from __future__ import annotations

import atexit
import os
import sys
import warnings

# Filter harmless CuPy CUDA_PATH detection warning when using standalone wheels on Windows
warnings.filterwarnings("ignore", message=r".*CUDA path could not be detected.*", category=UserWarning)


def _silence_c_stderr_on_exit() -> None:
    """Silence C runtime stderr right before DLL unloading to suppress cuDevicePrimaryCtxRelease noise."""
    try:
        sys.stderr.flush()
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception:
        pass


atexit.register(_silence_c_stderr_on_exit)

__version__ = "0.2.0"

