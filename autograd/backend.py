"""
Backend abstraction for NumPy/CuPy switching.
Use `xp` instead of `np` for device-agnostic code.
"""
import numpy as np

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

_backend = np
_device = 'cpu'


def use_cuda():
    """Switch to CuPy (GPU) backend."""
    global _backend, _device
    if not CUPY_AVAILABLE:
        raise RuntimeError("CuPy not installed. Install with: pip install cupy-cuda11x")
    _backend = cp
    _device = 'cuda'


def use_cpu():
    """Switch to NumPy (CPU) backend."""
    global _backend, _device
    _backend = np
    _device = 'cpu'


def get_device():
    return _device


def is_cuda_available():
    return CUPY_AVAILABLE


def get_backend():
    return _backend


class BackendProxy:
    """Proxy that forwards to current backend (numpy or cupy)."""
    def __getattr__(self, name):
        return getattr(_backend, name)
    
    def __repr__(self):
        return f"Backend({_device})"


xp = BackendProxy()


def to_numpy(arr):
    """Convert array to numpy."""
    if CUPY_AVAILABLE and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return arr


def to_device(arr):
    """Convert array to current device."""
    if _device == 'cuda' and CUPY_AVAILABLE and isinstance(arr, np.ndarray):
        return cp.asarray(arr)
    return arr
