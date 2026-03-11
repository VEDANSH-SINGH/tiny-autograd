"""
Autograd - A PyTorch-like automatic differentiation library.

Example:
    from autograd import Tensor, no_grad
    from autograd.layers import Linear, Module
    from autograd.optimizers import AdamW
    
    x = Tensor([1, 2, 3], requires_grad=True)
    y = (x * 2).sum()
    y.backward()
    print(x.grad)  # [2, 2, 2]
"""

from autograd.engine import (
    Tensor,
    Parameter,
    no_grad,
    softmax,
    cross_entropy,
)

from autograd.backend import (
    xp,
    use_cuda,
    use_cpu,
    get_device,
    is_cuda_available,
)

__all__ = [
    'Tensor',
    'Parameter',
    'no_grad',
    'softmax',
    'cross_entropy',
    'xp',
    'use_cuda',
    'use_cpu',
    'get_device',
    'is_cuda_available',
]
