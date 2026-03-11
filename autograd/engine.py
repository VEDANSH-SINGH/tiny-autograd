"""
Autograd Engine - Tensor operations with automatic differentiation.
Provides the same interface as torch.Tensor and torch.autograd.
"""
from contextlib import contextmanager
from autograd.backend import xp, to_device
import numpy as np

_grad_enabled = True

@contextmanager
def no_grad():
    """Context manager to disable gradient computation."""
    global _grad_enabled
    prev, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = prev


class Tensor:
    """Multi-dimensional array with automatic differentiation."""
    __slots__ = ('data', 'grad', 'requires_grad', '_prev', '_ops', '_backward', 'shape')
    
    def __init__(self, data, requires_grad=False, parents=(), _ops="", dtype=None):
        if hasattr(data, '__array__'):
            self.data = data if dtype is None else data.astype(dtype)
        else:
            self.data = xp.array(data, dtype=dtype or xp.float32)
        self.data = to_device(self.data)
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = parents
        self._ops = _ops
        self._backward = lambda: None
        self.shape = self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"
    
    def backward(self):
        if not self.requires_grad:
            return
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        
        self.grad = xp.ones_like(self.data)
        for v in reversed(topo):
            v._backward()
            if v.grad is not None and xp.isnan(v.grad).any():
                v.grad = xp.nan_to_num(v.grad)

    def _get_reduce_axes(self, original_shape, broadcasted_shape):
        ndim_diff = len(broadcasted_shape) - len(original_shape)
        new_shape = (1,) * ndim_diff + original_shape
        return tuple(i for i, (o, b) in enumerate(zip(new_shape, broadcasted_shape)) if o == 1 and b > 1)
    
    def _handle_broadcast_gradient(self, grad, target_shape):
        if grad.shape == target_shape:
            return grad
        axes = self._get_reduce_axes(target_shape, grad.shape)
        if axes:
            grad = grad.sum(axis=axes, keepdims=True)
            if grad.ndim > len(target_shape):
                grad = grad.reshape(target_shape)
        return grad
    
    def _accumulate_grad(self, grad):
        self.grad = grad if self.grad is None else self.grad + grad

    def __add__(self, other): 
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out_data = self.data + other.data
        req_grad = (self.requires_grad or other.requires_grad) and _grad_enabled
        out = Tensor(out_data, req_grad, (self, other) if req_grad else (), "+")
        
        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(self._handle_broadcast_gradient(out.grad.copy(), self.data.shape))
            if other.requires_grad:
                other._accumulate_grad(other._handle_broadcast_gradient(out.grad.copy(), other.data.shape))
        out._backward = _backward
        return out
    
    def __radd__(self, other): return self + other
    def __iadd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __isub__(self, other): return self + (-other)

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out_data = self.data * other.data
        req_grad = (self.requires_grad or other.requires_grad) and _grad_enabled
        out = Tensor(out_data, req_grad, (self, other) if req_grad else (), "*")
        
        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(self._handle_broadcast_gradient(out.grad * other.data, self.data.shape))
            if other.requires_grad:
                other._accumulate_grad(other._handle_broadcast_gradient(out.grad * self.data, other.data.shape))
        out._backward = _backward
        return out
        
    def __rmul__(self, other): return self * other
    def __imul__(self, other): return self * other

    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other_val = float(other)
            if other_val == 0:
                raise ZeroDivisionError("Tensor division by zero")
            out = Tensor(self.data / other_val, self.requires_grad, (self,), "/")
            def _backward():
                if self.requires_grad and out.grad is not None:
                    self._accumulate_grad(out.grad / other_val)
            out._backward = _backward
            return out
        return self * (other ** -1.0)

    def __rtruediv__(self, other): return other / self
    def __itruediv__(self, other): return self / other

    def __pow__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data ** other.data
        out = Tensor(out_data, self.requires_grad or other.requires_grad, (self, other), "**")
        
        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                eps = 1e-10
                safe_base = xp.where(xp.abs(self.data) < eps, eps * xp.sign(self.data + eps), self.data)
                grad_self = out.grad * other.data * xp.power(safe_base, other.data - 1)
                self._accumulate_grad(self._handle_broadcast_gradient(grad_self, self.data.shape))
            if other.requires_grad:
                safe_base = xp.where(self.data <= 0, 1e-10, self.data)
                grad_other = xp.nan_to_num(out.grad * out.data * xp.log(safe_base))
                other._accumulate_grad(other._handle_broadcast_gradient(grad_other, other.data.shape))
        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor(-self.data, self.requires_grad, (self,), "-")
        def _backward():
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad(-out.grad)
        out._backward = _backward
        return out

    def log(self):
        eps = 1e-10
        data_safe = xp.maximum(self.data, eps)
        out = Tensor(xp.log(data_safe), self.requires_grad, (self,), "log")
        def _backward():
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad(out.grad / xp.maximum(self.data, eps))
        out._backward = _backward
        return out

    def exp(self):
        out_data = xp.exp(self.data)
        out = Tensor(out_data, self.requires_grad, (self,), "exp")
        def _backward():
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad(out_data * out.grad)
        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.data.shape[-1] != other.data.shape[-2]:
            raise ValueError(f"Matmul shape mismatch: {self.data.shape} @ {other.data.shape}")
        out_data = xp.matmul(self.data, other.data)
        req_grad = (self.requires_grad or other.requires_grad) and _grad_enabled
        
        if not req_grad:
            return Tensor(out_data, False, (), "@")
        
        out = Tensor(out_data, True, (self, other), "@")
        self_req, other_req = self.requires_grad, other.requires_grad
        self_shape, other_shape = self.data.shape, other.data.shape
        
        def _backward():
            if out.grad is None:
                return
            if self_req:
                grad = xp.matmul(out.grad, xp.swapaxes(other.data, -1, -2))
                self._accumulate_grad(self._handle_broadcast_gradient(grad, self_shape))
            if other_req:
                grad = xp.matmul(xp.swapaxes(self.data, -1, -2), out.grad)
                other._accumulate_grad(other._handle_broadcast_gradient(grad, other_shape))
        out._backward = _backward
        return out
    
    def transpose(self, axes=None):
        out = Tensor(xp.transpose(self.data, axes=axes), self.requires_grad, (self,), "transpose")
        def _backward():
            if not self.requires_grad or out.grad is None:
                return
            if axes is None:
                self._accumulate_grad(xp.transpose(out.grad))
            else:
                inv_axes = tuple(xp.argsort(xp.array(axes)).tolist())
                self._accumulate_grad(xp.transpose(out.grad, axes=inv_axes))
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, (self,), "sum")
        def _backward():
            if not self.requires_grad or out.grad is None:
                return
            if axis is None:
                grad = xp.full(self.data.shape, out.grad)
            elif keepdims:
                grad = xp.broadcast_to(out.grad, self.data.shape)
            else:
                axes = [ax if ax >= 0 else self.data.ndim + ax for ax in (axis if isinstance(axis, tuple) else (axis,))]
                shape = list(out.grad.shape)
                for ax in sorted(axes):
                    shape.insert(ax, 1)
                grad = xp.broadcast_to(xp.reshape(out.grad, shape), self.data.shape)
            self._accumulate_grad(grad)
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            N = int(xp.prod(xp.array(self.data.shape)))
        else:
            axes = tuple(ax if ax >= 0 else self.data.ndim + ax for ax in (axis if isinstance(axis, tuple) else (axis,)))
            N = int(xp.prod(xp.array([self.data.shape[ax] for ax in axes])))
        out = self.sum(axis=axis, keepdims=keepdims) / N
        out._ops = "mean"
        return out

    def reshape(self, *shape):
        out = Tensor(xp.reshape(self.data, shape), self.requires_grad, (self,), "reshape")
        def _backward():
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad(xp.reshape(out.grad, self.data.shape))
        out._backward = _backward
        return out

    def max(self, axis=None, keepdims=False):
        out = Tensor(xp.max(self.data, axis=axis, keepdims=keepdims), self.requires_grad, (self,), "max")
        def _backward():
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad(out.grad * (self.data == xp.max(self.data, axis=axis, keepdims=keepdims)))
        out._backward = _backward
        return out
    
    def __getitem__(self, idx):
        out = Tensor(self.data[idx], self.requires_grad, (self,), "getitem")
        def _backward():
            if not self.requires_grad or out.grad is None:
                return
            grad = xp.zeros_like(self.data)
            if isinstance(idx, (int, np.integer, slice)):
                grad[idx] = out.grad
            elif hasattr(idx, 'dtype') and idx.dtype == bool:
                grad[idx] = out.grad
            elif hasattr(idx, '__iter__') and not isinstance(idx, tuple):
                xp.add.at(grad, idx, out.grad)
            elif isinstance(idx, tuple):
                if any(hasattr(i, '__iter__') for i in idx):
                    xp.add.at(grad, idx, out.grad)
                else:
                    grad[idx] = out.grad
            else:
                grad[idx] = out.grad
            self._accumulate_grad(grad)
        out._backward = _backward
        return out

    def sqrt(self):
        return self ** 0.5

    def gelu(self):
        c = 0.7978845608028654
        x = self.data
        x_cubed = x * x * x
        inner = c * (x + 0.044715 * x_cubed)
        tanh_inner = xp.tanh(inner)
        out_data = 0.5 * x * (1 + tanh_inner)
        out = Tensor(out_data, self.requires_grad, (self,), "gelu")
        
        def _backward():
            if self.requires_grad and out.grad is not None:
                x_sq = self.data * self.data
                inner = c * (self.data + 0.044715 * self.data * x_sq)
                th = xp.tanh(inner)
                sech2 = 1 - th * th
                grad = 0.5 * (1 + th) + 0.5 * self.data * sech2 * c * (1 + 3 * 0.044715 * x_sq)
                self._accumulate_grad(out.grad * grad)
        out._backward = _backward
        return out


def softmax(tensor, axis=-1):
    shifted = tensor - tensor.max(axis=axis, keepdims=True)
    exp_values = shifted.exp()
    return exp_values / exp_values.sum(axis=axis, keepdims=True)


def cross_entropy(logits, targets):
    """Cross-entropy loss for [B,T,C] logits and [B,T] targets."""
    if not isinstance(logits, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("Inputs must be Tensor objects")
    if logits.data.ndim != 3 or targets.data.ndim != 2:
        raise ValueError(f"Expected [B,T,C] logits, [B,T] targets. Got {logits.data.shape}, {targets.data.shape}")
    
    B, T, C = logits.data.shape
    logits_flat = logits.reshape(B * T, C)
    probs = softmax(logits_flat, axis=1)
    
    target_idx = targets.data.reshape(-1).astype(int)
    one_hot = xp.zeros((B * T, C), dtype=logits.data.dtype)
    one_hot[xp.arange(B * T), target_idx] = 1
    
    target_probs = (probs * Tensor(one_hot)).sum(axis=1)
    return -(target_probs + 1e-10).log().mean()


class Parameter(Tensor):
    """A Tensor that is automatically registered as a module parameter."""
    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)
    
    def __repr__(self):
        return f"Parameter(shape={self.shape})"
