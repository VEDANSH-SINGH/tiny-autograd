"""
Neural Network Layers - Similar to torch.nn modules.
"""
from autograd.backend import xp, to_numpy
from autograd.engine import Tensor, Parameter, softmax


class Module:
    """Base class for all neural network modules. Similar to torch.nn.Module."""
    
    def __init__(self):
        self._modules = {}
        self._parameters = {}
    
    def __setattr__(self, name, value):
        if isinstance(value, Module):
            if not hasattr(self, '_modules'):
                object.__setattr__(self, '_modules', {})
            self._modules[name] = value
        elif isinstance(value, Parameter):
            if not hasattr(self, '_parameters'):
                object.__setattr__(self, '_parameters', {})
            self._parameters[name] = value
        elif isinstance(value, Tensor) and getattr(value, 'requires_grad', False):
            if not hasattr(self, '_parameters'):
                object.__setattr__(self, '_parameters', {})
            self._parameters[name] = value
        object.__setattr__(self, name, value)
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement forward()")
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self):
        params, seen_ids = [], set()
        for param in getattr(self, '_parameters', {}).values():
            if id(param) not in seen_ids:
                params.append(param)
                seen_ids.add(id(param))
        for module in getattr(self, '_modules', {}).values():
            for param in module.parameters():
                if id(param) not in seen_ids:
                    params.append(param)
                    seen_ids.add(id(param))
        return params
    
    def zero_grad(self):
        for param in self.parameters():
            param.grad = xp.zeros_like(param.data)


class Linear(Module):
    """Fully connected layer. Similar to torch.nn.Linear."""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        scale = float(xp.sqrt(2.0 / in_features))
        self._weight_t = Parameter(xp.ascontiguousarray(xp.random.randn(in_features, out_features) * scale))
        self.bias = Parameter(xp.zeros(out_features)) if bias else None
        self.in_features = in_features
        self.out_features = out_features
    
    @property
    def weight(self):
        return self._weight_t.transpose((1, 0))
    
    def forward(self, x):
        out = x @ self._weight_t
        return out + self.bias if self.bias else out


class Embedding(Module):
    """Lookup table for embeddings. Similar to torch.nn.Embedding."""
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = Parameter(xp.random.randn(num_embeddings, embedding_dim))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        
    def forward(self, x):
        idx = to_numpy(x.data if isinstance(x, Tensor) else x).astype(int)
        if idx.min() < 0 or idx.max() >= self.num_embeddings:
            raise IndexError(f"Embedding index out of bounds [0, {self.num_embeddings-1}]")
        if idx.ndim == 2:
            B, T = idx.shape
            return self.weight[idx.reshape(-1)].reshape(B, T, self.embedding_dim)
        return self.weight[idx]


class PosEmbedding(Module):
    """Learnable positional embeddings."""
    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()
        self.weight = Parameter(xp.random.randn(max_seq_len, embedding_dim) * 0.02)
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim
    
    def forward(self, seq_len):
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} > max {self.max_seq_len}")
        return self.weight[xp.arange(seq_len)]


class LayerNorm(Module):
    """Layer normalization. Similar to torch.nn.LayerNorm."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(xp.ones(dim))
        self.bias = Parameter(xp.zeros(dim))
        
    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return self.weight * (x - mean) / (var.sqrt() + self.eps) + self.bias


class Dropout(Module):
    """Dropout layer. Similar to torch.nn.Dropout."""
    def __init__(self, p=0.2):
        super().__init__()
        self.p = p
        self.scale = 1.0 / (1.0 - p) if p < 1 else 1.0

    def forward(self, x, training_mode=True):
        if not training_mode or self.p == 0:
            return x
        mask = Tensor((xp.random.rand(*x.data.shape) > self.p).astype(x.data.dtype) * self.scale)
        return x * mask


def gelu(x):
    """GELU activation function."""
    return x.gelu()


class MHA(Module):
    """Multi-Head Attention. Similar to torch.nn.MultiheadAttention."""
    def __init__(self, dim, num_heads, head_dim=None, dropout_p=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = head_dim or dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        self.scale = 1.0 / float(xp.sqrt(self.head_dim))
        self.q_proj = Linear(dim, dim)
        self.k_proj = Linear(dim, dim)
        self.v_proj = Linear(dim, dim)
        self.out_proj = Linear(dim, dim)
        self.attn_dropout = Dropout(dropout_p)
        self.proj_dropout = Dropout(dropout_p)

    def forward(self, x, training_mode=True):
        B, T, _ = x.data.shape
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        k = self.k_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        v = self.v_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        
        scores = q @ k.transpose((0, 1, 3, 2)) * self.scale
        mask = Tensor(xp.triu(xp.full((T, T), -1e9), k=1))
        attn = softmax(scores + mask, axis=-1)
        attn = self.attn_dropout(attn, training_mode=training_mode)
        
        out = (attn @ v).transpose((0, 2, 1, 3)).reshape(B, T, self.dim)
        return self.proj_dropout(self.out_proj(out), training_mode=training_mode)


class MLP(Module):
    """Feed-forward network with GELU activation."""
    def __init__(self, dim, hidden_dim=None, dropout_p=0.2):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = Linear(dim, hidden_dim)
        self.fc2 = Linear(hidden_dim, dim)
        self.dropout = Dropout(dropout_p)

    def forward(self, x, training_mode=True):
        return self.fc2(self.dropout(gelu(self.fc1(x)), training_mode=training_mode))
