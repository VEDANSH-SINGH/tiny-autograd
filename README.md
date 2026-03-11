# Autograd from Scratch

A PyTorch-like automatic differentiation library implemented in pure Python/NumPy. This project provides the same API as PyTorch while being fully transparent and educational.

## Features

- **Tensor with Autograd**: Full automatic differentiation with dynamic computation graphs
- **Neural Network Layers**: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`, `MHA`, `MLP`
- **Module System**: PyTorch-style `Module` base class with `parameters()`, `state_dict()`, `train()`/`eval()`
- **Optimizers**: `SGD`, `Adam`, `AdamW` with momentum and weight decay
- **LR Schedulers**: `StepLR`, `CosineAnnealingLR`, `LinearWarmupCosineAnnealing`
- **GPU Support**: Optional CuPy backend for CUDA acceleration
- **GPT Model**: Complete GPT-2 style transformer implementation

## Installation

```bash
git clone https://github.com/yourusername/autograd_from_scratch.git
cd autograd_from_scratch
pip install numpy

# Optional: GPU support
pip install cupy-cuda11x  # or cupy-cuda12x depending on your CUDA version
```

## Quick Start

```python
from autograd import Tensor, no_grad
from autograd.layers import Linear, Module
from autograd.optimizers import Adam

# Basic tensor operations
x = Tensor([1, 2, 3], requires_grad=True)
y = (x ** 2).sum()
y.backward()
print(x.grad)  # [2, 4, 6]

# Define a model
class MLP(Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = Linear(in_dim, hidden_dim)
        self.fc2 = Linear(hidden_dim, out_dim)
    
    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

model = MLP(10, 32, 2)
optimizer = Adam(model.parameters(), lr=0.001)

# Training loop
for _ in range(100):
    pred = model(Tensor(data))
    loss = ((pred - target) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Inference (no gradient tracking)
with no_grad():
    output = model(Tensor(test_data))
```

## Project Structure

```
autograd_from_scratch/
├── autograd/
│   ├── __init__.py      # Package exports
│   ├── engine.py        # Tensor, autograd, loss functions
│   ├── layers.py        # Module, Linear, Embedding, LayerNorm, MHA, MLP
│   ├── model.py         # GPT model implementation
│   ├── optimizers.py    # SGD, Adam, AdamW, LR schedulers
│   └── backend.py       # NumPy/CuPy backend switching
├── train.py             # Training script for GPT
├── generate.py          # Text generation with trained model
├── examples/
│   └── compare_pytorch.py  # Side-by-side comparison with PyTorch
└── README.md
```

## API Comparison with PyTorch

| Feature | This Library | PyTorch |
|---------|-------------|---------|
| Tensor creation | `Tensor([1,2,3], requires_grad=True)` | `torch.tensor([1,2,3], requires_grad=True)` |
| No gradient context | `with no_grad():` | `with torch.no_grad():` |
| Detach | `x.detach()` | `x.detach()` |
| Module base class | `class Net(Module):` | `class Net(nn.Module):` |
| Parameters | `model.parameters()` | `model.parameters()` |
| State dict | `model.state_dict()` | `model.state_dict()` |
| Adam optimizer | `Adam(params, lr=0.001)` | `torch.optim.Adam(params, lr=0.001)` |

## GPU Support

```python
from autograd.backend import use_cuda, use_cpu, is_cuda_available

if is_cuda_available():
    use_cuda()  # All operations now run on GPU
    
# Switch back to CPU
use_cpu()
```

## Training GPT

```bash
# Prepare your data in data/formatted_movie_lines.txt
python train.py
```

## Generating Text

```bash
python generate.py
```

## Performance

This implementation prioritizes **clarity and educational value** over performance. The same API as PyTorch is provided, but:

- **PyTorch**: Uses C++/CUDA kernels (ATen library) with minimal Python overhead
- **This library**: Pure Python with NumPy, incurring Python function call overhead

Expect ~10-50x slower than PyTorch on CPU. The algorithms and gradients are identical.

## License

MIT
