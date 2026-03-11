"""
Optimizers - Similar to torch.optim.
"""
from autograd.backend import xp


class Optimizer:
    """Base class for all optimizers."""
    def __init__(self, params, lr=0.001):
        self.params = list(params)
        self.lr = lr
        self.state = {}
    
    def zero_grad(self):
        for p in self.params:
            p.grad = xp.zeros_like(p.data)
    
    def step(self):
        raise NotImplementedError


class AdamW(Optimizer):
    """AdamW optimizer with decoupled weight decay."""
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr)
        self.b1, self.b2, self.eps, self.wd = betas[0], betas[1], eps, weight_decay
        for i, p in enumerate(self.params):
            self.state[i] = {'m': xp.zeros_like(p.data), 'v': xp.zeros_like(p.data), 't': 0}
    
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            s = self.state[i]
            s['t'] += 1
            s['m'] = self.b1 * s['m'] + (1 - self.b1) * p.grad
            s['v'] = self.b2 * s['v'] + (1 - self.b2) * p.grad ** 2
            m_hat = s['m'] / (1 - self.b1 ** s['t'])
            v_hat = s['v'] / (1 - self.b2 ** s['t'])
            p.data -= self.lr * m_hat / (xp.sqrt(v_hat) + self.eps)
            if self.wd:
                p.data -= self.lr * self.wd * p.data
