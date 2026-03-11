"""
GPT Model Implementation - Similar to GPT-2 architecture.
"""
import os
import pickle
import numpy as np
from autograd.engine import Tensor, cross_entropy
from autograd.layers import Module, Linear, Embedding, LayerNorm, PosEmbedding, MHA, MLP


class Block(Module):
    """Transformer block with pre-norm architecture."""
    def __init__(self, config):
        super().__init__()
        dropout = config.get("dropout", 0.1)
        self.ln1 = LayerNorm(config["n_embd"])
        self.mha = MHA(config["n_embd"], config["n_head"], dropout_p=dropout)
        self.ln2 = LayerNorm(config["n_embd"])
        self.mlp = MLP(config["n_embd"], dropout_p=dropout)

    def forward(self, x, training_mode=True):
        x = x + self.mha(self.ln1(x), training_mode=training_mode)
        x = x + self.mlp(self.ln2(x), training_mode=training_mode)
        return x


class GPT(Module):
    """GPT model with configurable size."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = Embedding(config["vocab_size"], config["n_embd"])
        self.pos_embedding = PosEmbedding(config["n_ctx"], config["n_embd"])
        self.blocks = [Block(config) for _ in range(config["n_layer"])]
        self.ln_f = LayerNorm(config["n_embd"])
        self.lm_head = Linear(config["n_embd"], config["vocab_size"], bias=False)

    def forward(self, x, targets=None, training_mode=True):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        x = self.embedding(x)
        x = x + self.pos_embedding(x.data.shape[1])
        for block in self.blocks:
            x = block(x, training_mode=training_mode)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            if not isinstance(targets, Tensor):
                targets = Tensor(targets)
            loss = cross_entropy(logits, targets)
        return logits, loss

    def parameters(self):
        params, seen_ids = [], set()
        for p in self.embedding.parameters():
            if id(p) not in seen_ids:
                params.append(p)
                seen_ids.add(id(p))
        for p in self.pos_embedding.parameters():
            if id(p) not in seen_ids:
                params.append(p)
                seen_ids.add(id(p))
        for block in self.blocks:
            for p in block.parameters():
                if id(p) not in seen_ids:
                    params.append(p)
                    seen_ids.add(id(p))
        for p in self.ln_f.parameters() + self.lm_head.parameters():
            if id(p) not in seen_ids:
                params.append(p)
                seen_ids.add(id(p))
        return params

    def clip_gradients(self, max_norm):
        total_norm = sum(np.linalg.norm(p.grad) ** 2 for p in self.parameters() if p.grad is not None) ** 0.5
        if total_norm > max_norm:
            for p in self.parameters():
                if p.grad is not None:
                    p.grad *= max_norm / (total_norm + 1e-6)

    def save(self, path='checkpoints'):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, 'config.pkl'), 'wb') as f:
            pickle.dump(self.config, f)
        weights = {f'p{i}': p.data for i, p in enumerate(self.parameters())}
        with open(os.path.join(path, 'weights.pkl'), 'wb') as f:
            pickle.dump(weights, f)

    @classmethod
    def load(cls, path='checkpoints'):
        with open(os.path.join(path, 'config.pkl'), 'rb') as f:
            config = pickle.load(f)
        model = cls(config)
        with open(os.path.join(path, 'weights.pkl'), 'rb') as f:
            weights = pickle.load(f)
        for i, p in enumerate(model.parameters()):
            if f'p{i}' in weights:
                p.data = weights[f'p{i}']
        return model

    def generate(self, idx, max_tokens=100, temperature=1.0, top_k=None):
        idx = list(idx) if not isinstance(idx, list) else idx
        for _ in range(max_tokens):
            context = idx[-self.config["n_ctx"]:]
            logits, _ = self(np.array([context]), training_mode=False)
            next_logits = logits.data[0, -1, :] / temperature

            if top_k is not None:
                threshold = np.partition(next_logits, -top_k)[-top_k]
                next_logits[next_logits < threshold] = -np.inf

            probs = np.exp(next_logits - np.max(next_logits))
            probs /= probs.sum()
            idx.append(int(np.random.choice(len(probs), p=probs)))
        return idx
