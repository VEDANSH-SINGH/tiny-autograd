"""
Compare GPT: autograd/model.py vs PyTorch implementation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autograd.model import GPT as AG_GPT
from autograd.backend import xp

np.random.seed(42)
torch.manual_seed(42)

config = {"vocab_size": 50, "n_ctx": 32, "n_embd": 64, "n_layer": 2, "n_head": 4, "dropout": 0}


# ============ PyTorch GPT (matching structure) ============
class PT_MHA(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.n_head, self.head_dim = n_head, dim // n_head
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        attn = F.softmax(q @ k.transpose(-2, -1) * self.scale + 
                         torch.triu(torch.full((T,T), -1e9, device=x.device), 1), dim=-1)
        return self.out_proj((attn @ v).transpose(1, 2).reshape(B, T, C))


class PT_Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["n_embd"])
        self.mha = PT_MHA(cfg["n_embd"], cfg["n_head"])
        self.ln2 = nn.LayerNorm(cfg["n_embd"])
        self.fc1 = nn.Linear(cfg["n_embd"], cfg["n_embd"] * 4)
        self.fc2 = nn.Linear(cfg["n_embd"] * 4, cfg["n_embd"])

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class PT_GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.pos_emb = nn.Embedding(cfg["n_ctx"], cfg["n_embd"])
        self.blocks = nn.ModuleList([PT_Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.lm_head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.size(1), device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


def sync_weights(ag, pt):
    """Copy weights from autograd GPT to PyTorch GPT."""
    pt.tok_emb.weight.data = torch.from_numpy(ag.embedding.weight.data.copy()).float()
    pt.pos_emb.weight.data = torch.from_numpy(ag.pos_embedding.weight.data.copy()).float()
    
    for ag_blk, pt_blk in zip(ag.blocks, pt.blocks):
        pt_blk.ln1.weight.data = torch.from_numpy(ag_blk.ln1.weight.data.copy()).float()
        pt_blk.ln1.bias.data = torch.from_numpy(ag_blk.ln1.bias.data.copy()).float()
        for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
            ag_l, pt_l = getattr(ag_blk.mha, name), getattr(pt_blk.mha, name)
            pt_l.weight.data = torch.from_numpy(ag_l._weight_t.data.T.copy()).float()
            pt_l.bias.data = torch.from_numpy(ag_l.bias.data.copy()).float()
        pt_blk.ln2.weight.data = torch.from_numpy(ag_blk.ln2.weight.data.copy()).float()
        pt_blk.ln2.bias.data = torch.from_numpy(ag_blk.ln2.bias.data.copy()).float()
        pt_blk.fc1.weight.data = torch.from_numpy(ag_blk.mlp.fc1._weight_t.data.T.copy()).float()
        pt_blk.fc1.bias.data = torch.from_numpy(ag_blk.mlp.fc1.bias.data.copy()).float()
        pt_blk.fc2.weight.data = torch.from_numpy(ag_blk.mlp.fc2._weight_t.data.T.copy()).float()
        pt_blk.fc2.bias.data = torch.from_numpy(ag_blk.mlp.fc2.bias.data.copy()).float()
    
    pt.ln_f.weight.data = torch.from_numpy(ag.ln_f.weight.data.copy()).float()
    pt.ln_f.bias.data = torch.from_numpy(ag.ln_f.bias.data.copy()).float()
    pt.lm_head.weight.data = torch.from_numpy(ag.lm_head._weight_t.data.T.copy()).float()


def main():
    ag_model = AG_GPT(config)
    pt_model = PT_GPT(config)
    sync_weights(ag_model, pt_model)
    
    data = np.random.randint(0, config["vocab_size"], 500)
    lr, steps = 0.001, 20
    
    print(f"GPT Comparison: {sum(p.data.size for p in ag_model.parameters()):,} params")
    print(f"{'='*55}\n")
    
    diffs = []
    for step in range(steps):
        np.random.seed(step)
        ix = np.random.randint(len(data) - config["n_ctx"], size=4)
        x = np.stack([data[i:i+config["n_ctx"]] for i in ix])
        y = np.stack([data[i+1:i+config["n_ctx"]+1] for i in ix])
        
        # Autograd
        ag_model.zero_grad()
        _, ag_loss = ag_model(x, y, training_mode=False)
        ag_loss.backward()
        for p in ag_model.parameters():
            p.data -= lr * p.grad
        
        # PyTorch
        pt_model.zero_grad()
        _, pt_loss = pt_model(torch.tensor(x), torch.tensor(y))
        pt_loss.backward()
        with torch.no_grad():
            for p in pt_model.parameters():
                p -= lr * p.grad
        
        diff = abs(ag_loss.data - pt_loss.item())
        diffs.append(diff)
        if (step + 1) % 5 == 0:
            print(f"Step {step+1:2d} | AG: {ag_loss.data:.4f} | PT: {pt_loss.item():.4f} | Diff: {diff:.2e}")
    
    print(f"\n{'='*55}")
    print(f"Initial diff: {diffs[0]:.2e}")
    print(f"Final diff:   {diffs[-1]:.2e}")
    print(f"Max diff:     {max(diffs):.2e}")
    
    if max(diffs) < 0.01:
        print("\n✓ PASS: Losses match (small float drift is normal)")
    else:
        print("\n✗ FAIL: Significant mismatch")


if __name__ == "__main__":
    main()
