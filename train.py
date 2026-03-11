"""
Training script for GPT using custom autograd implementation.
"""
import numpy as np
import random
import time
from autograd.model import GPT
from autograd.optimizers import AdamW
from utils.tokenizer import encode, decode, vocab_size


config = {
    "vocab_size": vocab_size(),
    "n_ctx": 128,
    "n_embd": 64,
    "n_layer": 6,
    "n_head": 4,
}
batch_size = 16
learning_rate = 1e-3
max_iters = 5000
eval_interval = 500
eval_iters = 50

np.random.seed(42)
random.seed(42)


def main():
    print("Loading data...")
    with open("data/formatted_movie_lines.txt", "r") as f:
        text = f.read()

    data = np.array(encode(text))
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    print(f"Vocab size: {config['vocab_size']}")
    print(f"Train tokens: {len(train_data):,}, Val tokens: {len(val_data):,}")

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = np.random.randint(len(d) - config["n_ctx"], size=batch_size)
        x = np.stack([d[i:i+config["n_ctx"]] for i in ix])
        y = np.stack([d[i+1:i+config["n_ctx"]+1] for i in ix])
        return x, y

    def estimate_loss(model):
        out = {}
        for split in ['train', 'val']:
            losses = []
            for _ in range(eval_iters):
                x, y = get_batch(split)
                _, loss = model(x, y, training_mode=False)
                if loss:
                    losses.append(loss.data)
            out[split] = np.mean(losses)
        return out

    model = GPT(config)
    optimizer = AdamW(model.parameters(), lr=learning_rate)

    print(f"Parameters: {sum(p.data.size for p in model.parameters()) / 1e6:.2f}M")
    print(f"Training for {max_iters} iterations...")

    start = time.time()
    for i in range(max_iters):
        if i % eval_interval == 0:
            losses = estimate_loss(model)
            print(f"Step {i}: train={losses['train']:.4f}, val={losses['val']:.4f}, time={time.time()-start:.1f}s")
            sample = model.generate(encode(" "), max_tokens=50)
            print(f"Sample: {decode(sample)}")

        x, y = get_batch('train')
        _, loss = model(x, y, training_mode=True)

        optimizer.zero_grad()
        if loss:
            loss.backward()
            optimizer.step()

    print("Training complete!")


if __name__ == "__main__":
    main()
