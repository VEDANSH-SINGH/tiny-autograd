"""
Inference script - Load a trained model and generate text.
"""
import pickle
import os
import numpy as np
from autograd.model import GPT
from utils.tokenizer import encode, decode


def load_checkpoint(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def main(checkpoint_path='checkpoints/ckpt_iter_12000.pkl',
         prompt="Hello",
         max_tokens=100,
         temperature=0.8,
         top_k=40):

    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return

    ckpt = load_checkpoint(checkpoint_path)
    config = ckpt['config']

    print("Loading model...")
    model = GPT(config)
    params = model.parameters()
    weights = ckpt['model_state_dict']

    if len(params) != len(weights):
        raise ValueError(f"Param mismatch: model={len(params)}, checkpoint={len(weights)}")

    for i, p in enumerate(params):
        p.data = np.array(weights[i])
        p.requires_grad = False

    print(f"Model loaded ({sum(p.data.size for p in params)/1e6:.2f}M params)")

    input_ids = encode(prompt) if prompt else encode(" ")

    print(f"\nPrompt: '{prompt}'")
    print(f"Generating {max_tokens} tokens (temp={temperature}, top_k={top_k})...\n")

    output = model.generate(input_ids, max_tokens, temperature, top_k)
    print(decode(output))


if __name__ == "__main__":
    main(
        checkpoint_path='checkpoints/ckpt_iter_12000.pkl',
        prompt="PATRICK: How are you?",
        max_tokens=200,
        temperature=0.6,
        top_k=5
    )
