"""
GPT-2 BPE tokenizer wrapper using tiktoken.
"""
import tiktoken

_ENCODING = "gpt2"

_enc = None

def _get_enc():
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding(_ENCODING)
    return _enc

def encode(text: str) -> list[int]:
    return _get_enc().encode(text, allowed_special={"<|endoftext|>"})

def decode(tokens: list[int]) -> str:
    return _get_enc().decode(tokens)

def vocab_size() -> int:
    return _get_enc().n_vocab
