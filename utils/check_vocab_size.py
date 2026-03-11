import tiktoken

def initialize_tokenizer():
    """Initialize the GPT-2 tokenizer"""
    return tiktoken.get_encoding("gpt2")

def get_vocab_size(tokenizer):
    """Get the vocabulary size of the GPT-2 tokenizer"""
    return tokenizer.n_vocab

def main():
    # Initialize tokenizer
    tokenizer = initialize_tokenizer()
    
    # Get and print vocabulary size
    vocab_size = get_vocab_size(tokenizer)
    print(f"GPT-2 tokenizer vocabulary size: {vocab_size}")
    
    # Optionally, print some example tokens
    print("\nExample tokens:")
    for i in range(min(10, vocab_size)):
        print(f"ID {i}: {bytes(tokenizer.decode_single_token_bytes(i)).decode('utf-8', errors='replace')}")

if __name__ == "__main__":
    main() 