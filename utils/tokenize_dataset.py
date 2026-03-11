import pandas as pd
import tiktoken
from pathlib import Path
import glob

def initialize_tokenizer():
    """Initialize the GPT-2 tokenizer"""
    return tiktoken.get_encoding("gpt2")

def tokenize_text(text, tokenizer):
    """Tokenize text using GPT-2 tokenizer"""
    # Tokenize the text
    tokens = tokenizer.encode(text)
    return tokens

def process_parquet_file(file_path, tokenizer, output_dir):
    """Process a single parquet file and save tokenized output"""
    # Extract file number for naming
    file_name = Path(file_path).stem
    output_file = f"{output_dir}/train_{file_name}.csv"
    
    # Read parquet file
    df = pd.read_parquet(file_path)
    
    # Tokenize text
    df['tokenized_text'] = df['text'].apply(lambda x: tokenize_text(x, tokenizer))
    
    # Save to CSV
    df[['text', 'tokenized_text']].to_csv(output_file, index=False)
    print(f"Processed and saved: {output_file}")

def main():
    base_dir = '/home/nxtwave-tech/Documents/personal/autograd_from_scratch/data'
    tokenizer = initialize_tokenizer()
    for data_split in ['train', 'validation']:
        input_dir = f"{base_dir}/{data_split}"
        output_dir = input_dir
        parquet_files = glob.glob(f"{input_dir}/*.parquet")
        print(f"\nProcessing {data_split} files...")
        for file_path in parquet_files:
            process_parquet_file(file_path, tokenizer, output_dir)

if __name__ == "__main__":
    main() 