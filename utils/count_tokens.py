import pandas as pd
import glob
from pathlib import Path

def analyze_token_counts(file_path):
    """Analyze token counts for a single CSV file"""
    df = pd.read_csv(file_path)
    
    # Convert string representation of list to actual list
    df['tokenized_text'] = df['tokenized_text'].apply(eval)
    
    # Calculate statistics
    token_lengths = df['tokenized_text'].apply(len)
    stats = {
        'total_sequences': len(df),
        'total_tokens': token_lengths.sum(),
        'avg_tokens_per_sequence': token_lengths.mean(),
        'max_tokens': token_lengths.max(),
        'min_tokens': token_lengths.min(),
    }
    
    return stats

def main():
    # Configuration
    base_dir = '/home/nxtwave-tech/Documents/personal/autograd_from_scratch/data'
    train_dir = f"{base_dir}/train"
    
    # Get all CSV files in train directory
    csv_files = glob.glob(f"{train_dir}/*.csv")
    
    # Initialize counters
    total_stats = {
        'total_sequences': 0,
        'total_tokens': 0,
        'max_tokens': 0,
        'min_tokens': float('inf')
    }
    
    # Process each file
    for file_path in csv_files:
        print(f"\nAnalyzing file: {Path(file_path).name}")
        stats = analyze_token_counts(file_path)
        
        # Update total statistics
        total_stats['total_sequences'] += stats['total_sequences']
        total_stats['total_tokens'] += stats['total_tokens']
        total_stats['max_tokens'] = max(total_stats['max_tokens'], stats['max_tokens'])
        total_stats['min_tokens'] = min(total_stats['min_tokens'], stats['min_tokens'])
        
        # Print file-specific statistics
        print(f"Sequences in file: {stats['total_sequences']:,}")
        print(f"Tokens in file: {stats['total_tokens']:,}")
        print(f"Average tokens per sequence: {stats['avg_tokens_per_sequence']:.2f}")
        print(f"Max tokens in sequence: {stats['max_tokens']}")
        print(f"Min tokens in sequence: {stats['min_tokens']}")
    
    # Print overall statistics
    print("\nOverall Statistics:")
    print(f"Total sequences: {total_stats['total_sequences']:,}")
    print(f"Total tokens: {total_stats['total_tokens']:,}")
    print(f"Average tokens per sequence: {total_stats['total_tokens'] / total_stats['total_sequences']:.2f}")
    print(f"Max tokens in any sequence: {total_stats['max_tokens']}")
    print(f"Min tokens in any sequence: {total_stats['min_tokens']}")

if __name__ == "__main__":
    main() 