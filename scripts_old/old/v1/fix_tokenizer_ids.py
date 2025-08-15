#!/usr/bin/env python3
"""Fix existing tokenizer by reordering token IDs based on frequency

This script takes an existing tokenizer.json and encoded sequences,
counts the actual frequency of each token in the corpus, and reassigns
IDs based on frequency (most common = lowest ID).

Usage:
    python fix_tokenizer_ids.py --tokenizer old_tokenizer.json \
                                --encoded encoded_train.jsonl \
                                --output fixed_tokenizer.json
"""

import json
import argparse
from collections import Counter
from typing import Dict, List, Tuple
import os
from tqdm import tqdm

def load_tokenizer(path: str) -> dict:
    """Load tokenizer from JSON file"""
    print(f"Loading tokenizer from {path}")
    with open(path, 'r') as f:
        return json.load(f)

def count_token_frequencies(encoded_path: str, token2id: Dict[str, int]) -> Counter:
    """Count frequency of each token ID in encoded sequences"""
    print(f"Counting token frequencies in {encoded_path}")
    
    # Create reverse mapping
    id2token = {v: k for k, v in token2id.items()}
    
    # Count frequencies
    token_freq = Counter()
    
    # Handle both JSONL and JSON formats
    if encoded_path.endswith('.jsonl'):
        # JSONL format (one sequence per line)
        with open(encoded_path, 'r') as f:
            for line in tqdm(f, desc="Processing sequences"):
                try:
                    data = json.loads(line.strip())
                    ids = data.get('ids', [])
                    for id in ids:
                        if id in id2token:
                            token_freq[id2token[id]] += 1
                except:
                    continue
    else:
        # Regular JSON format (list of sequences)
        with open(encoded_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, list):
                # List of sequences
                for seq in tqdm(data, desc="Processing sequences"):
                    if isinstance(seq, list):
                        # Just a list of token strings
                        for token in seq:
                            if token in token2id:
                                token_freq[token] += 1
                    elif isinstance(seq, dict) and 'ids' in seq:
                        # Dict with 'ids' field
                        for id in seq['ids']:
                            if id in id2token:
                                token_freq[id2token[id]] += 1
    
    return token_freq

def count_frequencies_from_multiple_files(file_patterns: List[str], token2id: Dict[str, int]) -> Counter:
    """Count frequencies from multiple encoded files"""
    total_freq = Counter()
    
    for pattern in file_patterns:
        if os.path.exists(pattern):
            freq = count_token_frequencies(pattern, token2id)
            total_freq.update(freq)
            print(f"  Added {len(freq)} unique tokens from {pattern}")
        else:
            print(f"  Warning: {pattern} not found, skipping")
    
    return total_freq

def reorder_token_ids(token2id: Dict[str, int], token_freq: Counter) -> Dict[str, int]:
    """Reorder token IDs based on frequency"""
    print("\nReordering tokens by frequency...")
    
    # Always reserve ID 0 and 1 for special tokens
    new_token2id = {}
    new_token2id['<PAD>'] = 0
    new_token2id['<UNK>'] = 1
    
    # Get all tokens that appear in the corpus
    tokens_in_corpus = set(token_freq.keys())
    
    # Also include all tokens from original tokenizer (even if not in corpus)
    all_tokens = set(token2id.keys())
    
    # Tokens that are in tokenizer but not in corpus get frequency 0
    for token in all_tokens:
        if token not in token_freq:
            token_freq[token] = 0
    
    # Sort tokens by frequency (descending), then alphabetically for stability
    # Skip PAD and UNK as they're already assigned
    sorted_tokens = sorted(
        [(tok, freq) for tok, freq in token_freq.items() 
         if tok not in ['<PAD>', '<UNK>']],
        key=lambda x: (-x[1], x[0])
    )
    
    # Assign IDs starting from 2
    next_id = 2
    for token, freq in sorted_tokens:
        new_token2id[token] = next_id
        next_id += 1
    
    # Statistics
    print(f"Total unique tokens: {len(new_token2id)}")
    print(f"Tokens found in corpus: {len(tokens_in_corpus)}")
    print(f"Tokens not in corpus: {len(all_tokens - tokens_in_corpus)}")
    
    # Show top tokens
    print("\nTop 20 most frequent tokens with new IDs:")
    for i, (token, freq) in enumerate(sorted_tokens[:20]):
        print(f"  ID {new_token2id[token]:6d}: '{token}' (freq: {freq:,})")
    
    return new_token2id

def fix_tokenizer(tokenizer_path: str, encoded_files: List[str], output_path: str):
    """Fix tokenizer by reordering IDs based on frequency"""
    
    # Load original tokenizer
    tokenizer = load_tokenizer(tokenizer_path)
    
    # Extract components
    merges = tokenizer.get('merges', [])
    token2id = tokenizer.get('token2id', {})
    meta = tokenizer.get('meta', {})
    version = tokenizer.get('version', 1)
    
    print(f"\nOriginal tokenizer:")
    print(f"  Version: {version}")
    print(f"  Vocab size: {len(token2id)}")
    print(f"  Number of merges: {len(merges)}")
    
    # Count token frequencies from encoded files
    token_freq = count_frequencies_from_multiple_files(encoded_files, token2id)
    
    # Reorder token IDs based on frequency
    new_token2id = reorder_token_ids(token2id, token_freq)
    
    # Create new tokenizer with updated IDs
    new_tokenizer = {
        'version': 2,  # Version 2 indicates frequency-based ID assignment
        'merges': merges,  # Keep the same merges
        'token2id': new_token2id,
        'meta': {
            **meta,  # Keep existing meta
            'id_assignment': 'frequency_based',
            'fixed_from_version': version,
            'reordered_date': os.environ.get('USER', 'unknown'),
        }
    }
    
    # Save fixed tokenizer
    print(f"\nSaving fixed tokenizer to {output_path}")
    with open(output_path, 'w') as f:
        json.dump(new_tokenizer, f, indent=2)
    
    # Show statistics about ID changes
    print("\nID assignment changes:")
    old_avg_id = sum(token2id.values()) / len(token2id)
    new_avg_id = sum(new_token2id.values()) / len(new_token2id)
    print(f"  Average ID (old): {old_avg_id:.1f}")
    print(f"  Average ID (new): {new_avg_id:.1f}")
    
    # Show some examples of ID changes for common tokens
    print("\nExample ID changes for common tokens:")
    common_tokens = ['mov', 'push', 'pop', 'call', 'add', 'sub', 'eax', 'ebx', 'rax', 'rbx']
    for token in common_tokens:
        if token in token2id and token in new_token2id:
            old_id = token2id[token]
            new_id = new_token2id[token]
            freq = token_freq.get(token, 0)
            print(f"  '{token}': {old_id} -> {new_id} (freq: {freq:,})")
    
    print("\nDone! The fixed tokenizer is compatible with prepare_corpus.py")
    
    # Return mapping for optional use
    return tokenizer, new_tokenizer

def main():
    parser = argparse.ArgumentParser(
        description='Fix tokenizer IDs by reordering based on corpus frequency'
    )
    parser.add_argument('--tokenizer', required=True,
                        help='Path to original tokenizer.json')
    parser.add_argument('--encoded', nargs='+', required=True,
                        help='Path(s) to encoded sequence files (JSONL or JSON)')
    parser.add_argument('--output', required=True,
                        help='Path for fixed tokenizer.json')
    parser.add_argument('--verify', action='store_true',
                        help='Verify the fix by checking a few sequences')
    
    args = parser.parse_args()
    
    # Fix the tokenizer
    old_tok, new_tok = fix_tokenizer(args.tokenizer, args.encoded, args.output)
    
    # Optional verification
    if args.verify:
        print("\n" + "="*60)
        print("VERIFICATION")
        print("="*60)
        
        # Create ID mappings
        old_token2id = old_tok['token2id']
        new_token2id = new_tok['token2id']
        
        # Create mapping from old ID to new ID
        old_to_new_id = {}
        for token in old_token2id:
            if token in new_token2id:
                old_to_new_id[old_token2id[token]] = new_token2id[token]
        
        print(f"\nCreated ID mapping for {len(old_to_new_id)} tokens")
        
        # Test on a few sequences
        test_file = args.encoded[0]
        print(f"\nTesting on first 5 sequences from {test_file}")
        
        with open(test_file, 'r') as f:
            for i, line in enumerate(f):
                if i >= 5:
                    break
                data = json.loads(line)
                old_ids = data['ids']
                new_ids = [old_to_new_id.get(id, 1) for id in old_ids]  # Use UNK (1) if not found
                
                print(f"\nSequence {i+1}:")
                print(f"  Old IDs (first 10): {old_ids[:10]}...")
                print(f"  New IDs (first 10): {new_ids[:10]}...")
                print(f"  Old avg ID: {sum(old_ids)/len(old_ids):.1f}")
                print(f"  New avg ID: {sum(new_ids)/len(new_ids):.1f}")

if __name__ == '__main__':
    main()