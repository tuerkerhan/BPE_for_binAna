#!/usr/bin/env python3
"""Convert existing pairwise dataset to use token IDs

This script converts pairwise datasets that use token strings
to the new format using token IDs.

Usage:
    python convert_pairwise_dataset.py \
        --input old_pairwise.jsonl \
        --tokenizer tokenizer.json \
        --output new_pairwise.jsonl
"""

import json
import argparse
from typing import List, Dict
from tqdm import tqdm

class PairwiseConverter:
    def __init__(self, tokenizer_path: str):
        """Initialize with tokenizer"""
        self.load_tokenizer(tokenizer_path)
    
    def load_tokenizer(self, path: str):
        """Load tokenizer from JSON file"""
        print(f"Loading tokenizer from {path}")
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Extract token2id mapping
        self.token2id = data.get('token2id', {})
        self.unk_id = self.token2id.get('<UNK>', 1)
        
        # Also get merges for reference
        self.merges = []
        for m in data.get('merges', []):
            parts = m.strip().split(' ', 1)
            if len(parts) == 2:
                self.merges.append((parts[0], parts[1]))
        
        meta = data.get('meta', {})
        print(f"Loaded tokenizer:")
        print(f"  Vocab size: {len(self.token2id)}")
        print(f"  ID assignment: {meta.get('id_assignment', 'sequential')}")
    
    def tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Convert token strings to IDs"""
        ids = []
        unknown_tokens = set()
        
        for token in tokens:
            if token in self.token2id:
                ids.append(self.token2id[token])
            else:
                ids.append(self.unk_id)
                unknown_tokens.add(token)
        
        if unknown_tokens and len(unknown_tokens) <= 10:
            print(f"  Warning: Unknown tokens: {unknown_tokens}")
        elif unknown_tokens:
            print(f"  Warning: {len(unknown_tokens)} unknown tokens")
            
        return ids
    
    def convert_dataset(self, input_file: str, output_file: str, 
                       keep_tokens: bool = False):
        """Convert pairwise dataset to use IDs"""
        print(f"Converting {input_file} -> {output_file}")
        
        # Statistics
        total_pairs = 0
        total_tokens = 0
        unknown_count = 0
        length_stats = []
        
        with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
            for line in tqdm(fin, desc="Converting pairs"):
                data = json.loads(line.strip())
                
                # Get token sequences
                func1_tokens = data.get('func1_tokens', [])
                func2_tokens = data.get('func2_tokens', [])
                
                # Convert to IDs
                func1_ids = self.tokens_to_ids(func1_tokens)
                func2_ids = self.tokens_to_ids(func2_tokens)
                
                # Update statistics
                total_pairs += 1
                total_tokens += len(func1_ids) + len(func2_ids)
                unknown_count += func1_ids.count(self.unk_id) + func2_ids.count(self.unk_id)
                length_stats.extend([len(func1_ids), len(func2_ids)])
                
                # Create new data entry
                new_data = {
                    'datapoint_id': data.get('datapoint_id'),
                    'func1_ids': func1_ids,
                    'func2_ids': func2_ids,
                    'func1_len': len(func1_ids),
                    'func2_len': len(func2_ids),
                    'similarity': data.get('similarity')
                }
                
                # Optionally keep original tokens
                if keep_tokens:
                    new_data['func1_tokens'] = func1_tokens
                    new_data['func2_tokens'] = func2_tokens
                
                # Keep any additional fields
                for key in data:
                    if key not in ['func1_tokens', 'func2_tokens', 'datapoint_id', 'similarity']:
                        new_data[key] = data[key]
                
                fout.write(json.dumps(new_data) + '\n')
        
        # Print statistics
        print(f"\nConversion complete!")
        print(f"  Total pairs: {total_pairs:,}")
        print(f"  Total tokens: {total_tokens:,}")
        if total_tokens > 0:
            print(f"  Unknown tokens: {unknown_count:,} ({unknown_count/total_tokens*100:.2f}%)")
        if length_stats:
            avg_len = sum(length_stats) / len(length_stats)
            max_len = max(length_stats)
            print(f"  Average sequence length: {avg_len:.1f}")
            print(f"  Maximum sequence length: {max_len}")
        
        # Save metadata
        meta_file = output_file.replace('.jsonl', '_meta.json')
        metadata = {
            'total_pairs': total_pairs,
            'total_tokens': total_tokens,
            'unknown_tokens': unknown_count,
            'unknown_rate': unknown_count / total_tokens if total_tokens > 0 else 0,
            'avg_sequence_length': avg_len if length_stats else 0,
            'max_sequence_length': max_len if length_stats else 0,
            'tokenizer_vocab_size': len(self.token2id)
        }
        
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  Metadata saved to {meta_file}")

def validate_dataset(dataset_file: str, tokenizer_path: str, num_samples: int = 5):
    """Validate converted dataset by checking a few samples"""
    print(f"\nValidating {dataset_file}")
    
    # Load tokenizer for reverse lookup
    with open(tokenizer_path, 'r') as f:
        tokenizer = json.load(f)
    id2token = {v: k for k, v in tokenizer['token2id'].items()}
    
    # Check samples
    with open(dataset_file, 'r') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
                
            data = json.loads(line)
            print(f"\nSample {i+1}:")
            print(f"  ID: {data['datapoint_id']}")
            print(f"  Similarity: {data['similarity']}")
            print(f"  Func1 length: {data['func1_len']}")
            print(f"  Func2 length: {data['func2_len']}")
            
            # Show first few tokens
            if 'func1_ids' in data:
                first_ids = data['func1_ids'][:10]
                first_tokens = [id2token.get(id, '<UNK>') for id in first_ids]
                print(f"  Func1 first tokens: {' '.join(first_tokens)}...")
            
            if 'func1_tokens' in data:
                print(f"  Func1 original tokens: {' '.join(data['func1_tokens'][:10])}...")

def main():
    parser = argparse.ArgumentParser(
        description='Convert pairwise dataset to use token IDs'
    )
    parser.add_argument('--input', required=True,
                        help='Input pairwise dataset (JSONL)')
    parser.add_argument('--tokenizer', required=True,
                        help='Path to tokenizer.json')
    parser.add_argument('--output', required=True,
                        help='Output file (JSONL)')
    parser.add_argument('--keep-tokens', action='store_true',
                        help='Keep original token strings in output')
    parser.add_argument('--validate', action='store_true',
                        help='Validate output after conversion')
    parser.add_argument('--batch', nargs='+',
                        help='Convert multiple files: input1 output1 input2 output2 ...')
    
    args = parser.parse_args()
    
    # Create converter
    converter = PairwiseConverter(args.tokenizer)
    
    if args.batch:
        # Batch conversion
        if len(args.batch) % 2 != 0:
            raise ValueError("--batch requires pairs of input output files")
        
        for i in range(0, len(args.batch), 2):
            input_file = args.batch[i]
            output_file = args.batch[i + 1]
            print(f"\nProcessing batch {i//2 + 1}:")
            converter.convert_dataset(input_file, output_file, args.keep_tokens)
            
            if args.validate:
                validate_dataset(output_file, args.tokenizer)
    else:
        # Single file conversion
        converter.convert_dataset(args.input, args.output, args.keep_tokens)
        
        if args.validate:
            validate_dataset(args.output, args.tokenizer)

if __name__ == '__main__':
    main()