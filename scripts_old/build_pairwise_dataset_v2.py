#!/usr/bin/env python3
"""Build pairwise dataset using the new tokenizer format

This script creates a pairwise dataset for binary similarity tasks,
using the modern tokenizer.json format with token2id mapping.

Usage:
    python build_pairwise_dataset_v2.py \
        --tokenizer tokenizer.json \
        --pairs binary_similarity-train.jsonl \
        --asm-root /path/to/asm/files \
        --output pairwise_dataset.jsonl \
        --max-pairs 1000
"""

import json
import os
import re
import argparse
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
import multiprocessing as mp
from functools import partial

class PairwiseDatasetBuilder:
    def __init__(self, tokenizer_path: str):
        """Initialize with a tokenizer.json file"""
        self.load_tokenizer(tokenizer_path)
        
    def load_tokenizer(self, path: str):
        """Load tokenizer from JSON file"""
        print(f"Loading tokenizer from {path}")
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Extract components
        self.merges = []
        for m in data.get('merges', []):
            parts = m.strip().split(' ', 1)
            if len(parts) == 2:
                self.merges.append((parts[0], parts[1]))
        
        self.token2id = data.get('token2id', {})
        self.unk_id = self.token2id.get('<UNK>', 1)
        self.pad_id = self.token2id.get('<PAD>', 0)
        
        meta = data.get('meta', {})
        version = data.get('version', 1)
        
        print(f"Loaded tokenizer v{version}")
        print(f"  Vocab size: {len(self.token2id)}")
        print(f"  Number of merges: {len(self.merges)}")
        print(f"  ID assignment: {meta.get('id_assignment', 'sequential')}")
        
        # Show warning if using old tokenizer
        if version < 2 or meta.get('id_assignment') != 'frequency_based':
            print("\n" + "="*60)
            print("WARNING: Using old tokenizer with sequential ID assignment!")
            print("Consider using the frequency-based tokenizer for better efficiency.")
            print("="*60 + "\n")
    
    def sanitize_filename(self, name: str) -> str:
        """Sanitize filename for filesystem compatibility"""
        name = name.replace("::", "--")
        name = name.replace("<", "_")
        name = name.replace(">", "_")
        name = name.replace("*", "_")
        name = name.replace(" ", "")
        return name
    
    def normalize_operand(self, operand: str) -> str:
        """Normalize operands (same as BPE_Tokenizer.py)"""
        if operand in {"ADDR", "MEM", "CONST"}:
            return operand
        if operand.startswith("_Z"):
            return "SYMBOL"
        if re.search(r"[<>]|::|std|char_traits|allocator", operand):
            return "SYMBOL"
        if re.search(r"(qword|dword|xmmword|byte|word) ptr", operand):
            return "MEM"
        if re.match(r"0x[0-9a-fA-F]+", operand):
            return "ADDR"
        if len(operand) > 30:
            return "SYMBOL"
        if re.match(r"[a-zA-Z_][a-zA-Z0-9_]*", operand) and "_" in operand:
            return "SYMBOL"
        return operand
    
    def tokenize_instruction(self, code: str) -> List[str]:
        """Tokenize and normalize a single instruction"""
        parts = code.strip().split()
        if not parts:
            return []
        opcode = parts[0]
        operands = " ".join(parts[1:]).split(",")
        operands = [self.normalize_operand(op.strip()) for op in operands if op.strip()]
        return [opcode] + operands
    
    def apply_merges(self, tokens: List[str]) -> List[str]:
        """Apply BPE merges to token sequence"""
        seq = tokens[:]
        for a, b in self.merges:
            merged = f"{a}_{b}"
            i = 0
            while i < len(seq) - 1:
                if seq[i] == a and seq[i+1] == b:
                    seq[i] = merged
                    del seq[i+1]
                else:
                    i += 1
        return seq
    
    def encode_sequence(self, tokens: List[str]) -> List[int]:
        """Encode token sequence to IDs"""
        # First apply merges
        merged = self.apply_merges(tokens)
        
        # Then convert to IDs
        ids = []
        for token in merged:
            if token in self.token2id:
                ids.append(self.token2id[token])
            else:
                ids.append(self.unk_id)
                
        return ids
    
    def extract_sequence_from_json(self, json_data: dict) -> List[str]:
        """Extract token sequence from function JSON"""
        sequence = []
        asm_section = json_data.get("asm", {})
        
        # Process in sorted order for consistency
        for func_addr in sorted(asm_section.keys()):
            block = asm_section[func_addr]
            for instr_addr in sorted(block.keys()):
                instr = block[instr_addr]
                code = instr.get("code", "")
                if code:
                    tokens = self.tokenize_instruction(code)
                    sequence.extend(tokens)
                    
        return sequence
    
    def process_single_pair(self, pair_data: dict, asm_root: str) -> Optional[dict]:
        """Process a single function pair"""
        try:
            id_ = pair_data["datapoint_id"]
            path1, path2 = pair_data["paths"]
            label = 1 if pair_data["similarity"] == "+1" else 0
            
            # Construct file paths
            file1 = os.path.join(asm_root, self.sanitize_filename(path1.lstrip("/")))
            file2 = os.path.join(asm_root, self.sanitize_filename(path2.lstrip("/")))
            
            # Load JSON files
            with open(file1, 'r') as f:
                func1_json = json.load(f)
            with open(file2, 'r') as f:
                func2_json = json.load(f)
            
            # Extract and encode sequences
            seq1_tokens = self.extract_sequence_from_json(func1_json)
            seq2_tokens = self.extract_sequence_from_json(func2_json)
            
            seq1_ids = self.encode_sequence(seq1_tokens)
            seq2_ids = self.encode_sequence(seq2_tokens)
            
            return {
                "datapoint_id": id_,
                "func1_ids": seq1_ids,
                "func2_ids": seq2_ids,
                "func1_len": len(seq1_ids),
                "func2_len": len(seq2_ids),
                "similarity": label,
                "paths": [path1, path2]  # Keep original paths for reference
            }
            
        except Exception as e:
            print(f"Error processing {pair_data.get('datapoint_id', 'unknown')}: {e}")
            return None
    
    def build_dataset(self, pair_file: str, asm_root: str, output_file: str, 
                     max_pairs: Optional[int] = None, workers: int = 1,
                     save_tokens: bool = False):
        """Build the pairwise dataset"""
        print(f"Loading pairs from {pair_file}")
        
        # Load all pairs
        pairs = []
        with open(pair_file, 'r') as f:
            for line in f:
                pairs.append(json.loads(line.strip()))
                if max_pairs and len(pairs) >= max_pairs:
                    break
        
        print(f"Processing {len(pairs)} pairs...")
        
        # Process pairs
        if workers > 1:
            # Parallel processing
            process_func = partial(self.process_single_pair, asm_root=asm_root)
            with mp.Pool(processes=workers) as pool:
                results = list(tqdm(
                    pool.imap(process_func, pairs, chunksize=10),
                    total=len(pairs),
                    desc="Processing pairs"
                ))
        else:
            # Sequential processing
            results = []
            for pair in tqdm(pairs, desc="Processing pairs"):
                result = self.process_single_pair(pair, asm_root)
                results.append(result)
        
        # Filter out failed pairs
        dataset = [r for r in results if r is not None]
        
        print(f"Successfully processed {len(dataset)} pairs")
        
        # Calculate statistics
        all_lens1 = [d['func1_len'] for d in dataset]
        all_lens2 = [d['func2_len'] for d in dataset]
        positive_pairs = sum(d['similarity'] for d in dataset)
        
        print("\nDataset statistics:")
        print(f"  Total pairs: {len(dataset)}")
        print(f"  Positive pairs: {positive_pairs} ({positive_pairs/len(dataset)*100:.1f}%)")
        print(f"  Negative pairs: {len(dataset) - positive_pairs} ({(len(dataset)-positive_pairs)/len(dataset)*100:.1f}%)")
        print(f"  Avg length func1: {sum(all_lens1)/len(all_lens1):.1f}")
        print(f"  Avg length func2: {sum(all_lens2)/len(all_lens2):.1f}")
        print(f"  Max length: {max(max(all_lens1), max(all_lens2))}")
        
        # Save dataset
        print(f"\nSaving dataset to {output_file}")
        with open(output_file, 'w') as f:
            for item in dataset:
                # Optionally save token strings for debugging
                if save_tokens and hasattr(self, '_last_tokens'):
                    item['func1_tokens'] = self._last_tokens.get(item['datapoint_id'] + '_1', [])
                    item['func2_tokens'] = self._last_tokens.get(item['datapoint_id'] + '_2', [])
                f.write(json.dumps(item) + '\n')
        
        print(f"Dataset saved successfully!")
        
        # Save metadata
        meta_file = output_file.replace('.jsonl', '_meta.json')
        metadata = {
            'num_pairs': len(dataset),
            'positive_pairs': positive_pairs,
            'negative_pairs': len(dataset) - positive_pairs,
            'avg_len_func1': sum(all_lens1) / len(all_lens1),
            'avg_len_func2': sum(all_lens2) / len(all_lens2),
            'max_len': max(max(all_lens1), max(all_lens2)),
            'tokenizer_vocab_size': len(self.token2id),
            'tokenizer_num_merges': len(self.merges)
        }
        
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to {meta_file}")

def main():
    parser = argparse.ArgumentParser(
        description='Build pairwise dataset with modern tokenizer'
    )
    parser.add_argument('--tokenizer', required=True,
                        help='Path to tokenizer.json')
    parser.add_argument('--pairs', required=True,
                        help='Path to binary_similarity pairs file (JSONL)')
    parser.add_argument('--asm-root', required=True,
                        help='Root directory containing ASM JSON files')
    parser.add_argument('--output', required=True,
                        help='Output file path (JSONL)')
    parser.add_argument('--max-pairs', type=int, default=None,
                        help='Maximum number of pairs to process (for testing)')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers')
    parser.add_argument('--save-tokens', action='store_true',
                        help='Also save token strings (for debugging)')
    
    args = parser.parse_args()
    
    # Build dataset
    builder = PairwiseDatasetBuilder(args.tokenizer)
    builder.build_dataset(
        pair_file=args.pairs,
        asm_root=args.asm_root,
        output_file=args.output,
        max_pairs=args.max_pairs,
        workers=args.workers,
        save_tokens=args.save_tokens
    )

if __name__ == "__main__":
    main()