#!/usr/bin/env python3
"""Assembly-aware BPE tokenizer (clean version)

Purpose:
  * Learn BPE merge rules on a *training* folder of JSON disassembly files.
  * Optionally ALSO encode (tokenize + apply merges) a separate --test-folder
    so you can *inspect* how sequences görünür (görsel kontrol) – training'e etki ETMEZ.

Deliberately **removed** the earlier confusing modes (no --only-test logic).
Everything is one pass:
  1. Extract + normalize tokens from train folder.
  2. Learn merges (num-merges OR target-vocab).
  3. (Optional) Save merged train sequences (--save-merged) – default: OFF.
  4. Always export a self‑contained tokenizer.json (with merges + token2id).
  5. If --test-folder provided: extract raw test tokens, encode with learned merges,
     dump to test_encoded_sequences.json (for inspection).

CLI:
  python BPE_Tokenizer.py TRAIN_DIR OUT_DIR --num-merges 1200 --test-folder TEST_DIR
  python BPE_Tokenizer.py TRAIN_DIR OUT_DIR --target-vocab 2000

Flags:
  --num-merges N        Explicit merge iteration count (mutually exclusive w/ target-vocab)
  --target-vocab V      Target *final* vocab size (initial_vocab + merges = V)
  --min-pair-freq F     Early stop if top pair freq < F (default 1 = no early stop)
  --test-folder PATH    Optional folder; only encoded for inspection (NOT used in training)
  --save-initial-vocab  Also dump initial vocab frequencies
  --save-merged         Also dump merged train sequences (default: skip)

Output files in OUT_DIR:
  tokenizer.json                (ALWAYS) merges + token2id + meta
  bpe_merge_rules.json          (ALWAYS) list of merges (debug/reference)
  initial_vocab.json            (IF --save-initial-vocab)
  bpe_merged_sequences.json     (IF --save-merged)
  test_encoded_sequences.json   (IF --test-folder)

Notes:
  * token2id: initial vocab tokens ordered by descending frequency (stable) then merged tokens appended in merge order.
  * <PAD> (id=0) and <UNK> (id=1) injected if not already present.
"""
import json
import re
import os
import argparse
from collections import Counter
from tqdm import tqdm
from typing import List, Tuple, Dict

# ---------------- Tokenizer Core ---------------- #
class AssemblyBPETokenizer:
    def __init__(self, num_merges: int = 10, min_pair_freq: int = 1):
        self.num_merges = num_merges
        self.min_pair_freq = min_pair_freq
        self.merge_rules: List[Tuple[str, str]] = []  # ordered

    # ---- Normalization ---- #
    def normalize_operand(self, operand: str) -> str:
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
        parts = code.strip().split()
        if not parts:
            return []
        opcode = parts[0]
        operands = " ".join(parts[1:]).split(",")
        operands = [self.normalize_operand(op.strip()) for op in operands if op.strip()]
        return [opcode] + operands

    # ---- Extraction ---- #
    def extract_tokens_from_json(self, json_data: dict) -> List[str]:
        seq: List[str] = []
        asm_section = json_data.get("asm", {})
        for _faddr, block in asm_section.items():
            for _iaddr, instr in block.items():
                code = instr.get("code", "")
                if code:
                    seq.extend(self.tokenize_instruction(code))
        return seq

    def extract_tokens_from_folder(self, folder_path: str) -> List[List[str]]:
        all_seqs: List[List[str]] = []
        json_files = [os.path.join(root, f)
                      for root, _, files in os.walk(folder_path)
                      for f in files if f.endswith('.json')]
        for fp in tqdm(json_files, desc=f"Scan {folder_path}"):
            try:
                with open(fp, 'r') as fh:
                    data = json.load(fh)
                seq = self.extract_tokens_from_json(data)
                if seq:
                    all_seqs.append(seq)
            except Exception as e:
                print(f"[WARN] {fp}: {e}")
        return all_seqs

    # ---- BPE Helpers ---- #
    @staticmethod
    def _count_pairs(dataset: List[List[str]]) -> Counter:
        pairs = Counter()
        for seq in dataset:
            for i in range(len(seq) - 1):
                pairs[(seq[i], seq[i+1])] += 1
        return pairs

    def bpe_merge(self, dataset: List[List[str]]) -> List[List[str]]:
        for it in tqdm(range(self.num_merges), desc="BPE"):
            pairs = self._count_pairs(dataset)
            if not pairs:
                print("No pairs left – stop.")
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < self.min_pair_freq:
                print(f"Early stop @{it}: top freq {freq} < min_pair_freq {self.min_pair_freq}")
                break
            new_tok = f"{a}_{b}"
            self.merge_rules.append((a, b))
            # Apply
            new_ds: List[List[str]] = []
            for seq in dataset:
                i = 0
                out: List[str] = []
                while i < len(seq):
                    if i < len(seq)-1 and seq[i] == a and seq[i+1] == b:
                        out.append(new_tok)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_ds.append(out)
            dataset = new_ds
        return dataset

    def encode(self, sequence: List[str]) -> List[str]:
        seq = sequence[:]
        for a, b in self.merge_rules:
            merged = f"{a}_{b}"
            i = 0
            while i < len(seq)-1:
                if seq[i] == a and seq[i+1] == b:
                    seq[i] = merged
                    del seq[i+1]
                else:
                    i += 1
        return seq

    # ---- Stats ---- #
    @staticmethod
    def flatten(dataset: List[List[str]]) -> List[str]:
        return [t for seq in dataset for t in seq]

    def initial_vocab_counter(self, dataset: List[List[str]]) -> Counter:
        return Counter(self.flatten(dataset))

    # ---- Export ---- #
    def build_token2id(self, initial_vocab: Counter) -> Dict[str, int]:
        # Frequency descending stable ordering for initial tokens
        base_tokens = [tok for tok, _ in initial_vocab.most_common()]
        # Inject specials at front
        if '<PAD>' not in base_tokens:
            base_tokens.insert(0, '<PAD>')
        if '<UNK>' not in base_tokens:
            base_tokens.insert(1, '<UNK>')  # after PAD
        # Append merged tokens in creation order (skip if already present)
        for a, b in self.merge_rules:
            m = f"{a}_{b}"
            if m not in base_tokens:
                base_tokens.append(m)
        token2id = {tok: i for i, tok in enumerate(base_tokens)}
        return token2id

    def export(self, output_dir: str, initial_vocab: Counter, save_initial: bool, save_merged: bool,
               merged_dataset: List[List[str]] = None, test_encoded: List[List[str]] = None):
        os.makedirs(output_dir, exist_ok=True)
        # Merge rules (debug)
        with open(os.path.join(output_dir, 'bpe_merge_rules.json'), 'w') as f:
            json.dump([f"{a} {b}" for a, b in self.merge_rules], f, indent=2)
        # Initial vocab (optional)
        if save_initial:
            with open(os.path.join(output_dir, 'initial_vocab.json'), 'w') as f:
                json.dump(initial_vocab.most_common(), f, indent=2)
        # Merged train sequences (optional)
        if save_merged and merged_dataset is not None:
            with open(os.path.join(output_dir, 'bpe_merged_sequences.json'), 'w') as f:
                json.dump(merged_dataset, f, indent=2)
        # Test encoded (optional)
        if test_encoded is not None:
            with open(os.path.join(output_dir, 'test_encoded_sequences.json'), 'w') as f:
                json.dump(test_encoded, f, indent=2)
        # Tokenizer (ALWAYS)
        token2id = self.build_token2id(initial_vocab)
        with open(os.path.join(output_dir, 'tokenizer.json'), 'w') as f:
            json.dump({
                'version': 1,
                'merges': [f"{a} {b}" for a, b in self.merge_rules],
                'token2id': token2id,
                'meta': {
                    'num_merges': len(self.merge_rules),
                    'initial_vocab_size': len(initial_vocab),
                    'final_vocab_size': len(token2id)
                }
            }, f, indent=2)

# ---------------- CLI ---------------- #

def parse_args():
    ap = argparse.ArgumentParser(description='Assembly BPE Tokenizer (clean)')
    ap.add_argument('train_folder', help='Training JSON root folder')
    ap.add_argument('output_folder', help='Output folder')
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument('--num-merges', type=int, dest='num_merges', help='Number of merge iterations')
    grp.add_argument('--target-vocab', type=int, dest='target_vocab', help='Target final vocab size (initial + merges)')
    ap.add_argument('--min-pair-freq', type=int, default=1, help='Early stop if top pair freq < this')
    ap.add_argument('--test-folder', type=str, default=None, help='Optional test folder (encode only)')
    ap.add_argument('--save-initial-vocab', action='store_true')
    ap.add_argument('--save-merged', action='store_true')
    return ap.parse_args()


def main():
    args = parse_args()
    tok = AssemblyBPETokenizer(num_merges=0, min_pair_freq=args.min_pair_freq)
    # TRAIN extraction
    train_dataset = tok.extract_tokens_from_folder(args.train_folder)
    if not train_dataset:
        print('No training data – abort.')
        return
    initial_vocab = tok.initial_vocab_counter(train_dataset)
    initial_size = len(initial_vocab)
    # Decide merges
    if args.num_merges is not None:
        num_merges = args.num_merges
    elif args.target_vocab is not None:
        if args.target_vocab <= initial_size:
            print(f"Target vocab {args.target_vocab} <= initial ({initial_size}) -> 0 merges")
            num_merges = 0
        else:
            num_merges = args.target_vocab - initial_size
    else:
        num_merges = 10
    tok.num_merges = num_merges
    print(f"Initial vocab: {initial_size} | Planned merges: {num_merges}")
    merged_train = tok.bpe_merge(train_dataset) if num_merges > 0 else train_dataset
    # Stats
    avg_before = sum(len(s) for s in train_dataset) / len(train_dataset)
    avg_after = sum(len(s) for s in merged_train) / len(merged_train)
    print(f"Avg seq len before={avg_before:.2f} after={avg_after:.2f} delta={(avg_after-avg_before):.2f}")
    # Optional test encoding
    test_encoded = None
    if args.test_folder:
        print(f"Encoding test folder: {args.test_folder}")
        test_raw = tok.extract_tokens_from_folder(args.test_folder)
        test_encoded = [tok.encode(seq) for seq in test_raw]
        print(f"Test sequences encoded: {len(test_encoded)}")
    # Export
    tok.export(args.output_folder, initial_vocab, args.save_initial_vocab, args.save_merged, merged_dataset=merged_train, test_encoded=test_encoded)
    print(f"Done. Outputs -> {args.output_folder}")

if __name__ == '__main__':
    main()
