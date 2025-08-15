#!/usr/bin/env python3
"""prepare_corpus.py (with detailed logging)

Pre-tokenize + encode assembly function corpus using an existing tokenizer.json
produced by the BPE tokenizer script.
Includes extensive debug/info logging and function-level grouping.
"""

import os, sys, json, re, argparse, random, struct, multiprocessing as mp
# Optional LMDB import
try:
    import lmdb  # type: ignore
    _HAVE_LMDB = True
except ImportError:
    lmdb = None  # type: ignore
    _HAVE_LMDB = False

from typing import List, Tuple, Dict, Iterable
from collections import Counter
from time import time

#############################################
# Tokenizer loading & encoding
#############################################

def load_tokenizer(path: str):
    print(f"[INFO] Loading tokenizer from {path}")
    with open(path, 'r') as f:
        data = json.load(f)
    
    # Handle the format from BPE_Tokenizer.py
    if 'version' in data and 'merges' in data and 'token2id' in data:
        # This is the format from BPE_Tokenizer.py
        merges: List[Tuple[str,str]] = []
        for m in data['merges']:
            # Merges are stored as "token1 token2" (space-separated)
            parts = m.strip().split(' ', 1)  # Split on first space only
            if len(parts) == 2:
                a, b = parts[0], parts[1]
                merges.append((a, b))
        
        token2id = data['token2id']
        tokens = list(token2id.keys())  # Extract tokens from token2id
        meta = data.get('meta', {})
        
        version = data.get('version', 1)
        id_assignment = meta.get('id_assignment', 'legacy')
        
        print(f"[INFO] Loaded tokenizer v{version}: {len(tokens)} tokens, {len(merges)} merges")
        print(f"[INFO] ID assignment method: {id_assignment}")
        
        # Add version to meta for downstream use
        meta['version'] = version
        
        return tokens, token2id, merges, meta
    
    # Legacy formats handling (keeping for backward compatibility)
    print(f"[WARN] Unknown tokenizer format, attempting legacy parsing...")
    merges: List[Tuple[str,str]] = []
    tokens = None
    token2id = data.get('token2id', None)
    
    # Try to extract merges from various formats
    if 'merges' in data:
        for m in data['merges']:
            if isinstance(m, str):
                if ' ' in m:  # Space-separated format
                    parts = m.strip().split(' ', 1)
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))
                elif '_' in m:  # Underscore format (legacy)
                    parts = m.split('_', 1)
                    merges.append((parts[0], parts[1]))
    
    if merges:
        print(f"[LEGACY] Loaded {len(merges)} merges")
    else:
        print(f"[WARN] No merge rules found; encoding will be identity")
    
    return tokens, token2id, merges, data.get('meta', {})

#############################################
# Normalization
#############################################

_norm_sym_rx = re.compile(r"[<>]|::|std|char_traits|allocator")
_mem_rx = re.compile(r"(qword|dword|xmmword|byte|word) ptr")
_hex_rx = re.compile(r"0x[0-9a-fA-F]+")
_symbol_like = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")

def normalize_operand(op: str) -> str:
    if op in {"ADDR","MEM","CONST"}: return op
    if op.startswith("_Z"): return "SYMBOL"
    if _norm_sym_rx.search(op): return "SYMBOL"
    if _mem_rx.search(op): return "MEM"
    if _hex_rx.match(op): return "ADDR"
    if len(op) > 30: return "SYMBOL"
    if _symbol_like.match(op) and '_' in op: return "SYMBOL"
    return op

def tokenize_instruction(code: str) -> List[str]:
    parts = code.strip().split()
    if not parts: return []
    opcode = parts[0]
    operands = [] if len(parts)<2 else " ".join(parts[1:]).split(",")
    ops = [normalize_operand(o.strip()) for o in operands if o.strip()]
    return [opcode] + ops

#############################################
# File scanning & JSON parsing
#############################################

def iter_json_files(root: str) -> Iterable[str]:
    if os.path.isfile(root):
        yield root; return
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith('.json'):
                yield os.path.join(r,f)

def extract_functions_from_file(path: str) -> List[Tuple[str, List[str]]]:
    """Extract tokens grouping entire file as a single function (per-file grouping)."""
    try:
        with open(path,'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load JSON {path}: {e}")
        return []
    asm = data.get('asm', {})
    seq: List[str] = []
    # Flatten all instructions in file into one sequence
    for insts in asm.values():
        for rec in insts.values():
            code = rec.get('code', '')
            toks = tokenize_instruction(code)
            seq.extend(toks)
    if not seq:
        return []
    fid = os.path.basename(path)
    return [(fid, seq)]

#############################################
# BPE encode
#############################################

def apply_merges(tokens: List[str], merges: List[Tuple[str,str]]) -> List[str]:
    """Apply BPE merges to a sequence of tokens."""
    if not merges:
        return tokens[:]
    
    seq = tokens[:]
    for a, b in merges:
        new_tok = f"{a}_{b}"
        i = 0
        while i < len(seq) - 1:
            if seq[i] == a and seq[i+1] == b:
                seq[i] = new_tok
                del seq[i+1]
            else:
                i += 1
    return seq

def encode_sequence(raw_tokens: List[str], merges, token2id, strict: bool, unk_id: int) -> List[int]:
    """Encode a sequence of raw tokens to token IDs."""
    # First apply BPE merges
    merged = apply_merges(raw_tokens, merges)
    
    # Then convert to IDs
    ids = []
    for t in merged:
        if t in token2id:
            ids.append(token2id[t])
        else:
            if strict:
                raise KeyError(f"Unknown token '{t}' in strict mode")
            ids.append(unk_id)
            print(f"[WARN] Unknown token '{t}', using UNK")
    return ids

#############################################
# Output Writers
#############################################
def write_jsonl(path: str, records):
    with open(path,'w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")

def write_npz(path: str, sequences, func_ids):
    import numpy as np
    lengths = [len(s) for s in sequences]
    offsets = [0]
    for L in lengths: offsets.append(offsets[-1]+L)
    flat = [x for s in sequences for x in s]
    np.savez_compressed(path,
        ids = np.array(flat, dtype=np.int32),
        offsets = np.array(offsets, dtype=np.int64),
        lengths = np.array(lengths, dtype=np.int32),
        func_ids = np.array(func_ids, dtype=object))

def write_lmdb(path: str, sequences, func_ids):
    if not _HAVE_LMDB:
        raise RuntimeError("LMDB requested but not installed.")
    env = lmdb.open(path, map_size=1<<40)
    with env.begin(write=True) as txn:
        txn.put(b'__meta__', json.dumps({'count':len(sequences)}).encode())
        for fid, seq in zip(func_ids, sequences):
            buf = struct.pack('<I', len(seq)) + struct.pack(f'<{len(seq)}I', *seq)
            txn.put(fid.encode(), buf)
    env.sync(); env.close()

#############################################
# CLI Parser
#############################################
def build_parser():
    ap = argparse.ArgumentParser(description='Pre-tokenize + encode corpus')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--input-folder','--input-dir','--input', dest='input_folder', required=True)
    ap.add_argument('--test-folder','--test-dir', dest='test_folder')
    ap.add_argument('--output-dir','--output','--out', dest='output_dir', required=True)
    ap.add_argument('--format', help='Comma list: jsonl,npz,lmdb')
    ap.add_argument('--emit-jsonl', action='store_true')
    ap.add_argument('--emit-npz', action='store_true')
    ap.add_argument('--emit-lmdb', action='store_true')
    ap.add_argument('--keep-token-strings', action='store_true')
    ap.add_argument('--save-raw', action='store_true')
    ap.add_argument('--max-files', type=int)
    ap.add_argument('--max-functions', type=int)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--progress-interval', type=int, default=5000)
    ap.add_argument('--min-len', type=int)
    ap.add_argument('--max-len', type=int)
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--seed', type=int)
    return ap

#############################################
# Parallel extraction
#############################################
def parallel_extract(files: List[str], workers: int):
    if workers<=1:
        out=[]
        for fp in files: out.extend(extract_functions_from_file(fp))
        return out
    with mp.Pool(processes=workers) as pool:
        chunks = pool.map(extract_functions_from_file, files, chunksize=8)
    combined=[]
    for lst in chunks: combined.extend(lst)
    return combined

#############################################
# Main processing
#############################################
def process_corpus(label: str, folder: str, merges, token2id, args,
                   emit_jsonl, emit_npz, emit_lmdb, output_dir):
    print(f"\n[INFO] === Processing {label} corpus ===")
    print(f"[INFO] {label}: scanning {folder}")
    
    files = list(iter_json_files(folder))
    print(f"[DEBUG] {label}: found {len(files)} json files")
    
    if args.max_files:
        files = files[:args.max_files]
        print(f"[DEBUG] {label}: limited to {len(files)} files")
    
    if args.seed is not None:
        random.Random(args.seed).shuffle(files)

    t0 = time()
    func_entries = parallel_extract(files, args.workers)
    print(f"[DEBUG] {label}: extracted {len(func_entries)} functions before filter")
    
    if args.max_functions:
        func_entries = func_entries[:args.max_functions]
    
    if not func_entries:
        print(f"[WARN] {label}: No functions extracted!")
        return None, token2id
    
    fids, raw_sequences = zip(*func_entries)
    print(f"[DEBUG] {label}: {len(raw_sequences)} sequences ready for encode")

    # Debug: print sample of raw tokens
    if raw_sequences:
        print(f"[DEBUG] Sample raw tokens from first sequence: {raw_sequences[0][:10]}...")

    # Legacy rebuild if token2id is None
    if token2id is None:
        print(f"[WARN] No token2id found, rebuilding from corpus...")
        freq = Counter(t for seq in raw_sequences for t in seq)
        built = ['<PAD>','<UNK>'] + [t for t,_ in freq.most_common() if t not in ('<PAD>','<UNK>')]
        # Add merged tokens
        for a, b in merges:
            merged_tok = f"{a}_{b}"
            if merged_tok not in built:
                built.append(merged_tok)
        token2id = {t:i for i,t in enumerate(built)}
        print(f"[LEGACY] rebuilt vocab size {len(token2id)}")

    # length filter
    if args.min_len or args.max_len:
        before = len(raw_sequences)
        keep=[]
        for fid, seq in zip(fids, raw_sequences):
            if args.min_len and len(seq)<args.min_len: continue
            if args.max_len and len(seq)>args.max_len: continue
            keep.append((fid,seq))
        if keep:
            fids, raw_sequences = zip(*keep)
        else:
            fids, raw_sequences = [], []
        print(f"[DEBUG] {label}: length filter {before}->{len(raw_sequences)}")

    unk_id = token2id.get('<UNK>', 1)
    print(f"[DEBUG] Using UNK id: {unk_id}")
    print(f"[DEBUG] Number of merges to apply: {len(merges)}")
    
    encoded = []
    for i, (fid, seq) in enumerate(zip(fids, raw_sequences)):
        ids = encode_sequence(seq, merges, token2id, args.strict, unk_id)
        encoded.append(ids)
        if (i+1) % args.progress_interval == 0:
            print(f"[INFO] {label}: encoded {i+1}/{len(raw_sequences)}")
    
    # Debug: print encoding statistics
    if encoded:
        avg_raw = sum(len(s) for s in raw_sequences) / len(raw_sequences)
        avg_enc = sum(len(s) for s in encoded) / len(encoded)
        print(f"[DEBUG] Average sequence length: raw={avg_raw:.1f}, encoded={avg_enc:.1f}")
        print(f"[DEBUG] Compression ratio: {avg_raw/avg_enc:.2f}")

    stats = {
        'label': label,
        'files_scanned': len(files),
        'functions_total': len(fids),
        'avg_raw_len': sum(len(s) for s in raw_sequences)/max(1,len(raw_sequences)),
        'avg_encoded_len': sum(len(s) for s in encoded)/max(1,len(encoded)),
        'num_merges_applied': len(merges),
        'vocab_size': len(token2id) if token2id else 0
    }
    sp = os.path.join(output_dir, f'stats_{label}.json')
    with open(sp,'w') as sf:
        json.dump(stats, sf, indent=2)
    print(f"[INFO] {label} stats -> {sp}")

    if emit_jsonl:
        recs=[]
        for fid, raw, ids in zip(fids, raw_sequences, encoded):
            rec={'func_id':fid,'length':len(ids),'ids':ids}
            if args.keep_token_strings:
                inv={i:t for t,i in token2id.items()}
                rec['tokens']=[inv.get(x, '<UNK>') for x in ids]
            if args.save_raw:
                rec['raw']=raw
            recs.append(rec)
        op=os.path.join(output_dir,f'encoded_{label}.jsonl')
        write_jsonl(op,recs)
        print(f"[INFO] {label} JSONL -> {op}")
    
    if emit_npz:
        op=os.path.join(output_dir,f'encoded_{label}.npz')
        write_npz(op,encoded,list(fids))
        print(f"[INFO] {label} NPZ -> {op}")
    
    if emit_lmdb:
        op=os.path.join(output_dir,f'encoded_{label}.lmdb')
        write_lmdb(op,encoded,list(fids))
        print(f"[INFO] {label} LMDB -> {op}")

    print(f"[INFO] {label} done in {time()-t0:.1f}s\n")
    return None, token2id

#############################################
# Main
#############################################

def main():
    args = build_parser().parse_args()
    
    # Handle format specification
    if args.format:
        for it in args.format.lower().split(','):
            if it == 'jsonl': args.emit_jsonl = True
            elif it == 'npz': args.emit_npz = True
            elif it == 'lmdb': args.emit_lmdb = True
    
    # Default to JSONL if nothing specified
    if not (args.emit_jsonl or args.emit_npz or args.emit_lmdb):
        args.emit_jsonl = True

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load tokenizer
    tokens, token2id, merges, meta = load_tokenizer(args.tokenizer)
    
    # Print tokenizer info
    print(f"[INFO] Tokenizer metadata: {meta}")
    
    # Check tokenizer version and warn if using old version
    version = meta.get('version', 1) if isinstance(meta, dict) else 1
    id_assignment = meta.get('id_assignment', 'sequential') if isinstance(meta, dict) else 'sequential'
    
    if version < 2 or id_assignment != 'frequency_based':
        print("\n" + "="*60)
        print("WARNING: Using old tokenizer with sequential ID assignment!")
        print("Consider fixing it with: python fix_tokenizer_ids.py")
        print("This will significantly reduce token ID values.")
        print("="*60 + "\n")
    
    # Check tokenizer version and warn if using old version
    version = meta.get('version', 1) if isinstance(meta, dict) else 1
    id_assignment = meta.get('id_assignment', 'sequential') if isinstance(meta, dict) else 'sequential'
    
    if version < 2 or id_assignment != 'frequency_based':
        print("\n" + "="*60)
        print("WARNING: Using old tokenizer with sequential ID assignment!")
        print("Consider fixing it with: python fix_tokenizer_ids.py")
        print("This will significantly reduce token ID values.")
        print("="*60 + "\n")
    
    if args.emit_lmdb and not _HAVE_LMDB:
        print("[WARN] LMDB not available; skipping LMDB output")
        args.emit_lmdb = False

    # Process main corpus
    _, token2id = process_corpus('train', args.input_folder, merges, token2id, args,
                                 args.emit_jsonl, args.emit_npz, args.emit_lmdb, args.output_dir)
    
    # Process test corpus if specified
    if args.test_folder:
        process_corpus('test', args.test_folder, merges, token2id, args,
                       args.emit_jsonl, args.emit_npz, args.emit_lmdb, args.output_dir)

if __name__ == '__main__':
    main()