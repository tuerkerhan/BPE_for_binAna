#!/usr/bin/env python3
import argparse
import json
import os
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import multiprocessing as mp

def sanitize_filename(name: str) -> str:
    # Same logic as in build_pairwise_dataset_v2.py
    name = name.replace("::", "--").replace("<", "_").replace(">", "_").replace("*", "_").replace(" ", "")
    return name.lstrip("/\\")  # Also remove leading separators

def read_pairs(pairs_path: str, max_pairs: int) -> List[dict]:
    pairs = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("#", "//")):
                continue
            pairs.append(json.loads(s))
            if max_pairs and len(pairs) >= max_pairs:
                break
    return pairs

def extract_instructions_from_json(obj: dict) -> List[str]:
    """
    JSON structure: {"asm": { func_addr: { instr_addr: {"code": "..."} } } }
    """
    seq: List[str] = []
    asm = obj.get("asm", {})
    # If you want to keep the order deterministic: sorted(asm.keys()) etc.
    for _faddr, block in asm.items():
        for _iaddr, ins in block.items():
            code = None
            if isinstance(ins, dict):
                code = ins.get("code")
            if code:
                seq.append(code)
    return seq

def _load_one(args: Tuple[str, str]) -> Tuple[str, Optional[List[str]], Optional[str]]:
    """
    Worker: (original_path, full_fs_path) -> (original_path, instructions or None, error_msg or None)
    """
    orig, full = args
    try:
        with open(full, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        seq = extract_instructions_from_json(data)
        return (orig, seq, None)
    except Exception as e:
        return (orig, None, f"{type(e).__name__}: {e}")

def build_cache(asm_root: str, paths: List[str], workers: int) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """
    paths: original paths from the pair file (may start with /)
    Returns:
      ok_cache: {orig_path: [instr_code, ...]}
      err_cache: {orig_path: error_str}
    """
    # Sanitize each path and convert it to the real file location
    tasks = []
    for p in paths:
        fs_rel = sanitize_filename(p)
        tasks.append((p, os.path.join(asm_root, fs_rel)))

    ok_cache: Dict[str, List[str]] = {}
    err_cache: Dict[str, str] = {}

    if workers and workers > 1:
        with mp.Pool(processes=workers) as pool:
            for orig, seq, err in tqdm(pool.imap_unordered(_load_one, tasks, chunksize=50),
                                       total=len(tasks), desc="Load ASM JSON"):
                if err is None and seq is not None:
                    ok_cache[orig] = seq
                else:
                    err_cache[orig] = err or "Unknown error"
    else:
        for orig, full in tqdm(tasks, total=len(tasks), desc="Load ASM JSON"):
            o, seq, err = _load_one((orig, full))
            if err is None and seq is not None:
                ok_cache[o] = seq
            else:
                err_cache[o] = err or "Unknown error"

    return ok_cache, err_cache

def split_sequential(items: List[dict], tr: float, vr: float, tes: float) -> Tuple[List[dict], List[dict], List[dict]]:
    assert abs((tr + vr + tes) - 1.0) < 1e-6, "Sum of train/val/test ratios must be 1"
    n = len(items)
    n_train = int(n * tr)
    n_val = int(n * vr)
    # remaining test
    n_test = n - n_train - n_val
    train = items[:n_train]
    val = items[n_train:n_train + n_val]
    test = items[n_train + n_val:]
    assert len(test) == n_test
    return train, val, test

def main():
    ap = argparse.ArgumentParser("Preprocess (pairs -> raw instructions + sequential split)")
    ap.add_argument("--pairs", required=True, help="binary-similarity-*.jsonl (JSONL)")
    ap.add_argument("--asm-root", required=True, help="ASM JSON root directory")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--max-pairs", type=int, default=300000, help="First N pairs (default 300k)")
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2),
                    help="Parallelize JSON reading (default ~half CPU)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Load pairs sequentially
    pairs = read_pairs(args.pairs, args.max_pairs)
    print(f"Pairs loaded: {len(pairs):,}")

    # 2) Extract unique relevant paths
    uniq_paths: List[str] = []
    seen = set()
    for rec in pairs:
        for p in rec.get("paths", []):
            if p not in seen:
                seen.add(p)
                uniq_paths.append(p)
    print(f"Unique function JSON paths: {len(uniq_paths):,}")

    # 3) Read ASM JSONs → cache
    ok_cache, err_cache = build_cache(args.asm_root, uniq_paths, workers=args.workers)
    print(f"Files OK: {len(ok_cache):,} | Files missing/bad: {len(err_cache):,}")

    # 4) Build pairs sequentially; skip if one side is missing
    usable: List[dict] = []
    skipped_pairs = 0
    for rec in pairs:
        try:
            dp_id = rec.get("datapoint_id")
            path1, path2 = rec["paths"]
            sim = rec.get("similarity")  # "+1" / "-1" etc.

            seq1 = ok_cache.get(path1)
            seq2 = ok_cache.get(path2)
            if not seq1 or not seq2:
                skipped_pairs += 1
                continue

            usable.append({
                "datapoint_id": dp_id,
                "paths": [path1, path2],
                "similarity": sim,
                "func1_instr": seq1,
                "func2_instr": seq2,
                "func1_len": len(seq1),
                "func2_len": len(seq2),
            })
        except Exception:
            skipped_pairs += 1

    print(f"Usable pairs: {len(usable):,} | Skipped pairs: {skipped_pairs:,}")

    if not usable:
        print("No usable pairs. Exiting.")
        return

    # 5) Sequential split
    tr, va, te = split_sequential(usable, args.train_ratio, args.val_ratio, args.test_ratio)
    print(f"Split -> train: {len(tr):,}, val: {len(va):,}, test: {len(te):,}")

    def dump_jsonl(path: str, items: List[dict]):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    train_out = os.path.join(args.out_dir, "train_raw_pairs.jsonl")
    val_out   = os.path.join(args.out_dir, "val_raw_pairs.jsonl")
    test_out  = os.path.join(args.out_dir, "test_raw_pairs.jsonl")
    dump_jsonl(train_out, tr)
    dump_jsonl(val_out, va)
    dump_jsonl(test_out, te)
    print(f"Saved:\n  {train_out}\n  {val_out}\n  {test_out}")

    # 6) Summary/report
    meta = {
        "input_pairs": os.path.abspath(args.pairs),
        "asm_root": os.path.abspath(args.asm_root),
        "max_pairs_requested": args.max_pairs,
        "pairs_loaded": len(pairs),
        "unique_paths": len(uniq_paths),
        "files_ok": len(ok_cache),
        "files_missing_or_error": len(err_cache),
        "skipped_pairs": skipped_pairs,
        "usable_pairs": len(usable),
        "split": {
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "ratios": [args.train_ratio, args.val_ratio, args.test_ratio]
        },
        "errors_sample": dict(list(err_cache.items())[:20])  # first 20 error examples
    }
    meta_out = os.path.join(args.out_dir, "preprocess_meta.json")
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Meta saved: {meta_out}")

if __name__ == "__main__":
    main()
