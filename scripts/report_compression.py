#!/usr/bin/env python3
import argparse, json, os, time
from pathlib import Path
from collections import Counter
from typing import Dict, Iterable, Tuple, List, Optional
from tqdm import tqdm

DEFAULT_MERGE_SEP = "¤"

def read_jsonl(path: Path, limit: int = 0) -> Iterable[dict]:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield json.loads(s)
            n += 1
            if limit and n >= limit:
                break

def load_tokenizer(tok_path: Path) -> Tuple[Dict[str,int], Optional[str], Dict]:
    with tok_path.open("r", encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok.get("vocab", {})
    merge_sep = tok.get("merge_sep", None)
    return vocab, merge_sep, tok

def guess_merge_sep(variant_dir: Path, fallback: str = DEFAULT_MERGE_SEP) -> str:
    # try tokenizer.json first
    tok_path = variant_dir / "tokenizer.json"
    if tok_path.exists():
        try:
            _, merge_sep, _ = load_tokenizer(tok_path)
            if isinstance(merge_sep, str) and len(merge_sep) > 0:
                return merge_sep
        except Exception:
            pass
    # try merges.jsonl meta
    merges_path = variant_dir / "merges.jsonl"
    if merges_path.exists():
        try:
            with merges_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    if "meta" in obj and "merge_sep" in obj["meta"]:
                        m = obj["meta"]["merge_sep"]
                        if isinstance(m, str) and len(m) > 0:
                            return m
                        break
        except Exception:
            pass
    return fallback

def scan_encoded(encoded_path: Path, vocab: Dict[str,int], merge_sep: str, limit: int = 0,
                 top_k: int = 20) -> dict:
    punct = {"[", "]", "(", ")", ",", "+", "-", "*", "/", ":"}
    bad_patterns = (f"{merge_sep}[", f"{merge_sep}]", f"{merge_sep}(", f"{merge_sep})",
                    f"{merge_sep},", f"{merge_sep}+", f"{merge_sep}-", f"{merge_sep}*",
                    f"{merge_sep}/", f"{merge_sep}:", f"[{merge_sep}", f"]{merge_sep}",
                    f"({merge_sep}", f"){merge_sep}", f",{merge_sep}", f"+{merge_sep}",
                    f"-{merge_sep}", f"*{merge_sep}", f"/{merge_sep}", f":{merge_sep}")

    stats = {
        "datapoints_scanned": 0,
        "total_tokens_post": 0,          # after-BPE tokens (including <EOS>)
        "joined_tokens": 0,              # tokens that contain merge_sep
        "multi_join_tokens": 0,          # tokens that contain 2+ merge_sep
        "bad_punct_merge_tokens": 0,     # merged tokens containing pure punct atoms
        "bad_pattern_hits": 0,           # explicit pattern violations like '¤[' or ',¤'
        "eos_count": 0,
        "oov_tokens": 0,
        "unique_tokens_used": 0
    }

    joined = Counter()
    atoms = Counter()
    used_vocab = set()

    instr_pre_lengths: List[int] = []
    instr_post_lengths: List[int] = []

    def flush_instr(pre_len: int, post_len: int):
        if pre_len > 0 or post_len > 0:
            instr_pre_lengths.append(pre_len)
            instr_post_lengths.append(post_len)

    pbar = tqdm(total=None, desc=f"Scan {encoded_path.name}", dynamic_ncols=True)
    for rec in read_jsonl(encoded_path, limit):
        stats["datapoints_scanned"] += 1
        for key in ("func1_tok", "func2_tok"):
            toks = rec.get(key, [])
            pre_len = 0
            post_len = 0
            for t in toks:
                if t == "<EOS>":
                    stats["eos_count"] += 1
                    flush_instr(pre_len, post_len)
                    pre_len = 0; post_len = 0
                    continue

                post_len += 1
                parts = t.split(merge_sep)
                pre_len += len(parts)

                stats["total_tokens_post"] += 1
                if merge_sep in t:
                    stats["joined_tokens"] += 1
                    joined[t] += 1
                    if t.count(merge_sep) > 1:
                        stats["multi_join_tokens"] += 1
                    if any(p in punct for p in parts):
                        stats["bad_punct_merge_tokens"] += 1
                    if any(pat in t for pat in bad_patterns):
                        stats["bad_pattern_hits"] += 1
                for a in parts:
                    atoms[a] += 1

                # OOV against tokenizer vocab
                if vocab:
                    if t not in vocab:
                        stats["oov_tokens"] += 1
                    else:
                        used_vocab.add(t)
            # final flush if record didn't end with <EOS>
            flush_instr(pre_len, post_len)
        pbar.update(1)
    pbar.close()

    stats["unique_tokens_used"] = len(used_vocab)
    atoms_total_pre = sum(atoms.values())
    post_total = stats["total_tokens_post"]
    ratio = (post_total / atoms_total_pre) if atoms_total_pre else 1.0
    shrink_pct = (1.0 - ratio) * 100.0

    n_instr = len(instr_pre_lengths)
    if n_instr and sum(instr_pre_lengths) > 0:
        avg_pre = sum(instr_pre_lengths) / n_instr
        avg_post = sum(instr_post_lengths) / n_instr
        avg_ratio = (avg_post / avg_pre) if avg_pre else 1.0
        avg_shrink = (1.0 - avg_ratio) * 100.0
    else:
        avg_pre = avg_post = avg_ratio = 0.0
        avg_shrink = 0.0

    return {
        "stats": stats,
        "compression": {
            "atoms_total_pre": atoms_total_pre,
            "tokens_total_post": post_total,
            "ratio_post_over_pre": ratio,
            "shrink_percent": shrink_pct,
            "avg_instr_pre": avg_pre,
            "avg_instr_post": avg_post,
            "avg_instr_ratio_post_over_pre": avg_ratio,
            "avg_instr_shrink_percent": avg_shrink,
            "n_instructions": n_instr
        },
        "top_merged_tokens": joined.most_common(top_k),
        "top_atoms": atoms.most_common(top_k)
    }

def main():
    ap = argparse.ArgumentParser("Compute compression directly from encoded.jsonl + tokenizer.json")
    ap.add_argument("--variant-dir", required=True, help="Folder containing tokenizer.json and {train,val,test}_encoded.jsonl")
    ap.add_argument("--split", choices=["train","val","test","all"], default="test", help="Which split to scan")
    ap.add_argument("--encoded", default=None, help="Explicit encoded jsonl path (overrides --split)")
    ap.add_argument("--tokenizer", default=None, help="Explicit tokenizer path (defaults to <variant-dir>/tokenizer.json)")
    ap.add_argument("--merge-sep", default=None, help="Override merge separator (defaults to from tokenizer/merges.jsonl or '¤')")
    ap.add_argument("--limit", type=int, default=0, help="Max datapoints to scan (0=all)")
    ap.add_argument("--top-k", type=int, default=20, help="Top-K for merged tokens/atoms")
    ap.add_argument("--out", default=None, help="Where to save JSON report (defaults to <variant-dir>/compression_report.json)")
    args = ap.parse_args()

    vdir = Path(args.variant_dir)
    if not vdir.exists():
        raise SystemExit(f"Variant dir not found: {vdir}")

    tok_path = Path(args.tokenizer) if args.tokenizer else (vdir / "tokenizer.json")
    if not tok_path.exists():
        raise SystemExit(f"tokenizer.json not found: {tok_path}")

    vocab, tok_merge_sep, tok_meta = load_tokenizer(tok_path)
    merge_sep = args.merge_sep or tok_merge_sep or guess_merge_sep(vdir) or DEFAULT_MERGE_SEP

    results = {"variant_dir": str(vdir), "tokenizer": str(tok_path), "merge_sep": merge_sep}

    def one(encoded_path: Path, tag: str) -> dict:
        if not encoded_path.exists():
            return {"error": f"missing {encoded_path}"}
        return scan_encoded(encoded_path, vocab, merge_sep, limit=args.limit, top_k=args.top_k)

    if args.encoded:
        # single file mode
        enc_path = Path(args.encoded)
        results["single"] = one(enc_path, "single")
    elif args.split == "all":
        results["train"] = one(vdir / "train_encoded.jsonl", "train")
        results["val"]   = one(vdir / "val_encoded.jsonl", "val")
        results["test"]  = one(vdir / "test_encoded.jsonl", "test")
    else:
        results[args.split] = one(vdir / f"{args.split}_encoded.jsonl", args.split)

    out_path = Path(args.out) if args.out else (vdir / "compression_report.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # console summary
    def summarize(name: str, block: dict):
        if "error" in block:
            print(f"[{name}] ERROR: {block['error']}")
            return
        comp = block["compression"]
        stats = block["stats"]
        print(f"[{name}] shrink={comp['shrink_percent']:.2f}%  avg_instr_shrink={comp['avg_instr_shrink_percent']:.2f}%  "
              f"joined_ratio={(stats['joined_tokens']/stats['total_tokens_post']) if stats['total_tokens_post'] else 0.0:.4f}  "
              f"bad_punct={stats['bad_punct_merge_tokens']}  multi_join={stats['multi_join_tokens']}  "
              f"oov_rate={(stats['oov_tokens']/stats['total_tokens_post']) if stats['total_tokens_post'] else 0.0:.4f}")

    if args.encoded:
        summarize("single", results["single"])
    elif args.split == "all":
        for k in ("train","val","test"):
            summarize(k, results[k])
    else:
        summarize(args.split, results[args.split])

    print(f"Report saved -> {out_path}")

if __name__ == "__main__":
    main()
