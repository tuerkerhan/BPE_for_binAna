#!/usr/bin/env python3
"""
retokenize_pairs.py

Fast, multicore retokenizer for an existing pairwise JSONL(.gz):
- Builds a NEW tokenizer (v2, frequency-based) from the PAIRS file itself
  (optionally sampled), with optional vocab cap (--target-vocab).
- Normalizes addresses/immediates with --addr-mode:
    placeholder: ADDR/MEM_ADDR/IMM/IMM_SMALL/SYMBOL/MEM  (recommended)
    bytes:       ADDRB|IMM_B|MEM_ADDRB + BYTE_00..BYTE_FF tokens (keeps vocab small, longer seqs)
    keep:        no numeric/address normalization
- Remaps the whole dataset to new IDs without re-encoding from raw binaries.

Designed for BinBench-style pairs:
  {"func1_ids":[...], "func2_ids":[...], "label":0/1}
  or with tokens: {"func1_tokens":[...], "func2_tokens":[...]}

Usage (recommended start):
  python retokenize_pairs_v4.py \
    --old-tokenizer path/to/tokenizer.json \
    --pairs-in path/to/pairs.jsonl \
    --pairs-out path/to/pairs.retok.jsonl \
    --save-tokenizer path/to/tokenizer_retok.json \
    --addr-mode placeholder \
    --workers 8 --batch-size 4000 \
    --sample-rate 0.25            # build tokenizer on 25% of lines
    # --target-vocab 16000        # optional pruning
"""

import argparse, gzip, json, os, re, random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import Dict, Iterable, List, Optional, Tuple, Any

PAD, UNK = "<PAD>", "<UNK>"

# --------- patterns ----------
HEX_RE       = re.compile(r"^0x[0-9a-fA-F]+$")
DEC_RE       = re.compile(r"^[+-]?\d+$")
SYM_ADDR_RE  = re.compile(r"^(loc|sub|off|ptr)_[0-9A-Fa-f]+$")
MEM_PTR_RE   = re.compile(r"(?:^|\\s)(?:qword|dword|xmmword|byte|word)\\s+ptr\\b", re.IGNORECASE)
MEM_BRACK_RE = re.compile(r"\\[.*?\\]")
BR_HEX_RE    = re.compile(r"0x[0-9a-fA-F]+")
SMALL_IMM    = {-1,0,1,2,4,8,10,16,32,64,128,256}

# byte tokens: BYTE_00 .. BYTE_FF
def byte_token(b: int) -> str: return f"BYTE_{b:02X}"

def open_maybe_gzip(path: str, mode: str):
    """Windows/Unix safe text I/O, auto gzip by extension."""
    if "w" in mode:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8", newline="")
    return open(path, mode, encoding="utf-8", newline="")

def load_old_tokenizer(path: str):
    with open(path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    t2i = tok.get("token2id", {})
    i2t = {int(v): k for k, v in t2i.items()}
    return tok, t2i, i2t

# ---------- address/imm handling ----------
def addr_bytes_from_hex_str(hstr: str) -> List[int]:
    """hstr without '0x' → bytes (big-endian, minimal)."""
    h = hstr.upper()
    if len(h) % 2 == 1: h = "0" + h
    try:
        return [int(h[i:i+2], 16) for i in range(0, len(h), 2)]
    except Exception:
        return []

def dec_to_bytes(val: int) -> List[int]:
    """Absolute value to minimal big-endian bytes, capped to reasonable width."""
    v = abs(val)
    if v == 0: return [0]
    bs = []
    while v:
        bs.append(v & 0xFF)
        v >>= 8
    return list(reversed(bs))[:8]   # cap to 8 bytes

def normalize_token(tok: str, mode: str) -> List[str]:
    """
    Returns a list of tokens (can be length>1 for 'bytes' mode).
    Modes:
      - placeholder: single canonical token
      - bytes: a marker + sequence of BYTE_xx
      - keep: unchanged
    """
    if tok in (PAD, UNK) or mode == "keep":
        return [tok]

    # common fast-paths
    if MEM_PTR_RE.search(tok):        return ["MEM"]
    if MEM_BRACK_RE.search(tok) and BR_HEX_RE.search(tok):
        if mode == "placeholder":     return ["MEM_ADDR"]
        # bytes mode: extract first hex in brackets
        m = BR_HEX_RE.search(tok)
        if not m: return ["MEM_ADDR"]
        bs = addr_bytes_from_hex_str(m.group(0)[2:])
        return ["MEM_ADDRB"] + [byte_token(b) for b in bs] if bs else ["MEM_ADDR"]

    if SYM_ADDR_RE.search(tok):
        return ["ADDR"] if mode=="placeholder" else ["ADDRB", byte_token(0)]  # marker with dummy 0 if unknown

    if HEX_RE.match(tok):
        h = tok[2:]
        if mode == "placeholder":
            return ["ADDR"] if len(h) >= 6 else ["IMM_SMALL"]
        # bytes mode
        bs = addr_bytes_from_hex_str(h)
        if len(h) >= 6:
            return ["ADDRB"] + [byte_token(b) for b in bs] if bs else ["ADDRB", byte_token(0)]
        # small hex immediate
        if not bs: return ["IMM_B", byte_token(0)]
        return (["IMM_B"] + [byte_token(b) for b in bs]) if int(h,16) not in SMALL_IMM else ["IMM_SMALL"]

    if DEC_RE.match(tok):
        if mode == "placeholder":
            try:
                v = int(tok, 10)
                return ["IMM_SMALL"] if v in SMALL_IMM else ["IMM"]
            except Exception:
                return ["IMM"]
        # bytes mode
        try:
            v = int(tok,10)
        except Exception:
            return ["IMM_B", byte_token(0)]
        if v in SMALL_IMM:
            return ["IMM_SMALL"]
        bs = dec_to_bytes(v)
        out = ["IMM_B"] + [byte_token(b) for b in bs]
        return out

    # symbol-ish
    if tok.startswith("_Z") or ("::" in tok) or ("<" in tok and ">" in tok) or ("@" in tok):
        return ["SYMBOL"]
    if "_" in tok and re.match(r"[A-Za-z_][A-Za-z0-9_]*", tok):
        return ["SYMBOL"]

    return [tok]

# ---------- dataset helpers ----------
def recover_tokens_from_record(rec: dict, i2t: Dict[int,str], mode: str) -> Iterable[str]:
    # Prefer explicit tokens if present
    for key in ("func1_tokens","func2_tokens"):
        toks = rec.get(key)
        if isinstance(toks, list) and (not toks or isinstance(toks[0], str)):
            for t in toks:
                for out in normalize_token(t, mode):  # may yield multiple tokens in bytes mode
                    yield out
    # Else recover from ids
    for key in ("func1_ids","func2_ids"):
        ids = rec.get(key)
        if isinstance(ids, list) and (not ids or isinstance(ids[0], (int, float))):
            for i in ids:
                t = i2t.get(int(i), UNK)
                for out in normalize_token(t, mode):
                    yield out

def batched_iterable(it, batch_size: int):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) >= batch_size:
            yield batch; batch = []
    if batch: yield batch

def worker_count_batch(lines: List[str], i2t: Dict[int,str], mode: str) -> Tuple[Counter, int]:
    counts = Counter(); n=0
    for line in lines:
        s = line.strip()
        if not s: continue
        try: rec = json.loads(s)
        except: continue
        for t in recover_tokens_from_record(rec, i2t, mode):
            counts[t]+=1
        n += 1
    return counts, n

def worker_remap_batch(lines: List[str], i2t: Dict[int,str], t2i_new: Dict[str,int], mode: str):
    unk = t2i_new.get(UNK,1)
    out_lines=[]; wrote=0; tot=0; unk_tot=0
    for line in lines:
        s=line.strip()
        if not s: continue
        try: rec=json.loads(s)
        except: continue

        def map_arr(ids_key: str, toks_key: str):
            nonlocal tot, unk_tot
            toks = rec.get(toks_key)
            expanded: List[str] = []
            if isinstance(toks, list) and (not toks or isinstance(toks[0], str)):
                for t in toks:
                    expanded.extend(normalize_token(t, mode))
            else:
                ids = rec.get(ids_key)
                if not (isinstance(ids, list) and (not ids or isinstance(ids[0], (int, float)))): return None
                for i in ids:
                    expanded.extend(normalize_token(i2t.get(int(i), UNK), mode))
            new_ids=[]
            for t in expanded:
                nid = t2i_new.get(t, unk)
                if nid == unk: unk_tot += 1
                tot += 1
                new_ids.append(nid)
            return new_ids

            # Note: we intentionally drop original token strings to keep output compact.

        f1 = map_arr("func1_ids","func1_tokens")
        f2 = map_arr("func2_ids","func2_tokens")
        if f1 is not None: rec["func1_ids"]=f1
        if f2 is not None: rec["func2_ids"]=f2
        out_lines.append(json.dumps(rec, ensure_ascii=False))
        wrote += 1
    return out_lines, wrote, tot, unk_tot

# ---------- tokenizer build ----------
def build_new_tokenizer(old_tok: Dict[str,Any], old_t2i: Dict[str,int], counts: Counter,
                        target_vocab: Optional[int], min_count: int) -> Dict[str,Any]:
    agg = Counter(counts)
    for sp in (PAD, UNK):
        if sp not in agg: agg[sp]=10**18
    if min_count>0:
        for t in list(agg.keys()):
            if t not in (PAD, UNK) and agg[t] < min_count:
                del agg[t]
    # deterministic: sort by (-freq, old_id or token string)
    old_id = defaultdict(lambda: 10**12, old_t2i)
    sorted_tokens = sorted(agg.keys(), key=lambda t: (-agg[t], old_id[t]))

    if target_vocab is not None:
        keep = max(2, target_vocab)
        head, seen = [], set()
        for sp in (PAD, UNK): head.append(sp); seen.add(sp)
        for t in sorted_tokens:
            if t in seen: continue
            head.append(t); seen.add(t)
            if len(head) >= keep: break
        sorted_tokens = head

    new_t2i = {t:i for i,t in enumerate(sorted_tokens)}

    # keep merges if any, but they are not required here
    merges = old_tok.get("merges", [])
    merges_str = []
    for m in merges:
        if isinstance(m, str): merges_str.append(m.strip())
        else:
            try: a,b = m; merges_str.append(f"{a} {b}")
            except: pass

    meta = old_tok.get("meta", {})
    meta.update({"id_assignment":"frequency_based",
                 "final_vocab_size":len(new_t2i)})
    return {"version":2, "merges":merges_str, "token2id":new_t2i, "meta":meta}

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser("Fast multicore retokenizer with dynamic address handling.")
    ap.add_argument("--old-tokenizer", required=True)
    ap.add_argument("--pairs-in", required=True)
    ap.add_argument("--pairs-out", required=True)
    ap.add_argument("--save-tokenizer", required=True)
    ap.add_argument("--addr-mode", choices=["placeholder","bytes","keep"], default="placeholder")
    ap.add_argument("--target-vocab", type=int, default=None)
    ap.add_argument("--min-count", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count()-1))
    ap.add_argument("--batch-size", type=int, default=4000)
    ap.add_argument("--ordered-write", action="store_true")
    ap.add_argument("--sample-rate", type=float, default=1.0, help="0<r<=1; fraction of lines used to build tokenizer")
    ap.add_argument("--write-map", default=None)
    args = ap.parse_args()

    old_tok, old_t2i, old_i2t = load_old_tokenizer(args.old_tokenizer)

    # ---- Pass 1: Count tokens (maybe sampling) ----
    print(f"[1/4] Counting tokens (addr-mode={args.addr_mode}, sample={args.sample_rate}) with {args.workers} workers...", flush=True)
    counts = Counter(); nlines=0
    def sampled_batches(fin):
        if args.sample_rate >= 1.0:
            yield from batched_iterable(fin, args.batch_size)
            return
        # probabilistic sampling by line
        batch = []
        rng = random.Random(1337)
        for line in fin:
            if rng.random() <= args.sample_rate:
                batch.append(line)
                if len(batch) >= args.batch_size:
                    yield batch; batch=[]
        if batch: yield batch

    with open_maybe_gzip(args.pairs_in, "r") as fin, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_count_batch, batch, old_i2t, args.addr_mode)
                for batch in sampled_batches(fin)]
        for fut in as_completed(futs):
            c,n = fut.result(); counts.update(c); nlines += n
    print(f"[1/4] Counted {sum(counts.values()):,} tokens across ~{nlines:,} sampled lines.", flush=True)

    # ---- Pass 2: Build tokenizer ----
    print("[2/4] Building tokenizer (v2, freq-based IDs)...", flush=True)
    new_tok = build_new_tokenizer(old_tok, old_t2i, counts, args.target_vocab, args.min_count)
    os.makedirs(os.path.dirname(os.path.abspath(args.save_tokenizer)) or ".", exist_ok=True)
    with open(args.save_tokenizer, "w", encoding="utf-8") as f:
        json.dump(new_tok, f, indent=2)
    print(f"[2/4] Saved tokenizer -> {args.save_tokenizer} (vocab={len(new_tok['token2id'])})", flush=True)

    # ---- Pass 3: Remap whole dataset ----
    print("[3/4] Remapping dataset to new IDs...", flush=True)
    t2i_new = new_tok["token2id"]
    total_written=0; total_tokens=0; total_unk=0
    if args.ordered_write:
        next_idx=0; buf={}
        with open_maybe_gzip(args.pairs_in,"r") as fin, open_maybe_gzip(args.pairs_out,"w") as fout, \
             ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs={}
            for idx, batch in enumerate(batched_iterable(fin, args.batch_size)):
                futs[ex.submit(worker_remap_batch, batch, old_i2t, t2i_new, args.addr_mode)] = idx
            for fut in as_completed(futs):
                idx=futs[fut]
                lines,wrote,toks,unk=fut.result()
                buf[idx]=(lines,wrote,toks,unk)
                while next_idx in buf:
                    lines,wrote,toks,unk = buf.pop(next_idx)
                    for s in lines: fout.write(s+"\n")
                    total_written += wrote; total_tokens += toks; total_unk += unk
                    next_idx += 1
    else:
        with open_maybe_gzip(args.pairs_in,"r") as fin, open_maybe_gzip(args.pairs_out,"w") as fout, \
             ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(worker_remap_batch, batch, old_i2t, t2i_new, args.addr_mode)
                    for batch in batched_iterable(fin, args.batch_size)]
            for fut in as_completed(futs):
                lines,wrote,toks,unk = fut.result()
                for s in lines: fout.write(s+"\n")
                total_written += wrote; total_tokens += toks; total_unk += unk

    unk_rate = 0.0 if total_tokens==0 else 100.0*total_unk/total_tokens
    print(f"[4/4] Done: wrote {total_written:,} lines → {args.pairs_out} | UNK rate {unk_rate:.2f}%.", flush=True)

    if args.write_map:
        print("[post] Writing old_id -> new_id mapping...", flush=True)
        unk_id = t2i_new.get(UNK,1)
        mapping = {str(oid): t2i_new.get(tok, unk_id) for oid, tok in old_i2t.items()}
        with open(args.write_map,"w",encoding="utf-8") as f: json.dump(mapping, f, indent=2)
        print(f"[post] Saved mapping -> {args.write_map}", flush=True)

if __name__ == "__main__":
    main()
