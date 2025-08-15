#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
import logging
from collections import Counter
from typing import List, Dict, Tuple, Iterable, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import math

# -----------------------
# tqdm: always-on wrapper
# -----------------------
from tqdm import tqdm as _tqdm
def tqdm(*args, **kwargs):
    defaults = dict(dynamic_ncols=True, ascii=True, mininterval=0.2, smoothing=0.1, leave=False)
    defaults.update(kwargs)
    return _tqdm(*args, **defaults)

# -----------------------
# Logging (tqdm-safe)
# -----------------------
LOGGER = logging.getLogger("tokenize_instructions")

class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            _tqdm.write(msg)
        except Exception:
            pass

def setup_logging(level: str = "INFO", log_file: str = None):
    LOGGER.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    LOGGER.handlers.clear()
    ch = TqdmLoggingHandler()
    ch.setFormatter(fmt)
    LOGGER.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    LOGGER.info("Logging initialized. level=%s, log_file=%s", level, log_file or "-")

# -----------------------
# Normalization / Lexing
# -----------------------
HEX_RE = re.compile(r"0[xX][0-9a-fA-F]+")
DEC_RE = re.compile(r"-?\d+")
SYM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SPLIT_RE = re.compile(r"(\[|\]|,|\+|\-|\*|/|:|\(|\))")

SIZE_KEYWORDS = {
    "BYTE": "BYTE_PTR", "WORD": "WORD_PTR", "DWORD": "DWORD_PTR", "QWORD": "QWORD_PTR"
}
REGS = set("""
AL CL DL BL AH CH DH BH AX CX DX BX SP BP SI DI
EAX ECX EDX EBX ESP EBP ESI EDI
RAX RBX RCX RDX RSI RDI RBP RSP R8 R9 R10 R11 R12 R13 R14 R15
EIP RIP
""".split())

# segment prefixes handled as single token (e.g., "FS:")
SEGMENT_REGS = {"FS", "GS", "CS", "SS"}

def _upper_clean(s: str) -> str:
    return " ".join(s.strip().split()).upper()

def join_tokens(tokens: List[str]) -> str:
    """Canonical join with tight brackets and sane spacing."""
    out: List[str] = []
    for t in tokens:
        if t in {",", "+", "-", "*", "/", ":", "]", ")"}:
            out.append(t); continue
        if t in {"[", "("}:
            out.append(t); continue
        if not out:
            out.append(t)
        else:
            prev = out[-1]
            if prev in {"[", "(", ",", "+", "-", "*", "/", ":"}:
                out.append(t)
            elif prev.endswith("_PTR"):
                out.append(" "); out.append(t)
            else:
                out.append(" "); out.append(t)
    s = "".join(out)
    s = s.replace("_PTR [", "_PTR[")
    s = " ".join(s.strip().split())
    return s

def lexemes_from_instruction(instr: str, labeling: str, map_symbols: bool) -> List[str]:
    """
    labeling:
      - 'label'   : hex/dec -> <HEX>/<IMM>/<NEGIMM>, numbers inside [...] -> <OFF>
      - 'numeric' : keep numbers (hex uppercased)
      - 'none'    : uppercase + canonical spacing only
    """
    s = _upper_clean(instr)
    parts = [p for p in SPLIT_RE.split(s) if p and not p.isspace()]
    raw: List[str] = []
    for p in parts:
        if p in "[],+-*/:()":
            raw.append(p)
        else:
            raw.extend([t for t in p.split() if t])

    out: List[str] = []
    i = 0
    while i < len(raw):
        t = raw[i]

        # Join segment prefixes like FS: into a single token
        if t in SEGMENT_REGS and i + 1 < len(raw) and raw[i + 1] == ":":
            out.append(f"{t}:")
            i += 2
            continue

        # QWORD PTR -> QWORD_PTR (and swallow trailing 'PTR')
        if t in SIZE_KEYWORDS:
            out.append(SIZE_KEYWORDS[t])
            if i + 1 < len(raw) and raw[i+1] == "PTR":
                i += 2
            else:
                i += 1
            continue

        # Registers
        if t in REGS:
            out.append(t); i += 1; continue

        # Symbols / mnemonics
        if SYM_RE.match(t) and not HEX_RE.match(t) and not DEC_RE.match(t):
            if map_symbols and out and out[-1] in {"CALL", "JMP"}:
                out.append("<SYM>")
            else:
                out.append(t)
            i += 1; continue

        # Numbers outside brackets
        if labeling == "label":
            if HEX_RE.fullmatch(t):
                out.append("<HEX>"); i += 1; continue
            if DEC_RE.fullmatch(t):
                out.append("<NEGIMM>" if t.startswith("-") else "<IMM>"); i += 1; continue
        elif labeling == "numeric":
            if HEX_RE.fullmatch(t):
                out.append(t.upper()); i += 1; continue
            if DEC_RE.fullmatch(t):
                out.append(t); i += 1; continue

        # Bracketed part: numbers -> <OFF> in 'label' mode
        if t == "[":
            out.append(t)
            j = i + 1
            while j < len(raw) and raw[j] != "]":
                tok = raw[j]
                if labeling == "label" and (HEX_RE.fullmatch(tok) or DEC_RE.fullmatch(tok)):
                    out.append("<OFF>")
                else:
                    out.append(tok)
                j += 1
            if j < len(raw) and raw[j] == "]":
                out.append("]"); i = j + 1
            else:
                i = j
            continue

        out.append(t); i += 1

    # Drop stray 'PTR' after *_PTR
    cleaned: List[str] = []
    for idx, tok in enumerate(out):
        if tok == "PTR" and idx > 0 and out[idx-1].endswith("_PTR"):
            continue
        cleaned.append(tok)
    return cleaned

def normalize_instruction(instr: str, labeling: str, map_symbols: bool) -> str:
    return join_tokens(lexemes_from_instruction(instr, labeling, map_symbols))

# -----------------------
# Parallel helpers
# -----------------------
def _chunks(n_items: int, n_chunks: int) -> List[Tuple[int, int]]:
    n_chunks = max(1, n_chunks)
    size = math.ceil(n_items / n_chunks)
    return [(i, min(i + size, n_items)) for i in range(0, n_items, size)]

def _lex_chunk(args: Tuple[List[str], str, bool]) -> List[List[str]]:
    chunk, labeling, map_symbols = args
    return [lexemes_from_instruction(s, labeling, map_symbols) for s in chunk]

def _count_pairs_chunk(seqs: List[List[str]]) -> Counter:
    freq = Counter()
    for s in seqs:
        for a, b in zip(s, s[1:]):
            freq[(a, b)] += 1
    return freq

def _apply_merge_chunk(seqs: List[List[str]], pair: Tuple[str, str]) -> Tuple[List[List[str]], int]:
    a, b = pair
    merged = f"{a}¤{b}"
    changed_total = 0
    out_all: List[List[str]] = []
    for s in seqs:
        i = 0; out = []; changed = 0
        while i < len(s):
            if i < len(s) - 1 and s[i] == a and s[i+1] == b:
                out.append(merged); i += 2; changed += 1
            else:
                out.append(s[i]); i += 1
        changed_total += changed
        out_all.append(out)
    return out_all, changed_total

# -----------------------
# BPE (lexeme-level)
# -----------------------
MERGE_SEP = "¤"
PUNCT_TOKENS = {"[", "]", "(", ")", ",", "+", "-", "*", "/", ":"}

def _join_count(token: str) -> int:
    return token.count(MERGE_SEP)

def _atom_contains_any(atom: str, disallow: set) -> bool:
    # Check both plain and merged atoms
    return any(part in disallow for part in atom.split(MERGE_SEP))

def valid_merge_pair(a: str, b: str, stop_set: set, max_chars: int,
                     max_joins: int, ban_punct: bool, punct_set: set) -> bool:
    # stop tokens inside either side
    if any(st in a.split(MERGE_SEP) for st in stop_set): return False
    if any(st in b.split(MERGE_SEP) for st in stop_set): return False
    # punctuation/bracket ban
    if ban_punct and (_atom_contains_any(a, punct_set) or _atom_contains_any(b, punct_set)):
        return False
    merged = f"{a}{MERGE_SEP}{b}"
    if max_chars and len(merged) > max_chars: return False
    if max_joins is not None and _join_count(merged) > max_joins: return False
    return True

def count_pair_freq_parallel(seqs: List[List[str]], workers: int) -> Counter:
    if workers <= 1 or len(seqs) < 2000:
        return _count_pairs_chunk(seqs)
    ranges = _chunks(len(seqs), workers)
    total = Counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_count_pairs_chunk, seqs[a:b]) for a, b in ranges]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="BPE: pair freq (reduce)"):
            total += fut.result()
    return total

def apply_merge_to_seqs_parallel(seqs: List[List[str]], pair: Tuple[str, str], workers: int) -> Tuple[List[List[str]], int]:
    if workers <= 1 or len(seqs) < 2000:
        out, changed = _apply_merge_chunk(seqs, pair)
        return out, changed
    ranges = _chunks(len(seqs), workers)
    new_seqs: List[Optional[List[str]]] = [None]*len(seqs)
    changed_total = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_apply_merge_chunk, seqs[a:b], pair) for a, b in ranges]
        for (a, b), fut in zip(ranges, tqdm(as_completed(futures), total=len(futures), desc="BPE: apply merge (reduce)")):
            chunk_out, chunk_changed = fut.result()
            new_seqs[a:b] = chunk_out
            changed_total += chunk_changed
    return new_seqs, changed_total  # type: ignore

def train_bpe_lexeme(train_instrs: List[List[str]], merges: int,
                     stop_merge_tokens: List[str], max_merge_chars: int,
                     min_pair_freq: int = 2, workers: int = 1,
                     ban_punct_merges: bool = True, max_merge_joins: int = 1) -> Tuple[List[Tuple[str, str]], List[dict]]:
    seqs = [list(s) for s in train_instrs]
    stop_set = set(stop_merge_tokens)
    learned: List[Tuple[str, str]] = []
    merges_info: List[dict] = []
    pbar = tqdm(total=merges, desc="BPE merges")
    for _ in range(merges):
        t0 = time.time()
        pair_freq = count_pair_freq_parallel(seqs, workers)
        pair_items = [(p, c) for p, c in pair_freq.items() if c >= min_pair_freq]
        if not pair_items:
            LOGGER.info("BPE: stopped (no pairs >= min_pair_freq).")
            break
        pair_items.sort(key=lambda x: x[1], reverse=True)

        chosen = None; chosen_freq = None
        for (a, b), c in pair_items[:1000]:
            if valid_merge_pair(a, b, stop_set, max_merge_chars, max_merge_joins,
                                ban_punct_merges, PUNCT_TOKENS):
                chosen = (a, b); chosen_freq = c; break
        if not chosen:
            LOGGER.info("BPE: stopped (no valid candidate).")
            break

        seqs, changed = apply_merge_to_seqs_parallel(seqs, chosen, workers)
        learned.append(chosen)
        step = len(learned)
        elapsed_ms = round((time.time() - t0) * 1000.0, 3)
        info = {
            "step": step, "a": chosen[0], "b": chosen[1],
            "merged": f"{chosen[0]}{MERGE_SEP}{chosen[1]}",
            "pair_freq": int(chosen_freq or 0),
            "changed_applied": int(changed),
            "elapsed_ms": elapsed_ms
        }
        merges_info.append(info)
        pbar.update(1)
        LOGGER.info("BPE %d/%d: %s + %s -> %s | freq=%d | changed=%d | %.1f ms",
                    step, merges, chosen[0], chosen[1], info["merged"],
                    info["pair_freq"], changed, elapsed_ms)
        if changed == 0:
            LOGGER.info("BPE: early stop (no change).")
            break
    pbar.close()
    LOGGER.info("BPE learned merges: %d", len(learned))
    return learned, merges_info

def apply_bpe_to_seq(seq: List[str], merges: List[Tuple[str, str]], max_passes: int = 2) -> List[str]:
    s = list(seq)
    for _ in range(max_passes):
        changed_any = False
        for a, b in merges:
            i = 0; out = []
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i+1] == b:
                    out.append(f"{a}{MERGE_SEP}{b}"); i += 2; changed_any = True
                else:
                    out.append(s[i]); i += 1
            s = out
        if not changed_any: break
    return s

# -----------------------
# Dataset IO
# -----------------------
def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Read {os.path.basename(path)}"):
            s = line.strip()
            if s: rows.append(json.loads(s))
    LOGGER.info("Loaded %s: %d items", path, len(rows))
    return rows

def iter_all_instr(pairs: List[dict]) -> Iterable[str]:
    for rec in pairs:
        for field in ("func1_instr", "func2_instr"):
            for instr in rec.get(field, []):
                yield instr

# -----------------------
# Vocab / IDs
# -----------------------
SPECIAL_TOKENS = ["<PAD>", "<UNK>"]

def build_vocab_from_counter(freq: Counter) -> Dict[str, int]:
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for tok, _c in freq.most_common():
        if tok not in vocab:
            vocab[tok] = len(vocab)
    LOGGER.info("Vocab size=%d (special=%d)", len(vocab), len(SPECIAL_TOKENS))
    if freq:
        LOGGER.info("Top tokens sample: %s", ", ".join([f"{t}:{c}" for t, c in list(freq.most_common(5))]))
    return vocab

def encode_tokens(tokens: List[str], vocab: Dict[str, int]) -> List[int]:
    unk = vocab["<UNK>"]
    return [vocab.get(t, unk) for t in tokens]

def save_json(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# -----------------------
# Streaming vocab builder (instruction unit)
# -----------------------
def _norm_count_chunk_instr(instrs: List[str], labeling: str, map_symbols: bool) -> Counter:
    c = Counter()
    for s in instrs:
        c[normalize_instruction(s, labeling, map_symbols)] += 1
    return c

def build_vocab_counter_from_pairs_parallel(train_pairs: List[dict], labeling: str, map_symbols: bool,
                                            workers: int, chunk_size: int) -> Counter:
    total = 0
    chunk: List[str] = []
    pbar = tqdm(total=None, desc="Build vocab (stream)")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = []
        for instr in iter_all_instr(train_pairs):
            chunk.append(instr); total += 1
            if len(chunk) >= chunk_size:
                futures.append(ex.submit(_norm_count_chunk_instr, chunk, labeling, map_symbols))
                chunk = []
                pbar.update(chunk_size)
        if chunk:
            futures.append(ex.submit(_norm_count_chunk_instr, chunk, labeling, map_symbols))
            pbar.update(len(chunk))
        freq = Counter()
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Merge counts"):
            freq += fut.result()
    pbar.close()
    LOGGER.info("Instruction corpus (streamed): %d instructions", total)
    return freq

# -----------------------
# Module-level workers for encoding (Windows-safe)
# -----------------------
_G_LABELING = None
_G_MAP_SYMBOLS = False
_G_VOCAB = None
_G_MERGES = None

def _init_enc_instr_worker(labeling, map_symbols, vocab):
    global _G_LABELING, _G_MAP_SYMBOLS, _G_VOCAB, _G_MERGES
    _G_LABELING = labeling
    _G_MAP_SYMBOLS = map_symbols
    _G_VOCAB = vocab
    _G_MERGES = None

def _init_enc_lex_worker(labeling, map_symbols, vocab, merges):
    global _G_LABELING, _G_MAP_SYMBOLS, _G_VOCAB, _G_MERGES
    _G_LABELING = labeling
    _G_MAP_SYMBOLS = map_symbols
    _G_VOCAB = vocab
    _G_MERGES = merges

def _encode_one_instruction_record(rec: dict):
    out_rec = {
        "datapoint_id": rec.get("datapoint_id"),
        "paths": rec.get("paths"),
        "similarity": rec.get("similarity")
    }
    oov = 0; total = 0; instr_count = 0
    for fn in ("func1_instr", "func2_instr"):
        ins_list = rec.get(fn, [])
        norm = [normalize_instruction(x, _G_LABELING, _G_MAP_SYMBOLS) for x in ins_list]
        ids = encode_tokens(norm, _G_VOCAB)
        out_rec[fn.replace("_instr", "_tok")] = norm
        out_rec[fn.replace("_instr", "_ids")] = ids
        total += len(ids); instr_count += len(ins_list)
        oov += sum(1 for t in norm if t not in _G_VOCAB)
    return out_rec, oov, total, instr_count

def _encode_one_lexbpe_record(rec: dict):
    out_rec = {
        "datapoint_id": rec.get("datapoint_id"),
        "paths": rec.get("paths"),
        "similarity": rec.get("similarity")
    }
    oov = 0; total = 0; instr_count = 0
    for fn in ("func1_instr", "func2_instr"):
        toks_all: List[str] = []; ids_all: List[int] = []
        for instr in rec.get(fn, []):
            lx = lexemes_from_instruction(instr, _G_LABELING, _G_MAP_SYMBOLS)
            bx = apply_bpe_to_seq(lx, _G_MERGES) if _G_MERGES else lx
            ids = encode_tokens(bx, _G_VOCAB)
            toks_all.extend(bx + ["<EOS>"])
            ids_all.extend(ids + [_G_VOCAB.get("<EOS>", _G_VOCAB.get("<UNK>"))])
            instr_count += 1
        out_rec[fn.replace("_instr", "_tok")] = toks_all
        out_rec[fn.replace("_instr", "_ids")] = ids_all
        total += len(ids_all)
        oov += sum(1 for t in toks_all if t not in _G_VOCAB)
    return out_rec, oov, total, instr_count

# -----------------------
# Parallel encoders (Windows-safe) — FIXED (init globals also in serial path)
# -----------------------
def encode_split_instruction_parallel(pairs: List[dict], vocab: Dict[str, int],
                                      labeling: str, map_symbols: bool, workers: int,
                                      enc_chunksize: int = 64) -> Tuple[List[dict], float, int, int]:
    if workers <= 1 or len(pairs) < 1000:
        _init_enc_instr_worker(labeling, map_symbols, vocab)  # ensure globals
        results = [_encode_one_instruction_record(r) for r in tqdm(pairs, desc="Encode (instruction)")]
    else:
        results = []
        with mp.Pool(processes=workers,
                     initializer=_init_enc_instr_worker,
                     initargs=(labeling, map_symbols, vocab)) as pool:
            for res in tqdm(pool.imap_unordered(_encode_one_instruction_record, pairs, chunksize=enc_chunksize),
                            total=len(pairs), desc="Encode (instruction, mp)"):
                results.append(res)
    rows = [r[0] for r in results]
    oov = sum(r[1] for r in results); total = sum(r[2] for r in results); instr_count = sum(r[3] for r in results)
    oov_rate = (oov/total) if total else 0.0
    return rows, oov_rate, instr_count, len(rows)

def encode_split_lexbpe_parallel(pairs: List[dict], vocab: Dict[str, int],
                                 labeling: str, map_symbols: bool,
                                 merges: List[Tuple[str, str]], workers: int,
                                 enc_chunksize: int = 64) -> Tuple[List[dict], float, int, int]:
    if workers <= 1 or len(pairs) < 1000:
        _init_enc_lex_worker(labeling, map_symbols, vocab, merges)  # ensure globals
        results = [_encode_one_lexbpe_record(r) for r in tqdm(pairs, desc="Encode (lexeme_bpe)")]
    else:
        results = []
        with mp.Pool(processes=workers,
                     initializer=_init_enc_lex_worker,
                     initargs=(labeling, map_symbols, vocab, merges)) as pool:
            for res in tqdm(pool.imap_unordered(_encode_one_lexbpe_record, pairs, chunksize=enc_chunksize),
                            total=len(pairs), desc="Encode (lexeme_bpe, mp)"):
                results.append(res)
    rows = [r[0] for r in results]
    oov = sum(r[1] for r in results); total = sum(r[2] for r in results); instr_count = sum(r[3] for r in results)
    oov_rate = (oov/total) if total else 0.0
    return rows, oov_rate, instr_count, len(rows)

# -----------------------
# QA report
# -----------------------
def build_qa_report(variant_dir: str, encoded_jsonl: str, merges_jsonl: str,
                    merge_sep: str = MERGE_SEP, limit: int = 1500, top_k: int = 20) -> Dict:
    punct = {"[", "]", "(", ")", ",", "+", "-", "*", "/", ":"}
    bad_patterns = (f"{merge_sep}[", f"{merge_sep}]", f"{merge_sep}(", f"{merge_sep})",
                    f"{merge_sep},", f"{merge_sep}+", f"{merge_sep}-", f"{merge_sep}*",
                    f"{merge_sep}/", f"{merge_sep}:", "[{0}".format(merge_sep),
                    "]{0}".format(merge_sep), "({0}".format(merge_sep), "){0}".format(merge_sep),
                    ",{0}".format(merge_sep), "+{0}".format(merge_sep), "-{0}".format(merge_sep),
                    "*{0}".format(merge_sep), "/{0}".format(merge_sep), ":{0}".format(merge_sep))

    # read merges meta + steps
    meta = None
    learned_merges = 0
    if os.path.isfile(merges_jsonl):
        with open(merges_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                if "meta" in obj:
                    meta = obj["meta"]
                else:
                    learned_merges += 1

    stats = {
        "datapoints_scanned": 0,
        "total_tokens": 0,
        "joined_tokens": 0,
        "joined_ratio": 0.0,
        "multi_join_tokens": 0,
        "bad_punct_merge_tokens": 0,
        "bad_pattern_hits": 0,
        "eos_count": 0
    }
    joined = Counter()
    atoms = Counter()
    examples_bad = []
    examples_join = []

    if os.path.isfile(encoded_jsonl):
        with open(encoded_jsonl, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit: break
                rec = json.loads(line)
                stats["datapoints_scanned"] += 1
                for key in ("func1_tok", "func2_tok"):
                    toks = rec.get(key, [])
                    stats["eos_count"] += sum(1 for t in toks if t == "<EOS>")
                    stats["total_tokens"] += len(toks)
                    for t in toks:
                        if merge_sep in t:
                            stats["joined_tokens"] += 1
                            joined[t] += 1
                            if t.count(merge_sep) > 1:
                                stats["multi_join_tokens"] += 1
                            parts = t.split(merge_sep)
                            if any(p in punct for p in parts):
                                stats["bad_punct_merge_tokens"] += 1
                            if any(pat in t for pat in bad_patterns):
                                stats["bad_pattern_hits"] += 1
                                if len(examples_bad) < 5:
                                    examples_bad.append(t)
                        for a in t.split(merge_sep):
                            atoms[a] += 1
                    if not examples_join and any(merge_sep in t for t in toks):
                        examples_join = toks[:50]
    stats["joined_ratio"] = (stats["joined_tokens"] / stats["total_tokens"]) if stats["total_tokens"] else 0.0

    report = {
        "variant_dir": variant_dir,
        "encoded_file": os.path.basename(encoded_jsonl),
        "merges_meta": meta,
        "learned_merges": learned_merges,
        "stats": stats,
        "top_merged_tokens": joined.most_common(top_k),
        "top_atoms": atoms.most_common(top_k),
        "examples_bad_tokens": examples_bad,
        "example_first_joined_slice": examples_join
    }

    out_path = os.path.join(variant_dir, "qa_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    LOGGER.info("QA report saved: %s | joined_ratio=%.4f bad_punct=%d multi_join=%d",
                out_path, stats["joined_ratio"], stats["bad_punct_merge_tokens"], stats["multi_join_tokens"])
    return report

# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser("Instruction Tokenizer & (optional) Lexeme-BPE with streaming vocab + tqdm + parallelization + QA report")
    ap.add_argument("--splits-dir", required=True, help="Directory with train_raw_pairs.jsonl, val_raw_pairs.jsonl, test_raw_pairs.jsonl")
    ap.add_argument("--out-dir", required=True, help="Output base directory")
    ap.add_argument("--unit", choices=["instruction", "lexeme_bpe"], default="instruction")
    ap.add_argument("--labeling", choices=["label", "numeric", "none"], default="label")
    ap.add_argument("--map-symbols", action="store_true")
    ap.add_argument("--merge-list", default="0,10,200,400")
    ap.add_argument("--max-merge-chars", type=int, default=18)
    ap.add_argument("--min-pair-freq", type=int, default=2)
    ap.add_argument("--stop-merge-tokens", default="<ADDR>,<HEX>,<IMM>,<NEGIMM>,<OFF>,<NUM>")
    # BPE hygiene
    ap.add_argument("--ban-punct-merges", dest="ban_punct_merges", action="store_true",
                    help="Disallow merges that include punctuation/bracket atoms")
    ap.add_argument("--allow-punct-merges", dest="ban_punct_merges", action="store_false",
                    help="Allow punctuation/bracket merges (not recommended)")
    ap.set_defaults(ban_punct_merges=True)
    ap.add_argument("--max-merge-joins", type=int, default=1, help="Max number of '¤' joins allowed in a merged token")
    # QA
    ap.add_argument("--qa-on", choices=["train","val","test"], default="test", help="Which split to scan for QA")
    ap.add_argument("--qa-limit", type=int, default=1500, help="How many datapoints to scan for QA (0 = all)")
    ap.add_argument("--qa-top-k", type=int, default=20, help="Top-K merged tokens/atoms in QA")
    # logging / perf
    ap.add_argument("--log-level", default="INFO", help="DEBUG/INFO/WARN/ERROR")
    ap.add_argument("--log-file", default=None, help="Optional log file path")
    ap.add_argument("--sample-k", type=int, default=20, help="How many examples in samples.txt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8)//2), help="General workers (encode)")
    ap.add_argument("--bpe-workers", type=int, default=max(1, (os.cpu_count() or 8)//2), help="BPE workers (pair-count & merge)")
    ap.add_argument("--chunk-size", type=int, default=10000, help="Instruction chunk size for streaming vocab build")
    ap.add_argument("--enc-chunk-size", type=int, default=64, help="imap_unordered chunk size for per-record encoding")
    args = ap.parse_args()

    setup_logging(args.log_level, args.log_file)

    train_path = os.path.join(args.splits_dir, "train_raw_pairs.jsonl")
    val_path   = os.path.join(args.splits_dir, "val_raw_pairs.jsonl")
    test_path  = os.path.join(args.splits_dir, "test_raw_pairs.jsonl")

    t0 = time.time()
    train_pairs = read_jsonl(train_path)
    val_pairs   = read_jsonl(val_path)
    test_pairs  = read_jsonl(test_path)
    LOGGER.info("Loaded splits in %.2fs", time.time()-t0)

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------- INSTRUCTION -------------------
    if args.unit == "instruction":
        variant_dir = os.path.join(args.out_dir, f"instruction_{args.labeling}")
        os.makedirs(variant_dir, exist_ok=True)

        LOGGER.info("Building vocab from train (streaming, workers=%d, chunk=%d)...", args.workers, args.chunk_size)
        t1 = time.time()
        freq = build_vocab_counter_from_pairs_parallel(train_pairs, args.labeling, args.map_symbols, args.workers, args.chunk_size)
        vocab = build_vocab_from_counter(freq)
        LOGGER.info("Vocab built in %.2fs", time.time()-t1)

        LOGGER.info("Encoding splits (instruction, workers=%d)...", args.workers)
        for name, split in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
            rows, oov_rate, instr_count, nitems = encode_split_instruction_parallel(
                split, vocab, args.labeling, args.map_symbols, args.workers, args.enc_chunk_size
            )
            out_jsonl = os.path.join(variant_dir, f"{name}_encoded.jsonl")
            with open(out_jsonl, "w", encoding="utf-8") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            LOGGER.info("Saved %s (%d pairs, %d instr). OOV rate=%.6f", out_jsonl, nitems, instr_count, oov_rate)

        tok_json = {
            "unit": "instruction",
            "labeling": args.labeling,
            "map_symbols": args.map_symbols,
            "vocab_size": len(vocab),
            "special_tokens": SPECIAL_TOKENS,
            "vocab": vocab
        }
        save_json(os.path.join(variant_dir, "tokenizer.json"), tok_json)

        merges_jsonl = os.path.join(variant_dir, "merges.jsonl")
        with open(merges_jsonl, "w", encoding="utf-8") as f:
            meta = {"unit": "instruction", "labeling": args.labeling, "map_symbols": args.map_symbols, "note": "No BPE merges in instruction tokenizer."}
            f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        LOGGER.info("Saved merge rules JSONL (instruction): %s", merges_jsonl)

        # samples
        samp_path = os.path.join(variant_dir, "samples.txt")
        with open(samp_path, "w", encoding="utf-8") as f:
            f.write("VAL examples (orig → normalized → id)\n")
            shown = 0
            for rec in val_pairs:
                for fn in ("func1_instr", "func2_instr"):
                    for instr in rec.get(fn, [])[:5]:
                        norm = normalize_instruction(instr, args.labeling, args.map_symbols)
                        vid = vocab.get(norm, vocab["<UNK>"])
                        f.write(f"{instr}\n  => {norm}\n  => {vid}\n\n")
                        shown += 1
                        if shown >= args.sample_k: break
                if shown >= args.sample_k: break
        LOGGER.info("Samples saved: %s", samp_path)

        # QA
        qa_file = os.path.join(variant_dir, f"{args.qa_on}_encoded.jsonl")
        build_qa_report(variant_dir, qa_file, merges_jsonl, MERGE_SEP, args.qa_limit, args.qa_top_k)

        LOGGER.info("Done (instruction). Total time: %.2fs", time.time()-t0)
        return

    # ------------------- LEXEME + BPE -------------------
    merge_counts = [int(x) for x in args.merge_list.split(",") if x.strip() != ""]
    stop_merge_tokens = [s for s in args.stop_merge_tokens.split(",") if s]
    LOGGER.info("Unit=lexeme_bpe | merges=%s | max_merge_chars=%d | min_pair_freq=%d | bpe-workers=%d | ban_punct=%s | max_joins=%d",
                merge_counts, args.max_merge_chars, args.min_pair_freq, args.bpe_workers, args.ban_punct_merges, args.max_merge_joins)

    LOGGER.info("Building train lexeme corpus (workers=%d)...", args.workers)
    instrs = [instr for instr in iter_all_instr(train_pairs)]
    lex_chunks: List[List[str]] = [instrs[i:i+args.chunk_size] for i in range(0, len(instrs), args.chunk_size)]
    train_lex: List[List[str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        tasks = [ex.submit(_lex_chunk, (ch, args.labeling, args.map_symbols)) for ch in lex_chunks]
        for fut in tqdm(as_completed(tasks), total=len(tasks), desc="Build lexeme corpus (mp, chunked)"):
            train_lex.extend(fut.result())

    for merges in merge_counts:
        variant_dir = os.path.join(args.out_dir, f"lexbpe_{args.labeling}_m{merges}")
        os.makedirs(variant_dir, exist_ok=True)
        LOGGER.info("==== Variant m=%d ====", merges)

        learned_merges: List[Tuple[str, str]] = []
        merges_info: List[dict] = []
        if merges > 0:
            learned_merges, merges_info = train_bpe_lexeme(
                train_instrs=train_lex,
                merges=merges,
                stop_merge_tokens=stop_merge_tokens,
                max_merge_chars=args.max_merge_chars,
                min_pair_freq=args.min_pair_freq,
                workers=args.bpe_workers,
                ban_punct_merges=args.ban_punct_merges,
                max_merge_joins=args.max_merge_joins
            )

        merges_jsonl = os.path.join(variant_dir, "merges.jsonl")
        with open(merges_jsonl, "w", encoding="utf-8") as f:
            meta = {
                "unit": "lexeme_bpe",
                "labeling": args.labeling,
                "map_symbols": args.map_symbols,
                "merge_sep": MERGE_SEP,
                "max_merge_chars": args.max_merge_chars,
                "min_pair_freq": args.min_pair_freq,
                "stop_merge_tokens": stop_merge_tokens,
                "requested_merges": merges,
                "learned_merges": len(learned_merges),
                "bpe_workers": args.bpe_workers,
                "ban_punct_merges": args.ban_punct_merges,
                "max_merge_joins": args.max_merge_joins
            }
            f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
            for row in merges_info:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        LOGGER.info("Saved merge rules JSONL: %s (%d steps)", merges_jsonl, len(merges_info))

        # Vocab from train (include <EOS>)
        special = SPECIAL_TOKENS + (["<EOS>"] if "<EOS>" not in SPECIAL_TOKENS else [])
        base_vocab = {tok: i for i, tok in enumerate(special)}
        LOGGER.info("Counting vocab on train (variant m=%d)...", merges)
        freq = Counter()
        def token_stream_for_vocab(pairs: List[dict]) -> Iterable[str]:
            for rec in pairs:
                for fn in ("func1_instr", "func2_instr"):
                    for instr in rec.get(fn, []):
                        toks = lexemes_from_instruction(instr, args.labeling, args.map_symbols)
                        toks = apply_bpe_to_seq(toks, learned_merges) if learned_merges else toks
                        for t in toks: yield t
        for t in tqdm(token_stream_for_vocab(train_pairs), desc="Count vocab freq (variant)"):
            freq[t] += 1
        for tok, _c in freq.most_common():
            if tok not in base_vocab: base_vocab[tok] = len(base_vocab)
        LOGGER.info("Vocab size (m=%d): %d", merges, len(base_vocab))

        # Encode splits (parallel per-record)
        for name, split in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
            rows, oov_rate, instr_count, nitems = encode_split_lexbpe_parallel(
                split, base_vocab, args.labeling, args.map_symbols, learned_merges, args.workers, args.enc_chunk_size
            )
            out_jsonl = os.path.join(variant_dir, f"{name}_encoded.jsonl")
            with open(out_jsonl, "w", encoding="utf-8") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            LOGGER.info("Saved %s (%d pairs, %d instr). OOV rate=%.6f", out_jsonl, nitems, instr_count, oov_rate)

        # Save tokenizer
        tok_json = {
            "unit": "lexeme_bpe",
            "labeling": args.labeling,
            "map_symbols": args.map_symbols,
            "merges": learned_merges,
            "merge_sep": MERGE_SEP,
            "max_merge_chars": args.max_merge_chars,
            "min_pair_freq": args.min_pair_freq,
            "stop_merge_tokens": stop_merge_tokens,
            "ban_punct_merges": args.ban_punct_merges,
            "max_merge_joins": args.max_merge_joins,
            "vocab_size": len(base_vocab),
            "special_tokens": special,
            "vocab": base_vocab
        }
        save_json(os.path.join(variant_dir, "tokenizer.json"), tok_json)

        # Human-readable top merges
        with open(os.path.join(variant_dir, "merges_top.txt"), "w", encoding="utf-8") as f:
            for i, (a, b) in enumerate(learned_merges[:100], 1):
                f.write(f"{i:03d}: {a} + {b} -> {a}{MERGE_SEP}{b}\n")

        # Samples
        samp_path = os.path.join(variant_dir, "samples.txt")
        with open(samp_path, "w", encoding="utf-8") as f:
            f.write("VAL examples (orig → lexemes → after-BPE)\n")
            shown = 0
            for rec in val_pairs:
                for fn in ("func1_instr", "func2_instr"):
                    for instr in rec.get(fn, [])[:5]:
                        lx = lexemes_from_instruction(instr, args.labeling, args.map_symbols)
                        bx = apply_bpe_to_seq(lx, learned_merges) if learned_merges else lx
                        f.write(f"{instr}\n  => {lx}\n  => {bx}\n\n")
                        shown += 1
                        if shown >= args.sample_k: break
                if shown >= args.sample_k: break
        LOGGER.info("Samples saved (m=%d): %s", merges, samp_path)

        # QA (on chosen split)
        qa_file = os.path.join(variant_dir, f"{args.qa_on}_encoded.jsonl")
        build_qa_report(variant_dir, qa_file, merges_jsonl, MERGE_SEP, args.qa_limit, args.qa_top_k)

    LOGGER.info("Done. Total time: %.2fs", time.time()-t0)

if __name__ == "__main__":
    main()
