# Lexeme-Aware BPE for Binary Function Similarity

This project evaluates **byte-pair encoding (BPE)** as a tokenization strategy for **binary analysis**, using **binary function similarity** as the measurement harness. It ships **two distinct pipelines**:

* **Pipeline A — Lexeme-aware BPE (new path)**
  `preprocess_pairs.py → tokenize_instructions.py → train_and_compare.py`
  Works directly from raw pair lists + per-function JSON, learns BPE over **mnemonic + normalized operands**, and compares **MLP vs Transformer** fairly.
* **Pipeline B — Pairwise classic (older path)**
  `BPE_Tokenizer.py → build_pairwise_dataset_v2.py → similarity_model_2.py`
  Trains a **Siamese MLP** on a prebuilt **pairwise JSONL** dataset generated with a tokenizer.

Both pipelines run on the same binary-similarity task so that differences primarily reflect **tokenization** choices—not heavy model tricks.

---

## 0) Environment

* Python ≥ 3.10
* PyTorch (GPU optional; used automatically if available)
* Common deps: `tqdm`, `numpy`, `regex`, `jsonlines` (or `orjson`)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch tqdm numpy regex jsonlines
```

---

## 1) Data → Raw Splits (common starting point for A)

Create train/val/test raw pair splits from your pair list and per-function disassembly JSON.

```bash
python scripts/preprocess_pairs.py \
  --pairs ./binary-similarity-train.jsonl \
  --asm-root ./binbench-dataset_updated/json \
  --out-dir ./scripts/dataset \
  --max-pairs 300000 \
  --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
  --workers 8
```

Outputs under `scripts/dataset/`:

* `train_raw_pairs.jsonl`, `val_raw_pairs.jsonl`, `test_raw_pairs.jsonl`
* `preprocess_meta.json` (file health, usable pairs, split sizes)

> Tip: avoid spaces in output paths; prefer `bpe_output_v6/lexbpe_*`.

---

## 2) Pipeline A — Lexeme-aware BPE (recommended)

### A1) Tokenize (learn/apply BPE over lexemes)

Normalizes operands (e.g., `ADDR`, `MEM`, `SYMBOL`) and learns merges over **stable lexemes**. Hygiene limits prevent pathological merges.

```bash
python -u scripts/tokenize_instructions.py \
  --splits-dir ./scripts/dataset \
  --out-dir ./bpe_output_v6 \
  --unit lexeme_bpe --labeling label \
  --merge-list 0,10,50,200,400 \
  --min-pair-freq 2 --max-merge-chars 12 \
  --stop-merge-tokens "<ADDR>,<HEX>,<IMM>,<NEGIMM>,<OFF>,<NUM>" \
  --workers 8 --bpe-workers 8 \
  --chunk-size 20000 --enc-chunk-size 64
```

Each variant directory (e.g., `bpe_output_v6/lexbpe_label_m200/`) contains:

* `tokenizer.json` (merges + `token2id` + meta)
* encoded splits: `train_encoded.jsonl`, `val_encoded.jsonl`, `test_encoded.jsonl`
* logs and optional QA/compression summaries

> Use `--unit instruction` if you want “no BPE, just normalization + IDs” for a baseline.

### A2) Train & compare (MLP and Transformer, same data/splits)

Discovers variants automatically and trains both back-ends under identical settings.
MLP head: mean-pool per function, then pair features `[e1; e2; |e1−e2|; e1⊙e2] → MLP → 1 logit`.

```bash
python -u scripts/train_and_compare.py \
  --variants-auto --base-dir ./bpe_output_v6 --pattern lexbpe_ \
  --models mlp,transformer \
  --epochs 6 --batch-size 64 --eval-batch-size 128 \
  --emb-dim 128 --hidden 256 \
  --tf-layers 2 --tf-heads 4 --tf-ff 256 \
  --max-tokens-per-func 512 \
  --device auto --num-workers 0 --amp \
  --out-dir ./train_runs
```

---

## 3) Pipeline B — Pairwise classic (tokenizer → pairwise → MLP)

### B1) Train/export a tokenizer (file/folder based)

Learns merges and writes `tokenizer.json`. Can also encode a small test set.

```bash
python BPE_Tokenizer.py ./asm_train ./bpe_output_v2 \
  --num-merges 200 --test-folder ./asm_val --save-initial-vocab
```

### B2) Build a pairwise dataset with that tokenizer

Reads the pair list + `asm_root`, encodes both functions per pair, and emits a **pairwise JSONL**.

```bash
python build_pairwise_dataset_v2.py \
  --tokenizer ./bpe_output_v2/tokenizer.json \
  --pairs ./binary-similarity-train.jsonl \
  --asm-root ./binbench-dataset_updated/json \
  --output ./dataset/pairwise_dataset_m200.jsonl \
  --max-pairs 300000 --workers 8
```

Each record:

```json
{ "datapoint_id": "...",
  "func1_ids": [...], "func1_len": N1,
  "func2_ids": [...], "func2_len": N2,
  "similarity": 0/1 }
```

### B3) Train the classic Siamese MLP on the pairwise JSONL

Controls a **global pair budget** (e.g., 200k) after cluster-aware sampling.

```bash
python similarity_model_2.py \
  --input ./dataset/pairwise_dataset_m200.jsonl \
  --total-pairs 200000 \
  --train-ratio 0.80 --val-ratio 0.10 --test-ratio 0.10 \
  --batch-size 64 --epochs 12
```

---

## 4) Results & Compression (what to expect)

### Pipeline A (lexeme-aware BPE; MLP + Transformer)

* **Best:** Transformer @ **m=200** → **Accuracy 0.9669**, **ROC-AUC 0.9923** (test).
  `m=50` is close; MLP trails consistently.
* **Compression (eval split):** average sequence length reduction
  **m=10 → \~17.46%**, **m=200 → \~46.38%**, **m=400 → \~52.72%**.

### Pipeline B (pairwise classic; MLP with budgets & merges)

* With **200k** total pairs: **m=10** → **Accuracy ≈ 0.734**, **ROC-AUC ≈ 0.860**.
  `m=0` hurts recall (long/sparse sequences); `m=400` can over-merge.
* With **80k** pairs: same pattern at lower absolute levels; **m=400** → **Accuracy ≈ 0.628**.
* **Compression (typical):** \~**20%** @ m=10; \~**53.7%** @ m=400 (≈ **214 → 99** tokens/function).

**Takeaway.** BPE helps when used carefully. In Pipeline A, ≈**200 merges** is a strong compression–accuracy sweet spot. In Pipeline B, **mild merges (\~10)** are safest under tight budgets; aggressive merges can erase useful detail.

---

## 5) Tools (optional but useful)

* **Compression/QA report** for Pipeline A variants:

  ```bash
  python scripts/report_compression.py \
    --variant-dir ./bpe_output_v6/lexbpe_label_m200 \
    --split test
  ```

  Summarizes average length reduction, joined-ratio (share of merged subwords), OOV rates, etc.
* **Retokenizer** (bridge between tokenizers **without** re-reading binaries):

  ```bash
  python retokenize_pairs.py \
    --old-tokenizer ./bpe_output_v2/tokenizer.json \
    --pairs-in ./dataset/pairwise_dataset_m200.jsonl \
    --pairs-out ./dataset/pairs.retok.jsonl \
    --save-tokenizer ./bpe_output_v2/tokenizer_retok.json \
    --addr-mode placeholder   # {keep|placeholder|bytes}
    --sample-rate 0.5 --workers 8
  ```
* **prepare\_corpus.py**: encodes a plain function corpus to JSONL/NPZ/LMDB for analysis or pretraining.

---

## 6) Parameters (cheat-sheet)

### `preprocess_pairs.py`

* `--pairs`: path to the pair list
* `--asm-root`: folder with per-function disassembly JSON
* `--max-pairs`: upper bound for loaded pairs
* `--train-ratio/--val-ratio/--test-ratio`: split proportions
* `--workers`: JSON I/O parallelism

### `tokenize_instructions.py` (Pipeline A)

* `--unit {instruction|lexeme_bpe}`: baseline or BPE over lexemes
* `--merge-list`: comma-sep merges (e.g., `0,10,50,200,400`)
* `--min-pair-freq`: ignore rare pairs during merge learning
* `--max-merge-chars`: cap merged token length
* `--stop-merge-tokens`: forbid merges that touch volatile placeholders (`<ADDR>,<IMM>,<HEX>,...`)
* `--map-symbols`, `--ban-punct-merges`, `--max-merge-joins`: hygiene/limits
* `--workers`, `--bpe-workers`: parallelism for JSON vs BPE
* `--chunk-size`, `--enc-chunk-size`: I/O and encoding batch sizes

### `train_and_compare.py` (Pipeline A)

* `--variants-auto --base-dir --pattern`: discover & train all matching variants
* `--models`: `mlp`, `transformer`, or both
* `--emb-dim`, `--hidden`, `--tf-layers`, `--tf-heads`, `--tf-ff`: capacity knobs
* `--max-tokens-per-func`: truncate long functions for speed/stability
* `--amp`: mixed precision; `--out-dir`: run folder

### `BPE_Tokenizer.py` (Pipeline B)

* `--num-merges` (or target vocab), optional `--test-folder`, `--save-initial-vocab` for inspection

### `build_pairwise_dataset_v2.py` (Pipeline B)

* `--tokenizer`: path to `tokenizer.json`
* `--pairs`, `--asm-root`: same inputs as preprocess step
* `--output`: target pairwise JSONL
* `--max-pairs`, `--workers`: scale & parallelism

### `similarity_model_2.py` (Pipeline B)

* `--input`: pairwise JSONL (merged/encoded)
* `--total-pairs`: global pair budget (trainer trims after cluster sampling)
* `--train-ratio/--val-ratio/--test-ratio`: split proportions
* `--epochs`, `--batch-size`: standard training knobs

---

## 7) Tips & Gotchas

* **Paths:** avoid spaces/backslashes in output directory names (e.g., prefer `bpe_output_v6/lexbpe_*`).
* **Windows quoting:** for arguments like `--stop-merge-tokens`, prefer `"` if the shell complains.
* **Symmetry:** the MLP head uses `[e1; e2; |e1−e2|; e1⊙e2]`; for strict order-invariance, `[|e1−e2|; e1⊙e2]` also works.
* **Measure efficiency:** report **tokens/sec, epoch time, VRAM** alongside compression to show end-to-end wins on your hardware.

---

## 8) Why two pipelines?

* **Pipeline A** encodes **per split** and compares **MLP vs Transformer** fairly on the same BPE variant(s).
* **Pipeline B** produces a **single pairwise JSONL** with a given tokenizer and explores **merge/budget** effects using a compact Siamese MLP.

Use **A** for lexeme-aware BPE sweeps + model comparisons.
Use **B** when you want budgeted pairwise experiments or need to retokenize existing pairs quickly.
