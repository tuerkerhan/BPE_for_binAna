

python .\scripts\preprocess_pairs.py `
   --pairs .\binary-similarity-train.jsonl `
   --asm-root ..\binbench-dataset_updated\json `
   --out-dir .\scripts\dataset `
   --max-pairs 300000 `
   --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 `
   --workers 8


Pairs loaded: 300,000
Unique function JSON paths: 540,953
Load ASM JSON: 100%|█████████████████████████████████████████████████████████████████████████████| 540953/540953 [05:54<00:00, 1526.44it/s]
Files OK: 537,463 | Files missing/bad: 3,490
Usable pairs: 296,293 | Skipped pairs: 3,707
Split -> train: 237,034, val: 29,629, test: 29,630
Saved:
  .\scripts\dataset\train_raw_pairs.jsonl
  .\scripts\dataset\val_raw_pairs.jsonl
  .\scripts\dataset\test_raw_pairs.jsonl
Meta saved: .\scripts\dataset\preprocess_meta.json


=======================
-unit instruction
=======================
python -u .\scripts\tokenize_instructions.py `
  --splits-dir .\scripts\dataset `
  --out-dir .\bpe_output_v6 `
  --unit instruction `
  --labeling label `
  --map-symbols `
  --workers 8 `
  --chunk-size 20000 `
  --enc-chunk-size 64 `
  --log-level INFO `
  --log-file .\logs\tokenize_instruction_label_v6.log


=======================
-unit lexeme_bpe
=======================

python -u .\scripts\tokenize_instructions.py `
  --splits-dir .\scripts\dataset `
  --out-dir .\bpe_output_v6 `
  --unit lexeme_bpe `
  --labeling label `
  --merge-list 0,10,200,400 `
  --max-merge-chars 12 `
  --min-pair-freq 2 `
  --stop-merge-tokens "<ADDR>,<HEX>,<IMM>,<NEGIMM>,<OFF>,<NUM>" `
  --workers 8 --bpe-workers 8 `
  --chunk-size 20000 --enc-chunk-size 64 `
  --log-level INFO --log-file .\logs\tokenize_lexbpe_label_v6.log



=======================
report_compression
=======================

python -u .\scripts\report_compression.py `
  --variant-dir .\bpe_output_v6\lexbpe_label_m50 `
  --encoded .\bpe_output_v6\lexbpe_label_m50\test_encoded.jsonl `
  --limit 1500

=======================
train
=======================


python -u .\scripts\train_and_compare.py `
  --variants-auto `
  --base-dir .\bpe_output_v6 `
  --pattern lexbpe_ `
  --models mlp,transformer `
  --epochs 6 `
  --batch-size 64 `
  --eval-batch-size 128 `
  --emb-dim 128 `
  --hidden 256 `
  --tf-layers 2 --tf-heads 4 --tf-ff 256 `
  --max-tokens-per-func 512 `
  --device auto `
  --num-workers 0 `
  --amp `
  --out-dir .\train_runs

python -u .\scripts\train_and_compare.py `
  --variants ".\bpe_output_v6\lexbpe_label_m50,.\bpe_output_v6\lexbpe_label_m200" `
  --models mlp,transformer `
  --epochs 3 `
  --batch-size 64 `
  --eval-batch-size 128 `
  --limit-train 20000 --limit-val 2000 --limit-test 2000 `
  --max-tokens-per-func 512 `
  --device auto `
  --num-workers 0 `
  --out-dir .\train_runs_smoke


==========================================================================================================================
==========================================================================================================================
==========================================================================================================================

tiny version



python .\scripts\preprocess_pairs.py `
   --pairs .\binary-similarity-train.jsonl `
   --asm-root ..\binbench-dataset_updated\json `
   --out-dir .\scripts\dataset `
   --max-pairs 10000 `
   --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 `
   --workers 8


python -u .\scripts\tokenize_instructions.py `
  --splits-dir .\scripts\dataset `
  --out-dir .\bpe_output_v6 `
  --unit lexeme_bpe `
  --labeling label `
  --merge-list 0,10,50 `
  --max-merge-chars 12 `
  --max-merge-joins 1 `
  --ban-punct-merges `
  --min-pair-freq 2 `
  --workers 8 --bpe-workers 8 `
  --chunk-size 20000 --enc-chunk-size 64 `
  --qa-on test --qa-limit 1500 --qa-top-k 20 `
  --log-level INFO --log-file .\logs\tokenize_lexbpe_label_v6.log
