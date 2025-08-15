
bpe_tokenizer
=========
python .\scripts\BPE_Tokenizer.py .\dataset\test\ \bpe_output --num-merges 1000 --test-folder .\dataset\eval  



prepare_corpus.py
=================
python prepare_corpus.py --tokenizer .\fixed_tokenizer.json --input ../dataset_tiny/test --output corp_out --workers 4




==============
Create Dataset
==============
build_pairwise_dataset_v2.py
=============================
python build_pairwise_dataset_v2.py `
    --tokenizer fixed_tokenizer.json `
    --pairs binary-similarity-train.jsonl `
    --asm-root ..\..\binbench-dataset_updated\json\ `
    --output pairwise_dataset_1000.jsonl `
    --max-pairs 1000





=====
Train
=====
python similarity_model_2.py
=============================
python similarity_model_2.py `
  --input pairwise.jsonl `
  --total-pairs 200000 `
  --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 `
  --batch-size 64 --epochs 12



Datasets
==============================================================

Dataset 1
0 merge
300k pairs

pairwise_dataset_0_300000_meta

________________________________________________________________

Dataset 2

_______________________________________________________________
Successfully processed 493598 pairs

Dataset statistics:
  Total pairs: 197426
  Positive pairs: 98348 (49.8%)
  Negative pairs: 99078 (50.2%)
  Avg length func1: 203.4
  Avg length func2: 201.5
  Max length: 44864

Saving dataset to .\dataset\pairwise_dataset_10_200000.jsonl
Dataset saved successfully!
_______________________________________________________________

Dataset 3

_______________________________________________________________
Successfully processed 493598 pairs

Successfully processed 296169 pairs

Dataset statistics:
  Total pairs: 296169
  Positive pairs: 147900 (49.9%)
  Negative pairs: 148269 (50.1%)
  Avg length func1: 203.7
  Avg length func2: 202.1
  Max length: 44864

Saving dataset to .\dataset\pairwise_dataset_10merge_300000.jsonl
Dataset saved successfully!


Dataset 4
_______________________________________________________________
Successfully processed 296169 pairs

Dataset statistics:
  Total pairs: 296169
  Positive pairs: 147900 (49.9%)
  Negative pairs: 148269 (50.1%)
  Avg length func1: 132.0
  Avg length func2: 131.1
  Max length: 31072

Saving dataset to .\dataset\pairwise_dataset_200merges_300000.jsonl
Dataset saved successfully!

Dataset 5

_______________________________________________________________
Successfully processed 493598 pairs

Dataset statistics:
  Total pairs: 493598
  Positive pairs: 246709 (50.0%)
  Negative pairs: 246889 (50.0%)
  Avg length func1: 115.9
  Avg length func2: 115.6
  Max length: 26981

Saving dataset to .\dataset\pairwise_dataset_400_500k.jsonl
Dataset saved successfully!
Metadata saved to .\dataset\pairwise_dataset_400_500k_meta.json


experiment 1
===================
\scripts> python .\similarity_model_2.py `
   --input .\dataset\pairwise_dataset_400_500k.jsonl `
   --total-pairs 200000 `
   --train-ratio 0.80 --val-ratio 0.10 --test-ratio 0.10 `
   --batch-size 64 --epochs 12


Arguments: (372397,)
[2025-08-07 02:25:42] Cluster counts -> train: 297917, val: 37240, test: 37240
[2025-08-07 02:25:42] Sampling dynamic datasets ...
[2025-08-07 02:25:52] Final pair counts -> train: 293828, val: 38724, test: 36996

experiment 2
===================
python similarity_model_2.py `
   --input .\dataset\pairwise_dataset_200merges_300000.jsonl `    
   --total-pairs 200000 `
   --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 `
   --batch-size 64 --epochs 12



=========================================================

Tokenzier report
=========
--Optional
--For tokenizer compression report
python bpe_compression_report.py `
  --tokenizer .\bpe_output\tokenizer_200.json --data-folder .\dataset\eval --bpe-script .\scripts\BPE_Tokenizer.py



Tokenizer with 0 merges (no bpe):
_____________________________________________


Tokenizer with 10 merges:
_____________________________________________
Sequences processed         : 378817
Avg. original length        : 249.97
Avg. BPE length             : 206.33
Compression ratio (BPE/Orig): 0.825
Length reduction            : 17.46%
Min length (orig → BPE)     : 1 → 1
Max length (orig → BPE)     : 106877 → 77395
_____________________________________________

Tokenizer with 200 merges:
______________________________________________
Sequences processed         : 378819
Avg. original length        : 250.55
Avg. BPE length             : 134.33
Compression ratio (BPE/Orig): 0.536
Length reduction            : 46.38%
Min length (orig → BPE)     : 1 → 1
Max length (orig → BPE)     : 50227 → 30045
_____________________________________________

Tokenizer with 400 merges:
______________________________________________
Sequences processed         : 378817
Avg. original length        : 249.97
Avg. BPE length             : 118.18
Compression ratio (BPE/Orig): 0.473
Length reduction            : 52.72%
Min length (orig → BPE)     : 1 → 1
Max length (orig → BPE)     : 106877 → 39368
_____________________________________________


Initial vocab: 140847 | Planned merges: 100
BPE: 100%|| 100/100 [51:53<00:00, 31.14s/it]
Avg seq len before=249.97 after=152.04 delta=-97.92
Encoding test folder: .\dataset\eval
Test sequences encoded: 378819




